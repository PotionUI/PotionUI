import asyncio
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import aiohttp
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from src.features.downloads.models import DownloadStatus
from src.features.downloads.utils import (
    derived_download_name,
    extract_filename_from_content_disposition,
    extract_filename_from_url,
)
from src.features.model_packages.records import LINK_KIND, MODE_KIND, MODEL_KIND, ModelPackage, normalize_item
from src.features.model_packages.repository import ModelPackageRepository
from src.features.recipes.executors._provider_credentials import credential_prompt_for_provider
from src.features.recipes.executors.artifacts_fetch import AUTH_FAILURE_SIGNALS, PlanSource, resolve_download_url
from src.features.recipes.mode_slots import PlanApprovalError
from src.features.remote_execution.model_bundle_builder import (
    ModelBundleResolutionError,
    build_bundle_manifest,
    depot_relative_path,
    resolve_bundle_entry,
)
from src.features.remote_execution.model_bundle_staging import find_unstaged_entries
from src.features.remote_execution.ops import resolve_remote_backend_config, transport_for
from src.platform.http.tls import aiohttp_connector
from src.platform.observability.logger import logger

DEFAULT_STALL_SECONDS = 900.0
_MILESTONES = 10

Report = Callable[[str], Awaitable[None]]
ProgressSink = Callable[[Dict[str, Any]], Awaitable[None]]
PROGRESS_INTERVAL_SECONDS = 1.0

def _default_session() -> Any:
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30, connect=15), connector=aiohttp_connector())


@dataclass
class _PackageFile:
    model_type: str
    filename: str
    display_name: str
    entry: Optional[Dict[str, Any]] = None
    bundle_entry: Any = None
    url: Optional[str] = None
    sha256: Optional[str] = None
    state: str = "pending"
    downloaded_bytes: int = 0
    total_bytes: Optional[int] = None
    speed_bytes_per_sec: Optional[float] = None
    watch: Optional[Callable[[Any], Awaitable[None]]] = None

    @property
    def key(self) -> Tuple[str, str]:
        if self.filename:
            return (self.model_type, self.filename.lower())
        return (self.model_type, f"url:{self.url}")


class _ProgressTracker:
    def __init__(self, files: List[_PackageFile], sink: Optional[ProgressSink], clock: Callable[[], float]) -> None:
        self._files = files
        self._sink = sink
        self._clock = clock
        self._emitted_at: Optional[float] = None
        for package_file in files:
            package_file.total_bytes = _planned_size(package_file)
            package_file.watch = self._watcher(package_file)

    def snapshot(self, complete: bool = False) -> Dict[str, Any]:
        known = [package_file.total_bytes for package_file in self._files if package_file.total_bytes]
        speeds = [
            package_file.speed_bytes_per_sec or 0.0
            for package_file in self._files if package_file.state == "active"
        ]
        return {
            "total": len(self._files),
            "finished": sum(1 for package_file in self._files if package_file.state in ("done", "failed")),
            "failed": sum(1 for package_file in self._files if package_file.state == "failed"),
            "downloaded_bytes": sum(package_file.downloaded_bytes for package_file in self._files),
            "total_bytes": sum(known) if known else None,
            "speed_bytes_per_sec": sum(speeds) if speeds else None,
            "complete": complete,
            "files": [
                {
                    "name": package_file.display_name,
                    "state": package_file.state,
                    "downloaded_bytes": package_file.downloaded_bytes,
                    "total_bytes": package_file.total_bytes,
                    "speed_bytes_per_sec": package_file.speed_bytes_per_sec if package_file.state == "active" else None,
                }
                for package_file in self._files
            ],
        }

    async def emit(self, *, force: bool = False, complete: bool = False) -> None:
        if self._sink is None:
            return
        now = self._clock()
        if not force and self._emitted_at is not None and now - self._emitted_at < PROGRESS_INTERVAL_SECONDS:
            return
        self._emitted_at = now
        try:
            await self._sink(self.snapshot(complete))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"[MODEL_PACKAGES] Reporting file progress failed: {exc}")

    async def begin(self, package_file: _PackageFile) -> None:
        package_file.state = "active"
        await self.emit(force=True)

    async def end(self, package_file: _PackageFile, failed: bool) -> None:
        package_file.state = "failed" if failed else "done"
        package_file.speed_bytes_per_sec = None
        if not failed and package_file.total_bytes:
            package_file.downloaded_bytes = package_file.total_bytes
        await self.emit(force=True)

    def _watcher(self, package_file: _PackageFile) -> Callable[[Any], Awaitable[None]]:
        async def watch(download: Any) -> None:
            package_file.downloaded_bytes = int(getattr(download, "downloaded_bytes", 0) or 0)
            reported_total = getattr(download, "total_bytes", None)
            if isinstance(reported_total, int) and reported_total > 0:
                package_file.total_bytes = reported_total
            speed = getattr(download, "speed_bytes_per_sec", None)
            package_file.speed_bytes_per_sec = float(speed) if isinstance(speed, (int, float)) else None
            await self.emit()

        return watch


def _planned_size(package_file: _PackageFile) -> Optional[int]:
    if package_file.bundle_entry is not None:
        size = getattr(package_file.bundle_entry, "size_bytes", None)
    else:
        size = (package_file.entry or {}).get("size_bytes")
    return size if isinstance(size, int) and size > 0 else None


class ModelPackageFetcher:
    def __init__(
        self,
        *,
        repository: ModelPackageRepository,
        mode_planner: Any,
        model_repository: Any,
        model_locator: Any,
        digests: Any,
        stager: Any,
        downloads: Any,
        backend_registry: Any,
        push_tracker: Any,
        provider_registry_factory: Callable[[], Awaitable[Any]],
        index_backend: Callable[[str], Awaitable[None]],
        poll_interval_seconds: float = 2.0,
        stall_seconds: float = DEFAULT_STALL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        session_factory: Callable[[], Any] = _default_session,
    ) -> None:
        self._packages = repository
        self._planner = mode_planner
        self._models = model_repository
        self._locator = model_locator
        self._digests = digests
        self._stager = stager
        self._downloads = downloads
        self._backend_registry = backend_registry
        self._push_tracker = push_tracker
        self._provider_registry_factory = provider_registry_factory
        self._index_backend = index_backend
        self._poll_interval = poll_interval_seconds
        self._stall_seconds = stall_seconds
        self._clock = clock
        self._sleep = sleep
        self._session_factory = session_factory

    async def apply(
        self, backend_id: str, package_ids: Sequence[str], report: Report, progress: Optional[ProgressSink] = None,
    ) -> None:
        packages: List[ModelPackage] = []
        for package_id in dict.fromkeys(package_ids):
            package = await asyncio.to_thread(self._packages.get_by_id, package_id)
            if package is None:
                await report(f"Model package '{package_id}' no longer exists, skipped")
            else:
                packages.append(package)
        if not packages:
            return
        await self._push_tracker.track(backend_id, self._apply(backend_id, packages, report, progress))

    async def _apply(
        self, backend_id: str, packages: List[ModelPackage], report: Report, progress: Optional[ProgressSink] = None,
    ) -> None:
        try:
            await self._index_backend(backend_id)
        except Exception as exc:
            logger.warning(f"[MODEL_PACKAGES] Refreshing '{backend_id}' before fetching packages failed: {exc}")
        transport = transport_for(resolve_remote_backend_config(self._backend_registry, backend_id))
        files, problems, notes = await self._expand(backend_id, packages)
        registry = await self._registry()
        files = await self._still_missing(files, transport)
        files = await self._links_not_on_worker(files, transport, registry, notes)
        for note in notes:
            await report(note)
        total = len(files)
        tracker = _ProgressTracker(files, progress, self._clock)
        if total:
            await report(f"Fetching model packages: 0 of {total} files")
            await tracker.emit(force=True)
        step = max(1, total // _MILESTONES)
        finished = 0
        failures: List[str] = []

        async def one(package_file: _PackageFile) -> None:
            nonlocal finished
            await tracker.begin(package_file)
            try:
                error = await self._obtain(backend_id, package_file, transport, registry)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = f"{package_file.display_name}: {str(exc) or type(exc).__name__}"
            finished += 1
            await tracker.end(package_file, bool(error))
            if error:
                failures.append(error)
                logger.warning(f"[MODEL_PACKAGES] {error}")
                await report(f"Could not fetch {error}")
            if finished == total or finished % step == 0:
                await report(f"Fetching model packages: {finished} of {total} files")

        await asyncio.gather(*(one(package_file) for package_file in files))
        if total:
            await tracker.emit(force=True, complete=True)
        for problem in problems:
            logger.warning(f"[MODEL_PACKAGES] {problem}")
            await report(f"Skipped {problem}")
        ready = total - len(failures)
        if failures or problems:
            await report(
                f"Model packages finished with problems: {ready} of {total} files ready, "
                f"{len(failures)} failed, {len(problems)} skipped"
            )
        elif total:
            await report(f"Model packages: all {total} files ready")
        else:
            await report("Model packages: everything is already on the worker")

    async def _registry(self) -> Any:
        try:
            return await self._provider_registry_factory()
        except Exception as exc:
            logger.warning(f"[MODEL_PACKAGES] Provider registry unavailable: {exc}")
            return None

    async def _expand(
        self, backend_id: str, packages: List[ModelPackage],
    ) -> Tuple[List[_PackageFile], List[str], List[str]]:
        files: Dict[Tuple[str, str], _PackageFile] = {}
        problems: List[str] = []
        notes: List[str] = []
        for package in packages:
            for item in package.items:
                try:
                    if item.get("kind") == MODE_KIND:
                        found = await self._expand_mode(backend_id, item, notes)
                    elif item.get("kind") == MODEL_KIND:
                        found = [await self._expand_model(item)]
                    elif item.get("kind") == LINK_KIND:
                        found = [self._expand_link(item)]
                    else:
                        raise ValueError(f"unknown item kind '{item.get('kind')}'")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    problems.append(f"{package.name}: {self._describe_item(item)} ({str(exc) or type(exc).__name__})")
                    continue
                for package_file in found:
                    if package_file.url or package_file.key not in files:
                        files[package_file.key] = package_file
        return list(files.values()), problems, notes

    @staticmethod
    def _describe_item(item: Dict[str, Any]) -> str:
        if item.get("kind") == MODE_KIND:
            return f"{item.get('preset_id')} / {', '.join(normalize_item(item)['modes'])}"
        if item.get("kind") == LINK_KIND:
            return f"link {item.get('filename') or item.get('url')}"
        return f"model {item.get('model_id')}"

    async def _expand_mode(self, backend_id: str, item: Dict[str, Any], notes: List[str]) -> List[_PackageFile]:
        modes = normalize_item(item)["modes"]
        try:
            assessment = await asyncio.to_thread(
                self._planner.assess,
                item["preset_id"],
                modes=modes,
                target=backend_id,
                hash_candidates="never",
                with_estimate=False,
            )
        except PlanApprovalError as exc:
            raise ValueError(str(exc)) from exc
        if assessment is None:
            raise ValueError("the preset no longer exists")
        if assessment.profile.destination_backend_id != backend_id:
            raise ValueError("this preset cannot download its files onto the worker")
        if not assessment.profile.probed:
            notes.append("Could not read the worker's GPU, so default file variants were used")
        entries = await asyncio.to_thread(self._planner.selection_files, assessment, modes, [])
        return [
            _PackageFile(
                model_type=entry.get("model_type") or "",
                filename=entry.get("filename") or "",
                display_name=entry.get("display_name") or entry.get("filename") or "",
                entry=entry,
            )
            for entry in entries
        ]

    async def _expand_model(self, item: Dict[str, Any]) -> _PackageFile:
        model = await asyncio.to_thread(self._models.get_by_id, item["model_id"], True, False)
        if model is None:
            raise ValueError("the model no longer exists")
        url = item.get("url")
        try:
            bundle_entry = await asyncio.to_thread(
                resolve_bundle_entry, model, self._models, self._locator, self._digests,
            )
        except ModelBundleResolutionError:
            if not url:
                raise
            bundle_entry = None
        return _PackageFile(
            model_type=model.model_type or "",
            filename=model.filename,
            display_name=model.filename,
            bundle_entry=bundle_entry,
            url=url,
            sha256=getattr(model, "sha256", None) if url else None,
        )

    @staticmethod
    def _expand_link(item: Dict[str, Any]) -> _PackageFile:
        filename = item.get("filename") or ""
        return _PackageFile(
            model_type=item["model_type"],
            filename=filename,
            display_name=filename or _link_label(item["url"]),
            url=item["url"],
            sha256=item.get("sha256"),
        )

    async def _still_missing(self, files: List[_PackageFile], transport: Any) -> List[_PackageFile]:
        entries = [package_file.bundle_entry for package_file in files if package_file.bundle_entry is not None]
        if not entries:
            return files
        missing = {entry.logical_id for entry in await find_unstaged_entries(build_bundle_manifest(entries), transport)}
        return [
            package_file for package_file in files
            if package_file.bundle_entry is None or package_file.bundle_entry.logical_id in missing
        ]

    async def _links_not_on_worker(
        self, files: List[_PackageFile], transport: Any, registry: Any, notes: List[str],
    ) -> List[_PackageFile]:
        links = [package_file for package_file in files if package_file.url]
        if not links:
            return files
        for package_file in links:
            if not package_file.filename:
                try:
                    package_file.filename = await self._link_filename(package_file.url, registry)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    continue
        try:
            listing = await transport.list_models()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"[MODEL_PACKAGES] Could not list the worker's models before fetching links: {exc}")
            return files
        reported = {
            str(entry.get("relative_path") or "").lower(): (entry.get("digest") or "").lower()
            for entry in listing
        }
        remaining: List[_PackageFile] = []
        for package_file in files:
            if package_file.url and package_file.filename:
                path = depot_relative_path(package_file.model_type, package_file.filename).lower()
                if path in reported:
                    wanted = (package_file.sha256 or "").lower()
                    if not wanted or not reported[path] or reported[path] == wanted:
                        notes.append(f"{package_file.display_name} is already on the worker")
                        continue
            remaining.append(package_file)
        return remaining

    async def _obtain(self, backend_id: str, package_file: _PackageFile, transport: Any, registry: Any) -> Optional[str]:
        if package_file.url:
            return await self._download_link(backend_id, package_file, registry)
        if package_file.bundle_entry is not None:
            return await self._push_or_fetch(backend_id, package_file, package_file.bundle_entry, transport)
        return await self._download_with_fallback(backend_id, package_file, transport, registry)

    async def _push_or_fetch(self, backend_id: str, package_file: _PackageFile, bundle_entry: Any, transport: Any) -> Optional[str]:
        errors = await self._stager.ensure(backend_id, [bundle_entry], transport, _discard, asyncio.Event())
        return errors[0] if errors else None

    async def _download_with_fallback(
        self, backend_id: str, package_file: _PackageFile, transport: Any, registry: Any,
    ) -> Optional[str]:
        source = PlanSource(package_file.entry)
        url, note = await asyncio.to_thread(resolve_download_url, source, lambda: registry)
        if url:
            try:
                await self._download(backend_id, source, url, package_file.watch)
                return None
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                reason = str(exc) or type(exc).__name__
                logger.warning(f"[MODEL_PACKAGES] Worker-side download of {source.filename} failed: {reason}")
        else:
            reason = note
        bundle_entry = await self._host_entry(package_file)
        if bundle_entry is None:
            return f"{package_file.display_name}: {reason}{self._credential_hint(registry, source, reason)}"
        return await self._push_or_fetch(backend_id, package_file, bundle_entry, transport)

    async def _download_link(self, backend_id: str, package_file: _PackageFile, registry: Any) -> Optional[str]:
        url = package_file.url
        provider_id = self._provider_id(registry, url)
        try:
            filename = package_file.filename or await self._link_filename(url, registry)
            source = PlanSource({
                "filename": filename,
                "model_type": package_file.model_type,
                "sha256": package_file.sha256,
                "provider_hint": {"source": provider_id} if provider_id else {},
            })
            await self._download(backend_id, source, url, package_file.watch)
            return None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
            hint = self._credential_hint(registry, PlanSource({"provider_hint": {"source": provider_id}}), reason)
            return f"{package_file.display_name}: {reason}{hint}"

    @staticmethod
    def _provider_id(registry: Any, url: str) -> Optional[str]:
        if registry is None:
            return None
        try:
            provider = registry.find_provider_for_url(url)
            return provider.provider_id if provider else None
        except Exception:
            return None

    async def _link_filename(self, url: str, registry: Any) -> str:
        named = extract_filename_from_url(url)
        if named:
            return named
        async with self._session_factory() as session:
            provider = self._provider_for(registry, url)
            if provider is not None:
                try:
                    named = derived_download_name(await provider.resolve_download_filename(session, url))
                except Exception as exc:
                    logger.warning(f"[MODEL_PACKAGES] Provider file name lookup failed for {url}: {exc}")
                if named:
                    return named
            named = await self._head_filename(session, url)
        if named:
            return named
        raise ValueError("the file name could not be read from this link, so add one")

    @staticmethod
    def _provider_for(registry: Any, url: str) -> Any:
        if registry is None:
            return None
        try:
            return registry.find_provider_for_url(url)
        except Exception:
            return None

    @staticmethod
    async def _head_filename(session: Any, url: str) -> Optional[str]:
        try:
            async with session.head(url, allow_redirects=True) as response:
                header = response.headers.get("Content-Disposition", "")
                named = derived_download_name(extract_filename_from_content_disposition(header))
                return named or extract_filename_from_url(str(response.url))
        except Exception as exc:
            logger.warning(f"[MODEL_PACKAGES] Reading the file name from {url} failed: {exc}")
            return None

    async def _host_entry(self, package_file: _PackageFile) -> Any:
        try:
            model = await asyncio.to_thread(
                self._models.get_by_identity, package_file.model_type, package_file.filename, include_providers=False,
            )
            if model is None:
                return None
            return await asyncio.to_thread(
                resolve_bundle_entry, model, self._models, self._locator, self._digests,
            )
        except ModelBundleResolutionError:
            return None

    async def _download(
        self, backend_id: str, source: PlanSource, url: str, watch: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> None:
        download = await self._stager.adopt_download(backend_id, source.filename)
        if download is None:
            download = await self._downloads.queue_model_download(
                url=url,
                model_type=source.model_type,
                filename=source.filename,
                checksum_sha256=source.checksum.value,
                provider_id=source.provider_hint.get("source"),
                destination_backend_id=backend_id,
            )
        await self._wait(download.id, watch)

    async def _wait(self, download_id: str, watch: Optional[Callable[[Any], Awaitable[None]]] = None) -> None:
        mark: Any = None
        changed_at = self._clock()
        while True:
            current = await asyncio.to_thread(self._downloads.get_download, download_id)
            status = current.status
            if watch is not None:
                await watch(current)
            if status == DownloadStatus.COMPLETED:
                return
            if status == DownloadStatus.FAILED:
                raise RuntimeError(current.error_message or status.value)
            if status == DownloadStatus.CANCELLED:
                raise RuntimeError("the download was cancelled")
            if status == DownloadStatus.PAUSED:
                raise RuntimeError("the download is paused")
            now = self._clock()
            seen = (getattr(current, "downloaded_bytes", None), getattr(current, "progress", None))
            if status != DownloadStatus.DOWNLOADING or seen != mark:
                mark = seen
                changed_at = now
            elif now - changed_at >= self._stall_seconds:
                raise RuntimeError("the download made no progress for a long time")
            await self._sleep(self._poll_interval)

    @staticmethod
    def _credential_hint(registry: Any, source: PlanSource, reason: str) -> str:
        if not any(signal in reason for signal in AUTH_FAILURE_SIGNALS):
            return ""
        try:
            info = credential_prompt_for_provider(registry, source.provider_hint.get("source"))
        except Exception:
            info = None
        if info:
            return f" - add your {info['name']} API key in Administration -> Plugins -> {info['name']}"
        return " - add an API key for this download's provider in Administration -> Plugins"


def _link_label(url: str) -> str:
    parsed = urlparse(url)
    tail = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    return f"{parsed.hostname or url}/{tail}" if tail else (parsed.hostname or url)


def _discard(_output: Any) -> None:
    return None
