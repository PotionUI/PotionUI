import asyncio
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from src.features.downloads.models import DownloadStatus
from src.features.model_packages.records import MODE_KIND, MODEL_KIND, ModelPackage, normalize_item
from src.features.model_packages.repository import ModelPackageRepository
from src.features.recipes.executors._provider_credentials import credential_prompt_for_provider
from src.features.recipes.executors.artifacts_fetch import AUTH_FAILURE_SIGNALS, PlanSource, resolve_download_url
from src.features.recipes.mode_slots import PlanApprovalError
from src.features.remote_execution.model_bundle_builder import (
    ModelBundleResolutionError,
    build_bundle_manifest,
    resolve_bundle_entry,
)
from src.features.remote_execution.model_bundle_staging import find_unstaged_entries
from src.features.remote_execution.ops import resolve_remote_backend_config, transport_for
from src.platform.observability.logger import logger

DEFAULT_STALL_SECONDS = 900.0
_MILESTONES = 10

Report = Callable[[str], Awaitable[None]]


@dataclass
class _PackageFile:
    model_type: str
    filename: str
    display_name: str
    entry: Optional[Dict[str, Any]] = None
    bundle_entry: Any = None

    @property
    def key(self) -> Tuple[str, str]:
        return (self.model_type, self.filename.lower())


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

    async def apply(self, backend_id: str, package_ids: Sequence[str], report: Report) -> None:
        packages: List[ModelPackage] = []
        for package_id in dict.fromkeys(package_ids):
            package = await asyncio.to_thread(self._packages.get_by_id, package_id)
            if package is None:
                await report(f"Model package '{package_id}' no longer exists, skipped")
            else:
                packages.append(package)
        if not packages:
            return
        await self._push_tracker.track(backend_id, self._apply(backend_id, packages, report))

    async def _apply(self, backend_id: str, packages: List[ModelPackage], report: Report) -> None:
        try:
            await self._index_backend(backend_id)
        except Exception as exc:
            logger.warning(f"[MODEL_PACKAGES] Refreshing '{backend_id}' before fetching packages failed: {exc}")
        transport = transport_for(resolve_remote_backend_config(self._backend_registry, backend_id))
        files, problems, notes = await self._expand(backend_id, packages)
        files = await self._still_missing(files, transport)
        for note in notes:
            await report(note)
        total = len(files)
        if total:
            await report(f"Fetching model packages: 0 of {total} files")
        registry = await self._registry()
        step = max(1, total // _MILESTONES)
        finished = 0
        failures: List[str] = []

        async def one(package_file: _PackageFile) -> None:
            nonlocal finished
            try:
                error = await self._obtain(backend_id, package_file, transport, registry)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = f"{package_file.display_name}: {str(exc) or type(exc).__name__}"
            finished += 1
            if error:
                failures.append(error)
                logger.warning(f"[MODEL_PACKAGES] {error}")
                await report(f"Could not fetch {error}")
            if finished == total or finished % step == 0:
                await report(f"Fetching model packages: {finished} of {total} files")

        await asyncio.gather(*(one(package_file) for package_file in files))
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
                    else:
                        raise ValueError(f"unknown item kind '{item.get('kind')}'")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    problems.append(f"{package.name}: {self._describe_item(item)} ({str(exc) or type(exc).__name__})")
                    continue
                for package_file in found:
                    files.setdefault(package_file.key, package_file)
        return list(files.values()), problems, notes

    @staticmethod
    def _describe_item(item: Dict[str, Any]) -> str:
        if item.get("kind") == MODE_KIND:
            return f"{item.get('preset_id')} / {', '.join(normalize_item(item)['modes'])}"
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
        bundle_entry = await asyncio.to_thread(
            resolve_bundle_entry, model, self._models, self._locator, self._digests,
        )
        return _PackageFile(
            model_type=model.model_type or "",
            filename=model.filename,
            display_name=model.filename,
            bundle_entry=bundle_entry,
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

    async def _obtain(self, backend_id: str, package_file: _PackageFile, transport: Any, registry: Any) -> Optional[str]:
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
                await self._download(backend_id, source, url)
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

    async def _download(self, backend_id: str, source: PlanSource, url: str) -> None:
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
        await self._wait(download.id)

    async def _wait(self, download_id: str) -> None:
        mark: Any = None
        changed_at = self._clock()
        while True:
            current = await asyncio.to_thread(self._downloads.get_download, download_id)
            status = current.status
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


def _discard(_output: Any) -> None:
    return None
