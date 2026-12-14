from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from src.features.downloads.models import NO_PROVIDER, DownloadStatus
from src.features.models.locator import ModelFileUnavailable, ModelLocator
from src.features.models.repository import ModelRepository
from src.features.providers.base_provider import ProviderCapability
from src.features.providers.remote_download import BENIGN_DOWNLOAD_HEADERS
from src.features.remote_execution.model_bundle_builder import build_bundle_manifest
from src.features.remote_execution.model_bundle_staging import find_unstaged_entries, stage_model_bundle
from src.features.remote_execution.transfers import RemotePushTracker
from src.features.remote_execution.transport import WorkerTransport
from src.pipelines.outputs import GenerationOutput, ProgressGenerationOutput
from src.platform.filesystem.model_types import UNDEFINED_MODEL_TYPE
from src.platform.observability.logger import logger
from src.platform.worker_protocol import ModelBundleEntryV1

AUTO_FETCH_SETTING_KEY = "remote.auto_fetch_models"
GETTING_MODELS_STATE = "Getting models onto the remote GPU"
NO_SOURCE_HINT = "No download source is recorded for this file, so it had to be uploaded from this machine."

_ACTIVE_DOWNLOAD_STATUSES = (DownloadStatus.PENDING, DownloadStatus.DOWNLOADING, DownloadStatus.PAUSED)
_RUNNING_DOWNLOAD_STATUSES = (DownloadStatus.PENDING, DownloadStatus.DOWNLOADING)
DEFAULT_STALL_SECONDS = 900.0


class ModelWaitCancelled(Exception):
    pass


class FetchCancelled(Exception):
    pass


class FetchUnavailable(Exception):
    pass


def _describe_duration(seconds: float) -> str:
    if seconds >= 120:
        return f"{int(seconds // 60)} minutes"
    return f"{int(seconds)} seconds"


class RemoteModelStager:
    def __init__(
        self,
        *,
        settings: Any,
        model_repository: ModelRepository,
        model_locator: ModelLocator,
        downloads: Any,
        known_sources: Any,
        provider_registry: Callable[[], Any],
        push_tracker: RemotePushTracker,
        index_backend: Callable[[str], Awaitable[None]],
        poll_interval_seconds: float = 2.0,
        stall_seconds: float = DEFAULT_STALL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._settings = settings
        self._models = model_repository
        self._locator = model_locator
        self._downloads = downloads
        self._known_sources = known_sources
        self._provider_registry = provider_registry
        self._push_tracker = push_tracker
        self._index_backend = index_backend
        self._poll_interval = poll_interval_seconds
        self._stall_seconds = stall_seconds
        self._clock = clock
        self._sleep = sleep
        self._inflight: Dict[Tuple[str, str], asyncio.Task] = {}
        self._file_locks: Dict[str, asyncio.Lock] = {}
        self._file_users: Dict[str, int] = {}

    def enabled(self) -> bool:
        return bool(self._settings.get_setting(AUTO_FETCH_SETTING_KEY, True))

    def can_obtain(self, model_ids: Sequence[str]) -> bool:
        if not self.enabled():
            return False
        for model_id in model_ids:
            model = self._models.get_by_id(model_id, include_providers=True, include_tags=False)
            if model is None or model.is_directory or model.model_type == UNDEFINED_MODEL_TYPE:
                return False
            if self._source_url(model) is not None and model.sha256 and model.file_size is not None:
                continue
            try:
                self._locator.path_for_model(model_id)
            except ModelFileUnavailable:
                return False
        return True

    async def ensure(
        self,
        backend_id: str,
        entries: Sequence[ModelBundleEntryV1],
        transport: WorkerTransport,
        emit: Callable[[Optional[GenerationOutput]], None],
        cancelled: asyncio.Event,
    ) -> List[str]:
        tasks = [self._share(backend_id, entry, transport) for entry in entries]
        total = len(tasks)
        emit(self._progress(0, total))
        cancel_wait = asyncio.ensure_future(cancelled.wait())
        remaining = set(tasks)
        try:
            while remaining:
                done, _ = await asyncio.wait(remaining | {cancel_wait}, return_when=asyncio.FIRST_COMPLETED)
                if cancel_wait in done:
                    raise ModelWaitCancelled()
                remaining -= done
                emit(self._progress(total - len(remaining), total))
        finally:
            cancel_wait.cancel()
        return [error for error in (task.result() for task in tasks) if error]

    @staticmethod
    def _progress(done: int, total: int) -> ProgressGenerationOutput:
        return ProgressGenerationOutput(state=GETTING_MODELS_STATE, title=f"{done} of {total} ready")

    def _share(self, backend_id: str, entry: ModelBundleEntryV1, transport: WorkerTransport) -> asyncio.Task:
        key = (backend_id, entry.relative_path)
        task = self._inflight.get(key)
        if task is not None and not task.done():
            return task
        task = self._push_tracker.track(backend_id, self._obtain(backend_id, entry, transport))
        self._inflight[key] = task
        task.add_done_callback(lambda finished: self._release(key, finished))
        return task

    def _release(self, key: Tuple[str, str], finished: asyncio.Task) -> None:
        if self._inflight.get(key) is finished:
            del self._inflight[key]

    @asynccontextmanager
    async def _one_transfer_per_file(self, relative_path: str) -> AsyncIterator[bool]:
        lock = self._file_locks.setdefault(relative_path, asyncio.Lock())
        self._file_users[relative_path] = self._file_users.get(relative_path, 0) + 1
        contended = lock.locked()
        try:
            async with lock:
                yield contended
        finally:
            self._file_users[relative_path] -= 1
            if not self._file_users[relative_path]:
                del self._file_users[relative_path]
                self._file_locks.pop(relative_path, None)

    async def _obtain(self, backend_id: str, entry: ModelBundleEntryV1, transport: WorkerTransport) -> Optional[str]:
        async with self._one_transfer_per_file(entry.relative_path) as contended:
            return await self._obtain_exclusive(backend_id, entry, transport, contended)

    async def _obtain_exclusive(
        self, backend_id: str, entry: ModelBundleEntryV1, transport: WorkerTransport, contended: bool,
    ) -> Optional[str]:
        filename = Path(entry.relative_path).name
        manifest = build_bundle_manifest([entry])
        waited = contended
        try:
            waited = await self._wait_for_other_backends(backend_id, filename) or waited
            if waited and not await find_unstaged_entries(manifest, transport):
                return None
        except Exception as exc:
            logger.warning(f"[REMOTE_MODELS] Checking '{backend_id}' for {filename} after waiting failed: {exc}")

        fetch_error: Optional[str] = None
        fetched = False
        try:
            fetched = await self._fetch(backend_id, entry, filename)
            if fetched and not await find_unstaged_entries(manifest, transport):
                return None
        except FetchCancelled:
            return f"{filename}: its download was cancelled, so it was not sent to the worker either"
        except Exception as exc:
            fetch_error = str(exc) or type(exc).__name__
            logger.warning(f"[REMOTE_MODELS] Worker-side fetch of {filename} onto '{backend_id}' failed: {exc}")

        no_source = not fetched and fetch_error is None
        try:
            await stage_model_bundle(
                manifest, transport, _discard, model_repository=self._models, model_locator=self._locator,
            )
            if await find_unstaged_entries(manifest, transport):
                return self._both_failed(filename, fetch_error, "it did not arrive on the worker", no_source)
        except Exception as exc:
            return self._both_failed(filename, fetch_error, str(exc) or type(exc).__name__, no_source)

        try:
            await self._index_backend(backend_id)
        except Exception as exc:
            logger.warning(f"[REMOTE_MODELS] Refreshing '{backend_id}' after pushing {filename} failed: {exc}")
        return None

    @staticmethod
    def _both_failed(filename: str, fetch_error: Optional[str], push_error: str, no_source: bool) -> str:
        if fetch_error is None:
            if no_source:
                return f"{filename}: {push_error.rstrip('.')}. {NO_SOURCE_HINT}"
            return f"{filename}: {push_error}"
        return (
            f"{filename}: downloading it onto the worker failed ({fetch_error}) "
            f"and sending the local copy failed too ({push_error})"
        )

    async def _fetch(self, backend_id: str, entry: ModelBundleEntryV1, filename: str) -> bool:
        model = await asyncio.to_thread(
            self._models.get_by_identity, entry.role, filename, include_providers=True,
        )
        if model is None:
            return False
        url = self._source_url(model)
        by_checksum = url is None
        if by_checksum:
            url = await self._url_from_providers(model.sha256)
            if url is None:
                return False
        download = await self.adopt_download(backend_id, filename)
        if download is None:
            extra = {"provider_id": NO_PROVIDER} if by_checksum else {}
            download = await self._downloads.queue_model_download(
                url=url,
                model_type=entry.role,
                filename=filename,
                checksum_sha256=entry.digest.hex,
                destination_backend_id=backend_id,
                **extra,
            )
        try:
            return await self._follow(download.id)
        except (FetchCancelled, FetchUnavailable):
            raise
        except Exception as exc:
            if not by_checksum:
                raise
            raise RuntimeError(
                f"{exc} (the link came from a provider's checksum lookup and may point at a different file)"
            ) from exc

    async def _url_from_providers(self, sha256: Optional[str]) -> Optional[str]:
        if not sha256:
            return None
        try:
            registry = self._provider_registry()
            providers = registry.get_providers_with_capability(ProviderCapability.REMOTE_DOWNLOAD_BY_HASH)
        except Exception as exc:
            logger.warning(f"[REMOTE_MODELS] Provider registry unavailable for a checksum lookup: {exc}")
            return None
        for provider in providers:
            try:
                provider_id = provider.get_metadata().id
                if not registry.is_provider_initialized(provider_id):
                    continue
                ref = await provider.resolve_remote_download_by_hash(sha256)
            except NotImplementedError:
                continue
            except Exception as exc:
                logger.info(f"[REMOTE_MODELS] A provider could not resolve {sha256[:8]} by checksum: {exc}")
                continue
            if not ref.url or {name for name in ref.headers if name.lower() not in BENIGN_DOWNLOAD_HEADERS}:
                logger.warning(f"[REMOTE_MODELS] Provider '{provider_id}' returned a link needing credentials; ignored")
                continue
            return ref.url
        return None

    async def _follow(self, download_id: str) -> bool:
        mark: Any = None
        changed_at = self._clock()
        while True:
            current = await asyncio.to_thread(self._downloads.get_download, download_id)
            status = current.status
            if status == DownloadStatus.COMPLETED:
                return True
            if status == DownloadStatus.FAILED:
                raise RuntimeError(current.error_message or status.value)
            if status == DownloadStatus.CANCELLED:
                raise FetchCancelled()
            if status == DownloadStatus.PAUSED:
                raise FetchUnavailable("the download is paused")
            seen = (status, getattr(current, "downloaded_bytes", None), getattr(current, "progress", None))
            now = self._clock()
            if seen != mark:
                mark = seen
                changed_at = now
            elif now - changed_at >= self._stall_seconds:
                raise FetchUnavailable(f"the download made no progress for {_describe_duration(self._stall_seconds)}")
            await self._sleep(self._poll_interval)

    async def _wait_for_other_backends(self, backend_id: str, filename: str) -> bool:
        followed: set = set()
        while True:
            other = await self._running_elsewhere(backend_id, filename, followed)
            if other is None:
                return bool(followed)
            followed.add(other.id)
            try:
                await self._follow(other.id)
            except Exception as exc:
                logger.info(f"[REMOTE_MODELS] Stopped waiting for {filename} on another backend: {exc}")

    async def _running_elsewhere(self, backend_id: str, filename: str, followed: set) -> Any:
        for status in _RUNNING_DOWNLOAD_STATUSES:
            rows = await asyncio.to_thread(self._downloads.repo.get_all, status=status)
            for row in rows or []:
                destination = row.destination_backend_id
                if (
                    destination and destination != backend_id and row.id not in followed
                    and (row.filename or "").lower() == filename.lower()
                ):
                    return row
        return None

    async def adopt_download(self, backend_id: str, filename: str) -> Any:
        for status in _ACTIVE_DOWNLOAD_STATUSES:
            rows = await asyncio.to_thread(self._downloads.repo.get_all, status=status)
            for row in rows or []:
                if row.destination_backend_id == backend_id and (row.filename or "").lower() == filename.lower():
                    return row
        return None

    def _source_url(self, model: Any) -> Optional[str]:
        recorded = next((info.download_url for info in model.providers or [] if info.download_url), None)
        if recorded is not None:
            return recorded
        return self._known_sources.url_for(model.sha256, model.file_size)


def _discard(_output: Optional[GenerationOutput]) -> None:
    return None
