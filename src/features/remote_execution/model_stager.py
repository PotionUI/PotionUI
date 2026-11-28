from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from src.features.downloads.models import DownloadStatus
from src.features.models.locator import ModelFileUnavailable, ModelLocator
from src.features.models.repository import ModelRepository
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

_ACTIVE_DOWNLOAD_STATUSES = (DownloadStatus.PENDING, DownloadStatus.DOWNLOADING, DownloadStatus.PAUSED)


class ModelWaitCancelled(Exception):
    pass


class RemoteModelStager:
    def __init__(
        self,
        *,
        settings: Any,
        model_repository: ModelRepository,
        model_locator: ModelLocator,
        downloads: Any,
        push_tracker: RemotePushTracker,
        index_backend: Callable[[str], Awaitable[None]],
        poll_interval_seconds: float = 2.0,
    ) -> None:
        self._settings = settings
        self._models = model_repository
        self._locator = model_locator
        self._downloads = downloads
        self._push_tracker = push_tracker
        self._index_backend = index_backend
        self._poll_interval = poll_interval_seconds
        self._inflight: Dict[Tuple[str, str], asyncio.Task] = {}

    def enabled(self) -> bool:
        return bool(self._settings.get_setting(AUTO_FETCH_SETTING_KEY, True))

    def can_obtain(self, model_ids: Sequence[str]) -> bool:
        if not self.enabled():
            return False
        for model_id in model_ids:
            model = self._models.get_by_id(model_id, include_providers=True, include_tags=False)
            if model is None or model.is_directory or model.model_type == UNDEFINED_MODEL_TYPE:
                return False
            if self._source_url(model) is not None:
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

    async def _obtain(self, backend_id: str, entry: ModelBundleEntryV1, transport: WorkerTransport) -> Optional[str]:
        filename = Path(entry.relative_path).name
        manifest = build_bundle_manifest([entry])
        try:
            if await self._fetch(backend_id, entry, filename) and not await find_unstaged_entries(manifest, transport):
                return None
        except Exception as exc:
            logger.warning(f"[REMOTE_MODELS] Worker-side fetch of {filename} onto '{backend_id}' failed: {exc}")

        try:
            await stage_model_bundle(
                manifest, transport, _discard, model_repository=self._models, model_locator=self._locator,
            )
            if await find_unstaged_entries(manifest, transport):
                return f"{filename} did not arrive on the worker"
        except Exception as exc:
            return f"{filename}: {exc}"

        try:
            await self._index_backend(backend_id)
        except Exception as exc:
            logger.warning(f"[REMOTE_MODELS] Refreshing '{backend_id}' after pushing {filename} failed: {exc}")
        return None

    async def _fetch(self, backend_id: str, entry: ModelBundleEntryV1, filename: str) -> bool:
        model = await asyncio.to_thread(
            self._models.get_by_identity, entry.role, filename, include_providers=True,
        )
        url = self._source_url(model) if model is not None else None
        if url is None:
            return False
        download = await self._adopt(backend_id, filename)
        if download is None:
            download = await self._downloads.queue_model_download(
                url=url,
                model_type=entry.role,
                filename=filename,
                checksum_sha256=entry.digest.hex,
                destination_backend_id=backend_id,
            )
        while True:
            current = await asyncio.to_thread(self._downloads.get_download, download.id)
            if current.status == DownloadStatus.COMPLETED:
                return True
            if current.status in (DownloadStatus.FAILED, DownloadStatus.CANCELLED):
                raise RuntimeError(current.error_message or current.status.value)
            await asyncio.sleep(self._poll_interval)

    async def _adopt(self, backend_id: str, filename: str) -> Any:
        for status in _ACTIVE_DOWNLOAD_STATUSES:
            rows = await asyncio.to_thread(self._downloads.repo.get_all, status=status)
            for row in rows or []:
                if row.destination_backend_id == backend_id and (row.filename or "").lower() == filename.lower():
                    return row
        return None

    @staticmethod
    def _source_url(model: Any) -> Optional[str]:
        return next((info.download_url for info in model.providers or [] if info.download_url), None)


def _discard(_output: Optional[GenerationOutput]) -> None:
    return None
