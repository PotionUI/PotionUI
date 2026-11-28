"""Download worker for async file downloads.

Handles the actual downloading of files with:
- Async download queue with configurable concurrent workers
- Progress tracking with speed calculation
- Pause/Resume/Cancel functionality
- SHA256 checksum verification
- Auto-retry on failure
- WebSocket progress broadcasting
- Grouped-download (hf_repo) aggregate refresh

Provider authentication is resolved through the marketplace-provider seam
(`MarketplaceProviderBase.prepare_download` / `matches_download_url`) - core
never names a concrete provider.
"""

import asyncio
import aiohttp
import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional, Dict, List, Tuple, TYPE_CHECKING
from urllib.parse import urlparse

from src.features.downloads.exceptions import DownloadAuthenticationException
from src.features.downloads.models import NO_PROVIDER, Download, DownloadStatus, DownloadType, DownloadSettings
from src.features.downloads.repository import DownloadRepository
from src.platform.database.rows import now_utc
from src.platform.http.tls import aiohttp_connector, certificate_failure_message, is_certificate_error
from src.features.downloads.utils import (
    extension_for_content_type,
    extract_filename_from_content_disposition,
    extract_filename_from_url,
    safe_download_name,
    derived_download_name,
    hub_repo_from_url,
    verify_file_target,
)
from src.platform.websocket.download_connection_hub import DownloadConnectionHub

if TYPE_CHECKING:
    from src.features.backends.backend_registry import BackendRegistry
    from src.features.models.backend_indexer import BackendModelIndexer
    from src.platform.filesystem.model_roots import ModelRootResolver
    from src.platform.plugins import PluginRegistry

logger = logging.getLogger(__name__)

AFTER_COMPLETE_HOOK_TIMEOUT_S = 30.0

_GROUP_STATUS_EVENTS = {
    DownloadStatus.DOWNLOADING: 'started',
    DownloadStatus.COMPLETED: 'completed',
    DownloadStatus.FAILED: 'failed',
    DownloadStatus.CANCELLED: 'cancelled',
    DownloadStatus.PAUSED: 'paused',
}


def _default_provider_registry():
    from src.features.providers.registry import get_provider_registry

    return get_provider_registry()


def _default_backend_model_indexer():
    from src.features.models.backend_indexer import backend_model_indexer

    return backend_model_indexer


def _relative_depot_path(download: Download, resolver: "ModelRootResolver") -> str:
    """`download.destination_path` re-expressed as a depot-relative path -
    the same `{type_directory}/{filename}` shape a worker's own depot listing
    and the backend indexer use. `destination_path` can now be resolved
    against any model root (see `DownloadQueue.queue_model_download`), so this
    is computed from the logical location (`type_dir/rel_path`) rather than
    with `os.path.relpath` against a single root.
    """
    loc = resolver.to_logical(download.destination_path) if resolver is not None else None
    if loc is not None:
        return loc.logical_ref
    return Path(download.destination_path).name


class DownloadWorker:
    """
    Handles async download operations with worker queue.

    Features:
    - Multiple concurrent download workers
    - Progress tracking with speed calculation
    - Pause/Resume/Cancel functionality
    - Provider authentication via the provider seam
    - Checksum verification
    - Auto-retry on failure
    """

    def __init__(
        self,
        settings: DownloadSettings,
        repo: DownloadRepository,
        connection_hub: DownloadConnectionHub,
        provider_registry_factory: Optional[Callable] = None,
        backend_registry: Optional["BackendRegistry"] = None,
        backend_model_indexer: Optional["BackendModelIndexer"] = None,
        worker_transport_override=None,
        resolver: Optional["ModelRootResolver"] = None,
        local_model_indexer: Optional[Callable[[str], Dict[str, Any]]] = None,
        verify_throttle: Optional[Callable[[], Any]] = None,
        plugin_registry: Optional["PluginRegistry"] = None,
    ):
        """Initialize download worker.

        Args:
            settings: Download service settings
            repo: Download repository for data access
            connection_hub: WebSocket broadcast surface for progress/status
            provider_registry_factory: Returns the ProviderRegistry; injectable
                for tests, defaults to the module-level registry (resolved lazily)
            backend_registry: Resolves a download's `destination_backend_id`
                to its `native.remote` backend config/instance. `None` means
                this worker can never run a remote-destination download (any
                row with one set fails with a clear error).
            backend_model_indexer: Re-indexes the destination backend after a
                remote fetch completes. Defaults to the module-level singleton.
            worker_transport_override: Test-only seam (an `httpx.ASGITransport`
                pointed at a real worker app, never a real socket) forwarded to
                every `WorkerTransport` a remote-destination download builds.
                Always `None` in production.
            plugin_registry: Fires `download.after_complete` once a download
                has landed and (for a local model) been indexed. `None` means
                no hook is fired.
        """
        self.settings = settings
        self.repo = repo
        self.conn = connection_hub
        self._provider_registry_factory = provider_registry_factory or _default_provider_registry
        self.backend_registry = backend_registry
        self.backend_model_indexer = backend_model_indexer or _default_backend_model_indexer()
        self._worker_transport_override = worker_transport_override
        self.resolver = resolver
        self.local_model_indexer = local_model_indexer
        self.verify_throttle = verify_throttle
        self.plugins = plugin_registry

        # Worker management
        self.queue: asyncio.Queue = asyncio.Queue()
        self._adopt_lock = asyncio.Lock()
        self.workers: List[asyncio.Task] = []
        self.active_downloads: Dict[str, asyncio.Task] = {}
        self._remote_destinations: Dict[str, str] = {}
        self.paused_downloads: set = set()
        self.cancelled_downloads: set = set()
        self._streamed_digests: Dict[str, str] = {}

        # HTTP session
        self.session: Optional[aiohttp.ClientSession] = None

        # State
        self.running = False

    # ========== Lifecycle ==========

    async def start(self) -> None:
        """Start the download worker and processing queue."""
        if self.running:
            logger.warning("Download worker is already running")
            return

        self.running = True

        timeout = aiohttp.ClientTimeout(total=3600, connect=30)
        self.session = aiohttp.ClientSession(timeout=timeout, connector=aiohttp_connector())

        # Start workers
        for i in range(self.settings.max_concurrent_downloads):
            worker = asyncio.create_task(self._worker(i))
            self.workers.append(worker)

        # Resume any downloads that were in progress
        await self._resume_pending_downloads()

        logger.info(f"Download worker started with {self.settings.max_concurrent_downloads} workers")

    async def stop(self) -> None:
        """Stop the download worker gracefully."""
        self.running = False

        # Cancel all active downloads
        for download_id, task in self.active_downloads.items():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        # Cancel workers
        for worker in self.workers:
            worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass

        self.workers.clear()
        self.active_downloads.clear()

        # Close HTTP session
        if self.session:
            await self.session.close()
            self.session = None

        logger.info("Download worker stopped")

    # ========== Queue Management ==========

    async def enqueue(self, download_id: str) -> None:
        """Add a download to the processing queue.

        Args:
            download_id: ID of the download to queue
        """
        await self.queue.put(download_id)

    async def pause(self, download_id: str) -> bool:
        """Pause an active download.

        Args:
            download_id: ID of the download to pause

        Returns:
            True if download was paused, False otherwise
        """
        download = self.repo.get_by_id(download_id)
        if not download:
            return False

        if download.status != DownloadStatus.DOWNLOADING:
            return False

        # Mark as paused
        self.paused_downloads.add(download_id)

        # Cancel the active task if running
        if download_id in self.active_downloads:
            self.active_downloads[download_id].cancel()

        logger.info(f"Paused download: {download.filename}")
        return True

    async def resume(self, download_id: str) -> bool:
        """Resume a paused download.

        Args:
            download_id: ID of the download to resume

        Returns:
            True if download was resumed, False otherwise
        """
        download = self.repo.get_by_id(download_id)
        if not download:
            return False

        if download.status not in (DownloadStatus.PAUSED, DownloadStatus.FAILED):
            return False

        # Remove from paused set
        self.paused_downloads.discard(download_id)

        # Reset status to pending
        self.repo.update_status(download_id, DownloadStatus.PENDING)

        # Re-queue
        await self.queue.put(download_id)

        logger.info(f"Resumed download: {download.filename}")
        return True

    async def cancel(self, download_id: str) -> bool:
        """Cancel an active or pending download.

        Args:
            download_id: ID of the download to cancel

        Returns:
            True if download was cancelled, False otherwise
        """
        download = self.repo.get_by_id(download_id)
        if not download:
            return False

        if download.status in (DownloadStatus.COMPLETED, DownloadStatus.CANCELLED):
            return False

        # Mark as cancelled
        self.cancelled_downloads.add(download_id)
        self.paused_downloads.discard(download_id)

        # Cancel active task if running
        if download_id in self.active_downloads:
            self.active_downloads[download_id].cancel()
        else:
            # Not currently running, just update status
            self.repo.update_status(download_id, DownloadStatus.CANCELLED)

        # Delete partial file if exists
        temp_path = Path(download.destination_path + '.part')
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception as e:
                logger.warning(f"Failed to delete partial file: {e}")

        logger.info(f"Cancelled download: {download.filename}")
        return True

    async def retry(self, download_id: str) -> bool:
        """Retry a download that ended in a terminal state (failed, cancelled,
        or completed - "download again").

        Args:
            download_id: ID of the download to retry

        Returns:
            True if download was queued for retry, False otherwise
        """
        download = self.repo.get_by_id(download_id)
        if not download:
            return False

        if download.status not in (DownloadStatus.FAILED, DownloadStatus.CANCELLED, DownloadStatus.COMPLETED):
            return False

        # Reset to pending, clearing bytes/progress/speed/error from the
        # previous attempt
        self.repo.reset_for_retry(download_id)

        # Re-queue
        await self.queue.put(download_id)

        logger.info(f"Retrying download: {download.filename}")
        return True

    def get_queue_position(self) -> int:
        """Get current queue size."""
        return self.queue.qsize()

    # ========== Worker Operations ==========

    async def _worker(self, worker_id: int) -> None:
        """Worker coroutine that processes downloads from the queue.

        Args:
            worker_id: ID of this worker for logging
        """
        logger.debug(f"Download worker {worker_id} started")

        while self.running:
            try:
                # Get download ID from queue with timeout
                try:
                    download_id = await asyncio.wait_for(
                        self.queue.get(),
                        timeout=5.0
                    )
                except asyncio.TimeoutError:
                    continue

                # Skip if cancelled
                if download_id in self.cancelled_downloads:
                    self.cancelled_downloads.discard(download_id)
                    continue

                # Skip if paused
                if download_id in self.paused_downloads:
                    continue

                # Process download
                await self._process_download(download_id)

            except asyncio.CancelledError:
                break
            except RuntimeError as e:
                # This task's own event loop is gone (closed out from under
                # it - see PersistentLoop, which replaces a dead consumer
                # rather than trying to keep this one alive). Every further
                # `await` here would raise the exact same way, including
                # during interpreter/task finalization - which, caught by a
                # bare `except Exception` with no exit, reproduces
                # synchronously and indefinitely (verified: this task then
                # spins forever consuming CPU instead of settling as
                # garbage). Retrying can't succeed, so stop this worker
                # cleanly instead.
                logger.error(f"Worker {worker_id} stopping (its event loop is gone): {e}")
                break
            except Exception as e:
                logger.error(f"Worker {worker_id} error: {e}")

        logger.debug(f"Download worker {worker_id} stopped")

    async def _process_download(self, download_id: str) -> None:
        """Process a single download.

        Args:
            download_id: ID of the download to process
        """
        download = self.repo.get_by_id(download_id)
        if not download:
            logger.error(f"Download {download_id} not found")
            return

        if download.type == DownloadType.HF_REPO:
            # Grouped parents are aggregates - only their children carry bytes.
            logger.warning(f"Refusing to byte-download grouped parent {download_id}")
            return

        # Track active download
        task = asyncio.current_task()
        self.active_downloads[download_id] = task

        try:
            # Update status to downloading
            self.repo.update_status(download_id, DownloadStatus.DOWNLOADING)
            download.status = DownloadStatus.DOWNLOADING
            download.started_at = now_utc()

            # Notify via WebSocket
            await self.conn.send_download_status(
                download_id,
                'started',
                download.filename
            )
            await self._refresh_group(download)

            # Perform download - straight to a worker's depot when a
            # destination backend is set, otherwise onto this host's disk.
            is_remote = bool(download.destination_backend_id)
            if is_remote:
                self._remote_destinations[download_id] = download.destination_backend_id
            success = await self._fetch_remote(download) if is_remote else await self._download_file(download)

            if success:
                # Verify checksum if provided. A remote fetch's digest is
                # verified worker-side (ModelFetchRequestV1.expected_digest) -
                # there is no local file here to re-hash.
                if download.checksum_sha256 and self.settings.verify_checksum and not is_remote:
                    if not await self._verify_checksum(download):
                        raise Exception("Checksum verification failed")
                self._streamed_digests.pop(download_id, None)

                indexed = None
                if is_remote:
                    warning = await self._index_remote_backend(download)
                else:
                    indexed = await self._index_local_download(download)
                    warning = (indexed or {}).get("warning")

                self.repo.update_status(download_id, DownloadStatus.COMPLETED, warning)

                await self.conn.send_download_status(
                    download_id,
                    'completed',
                    download.filename,
                    path=download.destination_path
                )

                await self.conn.send_notification(
                    'download',
                    'success',
                    'Download Complete',
                    f'{download.filename} has been downloaded successfully'
                )
                await self._refresh_group(download)

                logger.info(f"Download completed: {download.filename}")

                await self._fire_after_complete(download, indexed)

        except asyncio.CancelledError:
            # Download was cancelled
            if download_id in self.cancelled_downloads:
                self.repo.update_status(download_id, DownloadStatus.CANCELLED)
                self.cancelled_downloads.discard(download_id)

                await self.conn.send_download_status(
                    download_id,
                    'cancelled',
                    download.filename
                )
            else:
                # Paused or service stopping
                self.repo.update_status(download_id, DownloadStatus.PAUSED)
                await self.conn.send_download_status(
                    download_id,
                    'paused',
                    download.filename
                )
            await self._refresh_group(download)

        except DownloadAuthenticationException as e:
            # Auth/permission failures (401/403) never succeed on retry - the
            # credentials or license acceptance won't change between attempts,
            # so burning the retry budget just delays an actionable message.
            error_message = str(e)
            logger.warning(f"Download failed for {download.filename} (authentication): {error_message}")

            self.repo.update_status(download_id, DownloadStatus.FAILED, error_message)
            gated_repo = self._gated_repo(download)
            self.repo.mark_gated(download_id, gated_repo)

            await self.conn.send_download_status(
                download_id,
                'failed',
                download.filename,
                error_message=error_message,
                gated=True,
                gated_repo=gated_repo
            )

            await self.conn.send_notification(
                'download',
                'error',
                'Download Failed',
                f'{download.filename}: {error_message}'
            )
            await self._refresh_group(download)

        except Exception as e:
            error_message = str(e)
            logger.error(f"Download failed for {download.filename}: {error_message}")

            certificate_error = is_certificate_error(e)
            current_retries = None
            if certificate_error:
                host = getattr(e, "host", None) or urlparse(download.url).hostname or "the source"
                error_message = certificate_failure_message(host)
            else:
                current_retries = self.repo.increment_retry(download_id)

            if (
                current_retries is not None
                and self.settings.auto_retry_failed
                and current_retries <= self.settings.max_retries
            ):
                # Re-queue for retry
                logger.info(f"Retrying download {download.filename} (attempt {current_retries})")
                await self.queue.put(download_id)

                await self.conn.send_download_status(
                    download_id,
                    'retrying',
                    download.filename,
                    error_message=f"Retry {current_retries}/{self.settings.max_retries}"
                )
            else:
                # Max retries reached or auto-retry disabled
                self.repo.update_status(download_id, DownloadStatus.FAILED, error_message)

                await self.conn.send_download_status(
                    download_id,
                    'failed',
                    download.filename,
                    error_message=error_message
                )

                await self.conn.send_notification(
                    'download',
                    'error',
                    'Download Failed',
                    f'{download.filename}: {error_message}'
                )
                await self._refresh_group(download)

        finally:
            self._streamed_digests.pop(download_id, None)
            self._remote_destinations.pop(download_id, None)
            # Remove from active downloads
            if download_id in self.active_downloads:
                del self.active_downloads[download_id]

    def is_transferring_to(self, backend_id: str) -> bool:
        return backend_id in tuple(self._remote_destinations.values())

    # ========== Provider resolution ==========

    def _resolve_provider(self, download: Download):
        """The marketplace provider that authenticates this download, if any.

        An explicit `provider_id` wins; otherwise every registered provider is
        asked whether it recognizes the URL (`matches_download_url`).
        """
        try:
            registry = self._provider_registry_factory()
        except Exception as e:
            logger.warning(f"Provider registry unavailable: {e}")
            return None
        if registry is None:
            return None

        if download.provider_id == NO_PROVIDER:
            return None

        if download.provider_id:
            provider = registry.get_provider(download.provider_id)
            if provider is None:
                logger.warning(f"Provider {download.provider_id} not found")
            return provider

        try:
            return registry.find_provider_for_url(download.url)
        except Exception as e:
            logger.warning(f"Provider URL matching failed: {e}")
            return None

    def _repo_label(self, download: Download) -> str:
        """A human-readable name for what's being fetched: the owning
        hf_repo group's `repo_id` if this is a grouped child, else the
        download's own `repo_id`/filename."""
        if download.group_id:
            parent = self.repo.get_by_id(download.group_id)
            if parent is not None and parent.repo_id:
                return parent.repo_id
        return download.repo_id or download.filename

    def _gated_repo(self, download: Download) -> Optional[str]:
        if download.group_id:
            parent = self.repo.get_by_id(download.group_id)
            if parent is not None and parent.repo_id:
                return parent.repo_id
        return download.repo_id or hub_repo_from_url(download.url)

    def _auth_failure_message(self, download: Download, status: int, provider) -> str:
        """An actionable message for a 401/403 on a download - names what
        was being fetched, states it's gated, and points at where the fix
        lives (the owning provider's settings) without core hardcoding a
        provider identifier."""
        label = self._repo_label(download)
        host = urlparse(download.url).hostname or "the source"
        provider_name = provider.get_metadata().name if provider else host
        return (
            f"Access denied (HTTP {status}) fetching '{label}' from {host} - "
            f"this repo is gated or private. Configure a valid {provider_name} "
            f"access token in Admin -> Plugins, and make sure the token's "
            f"account has accepted this model's license on {host}."
        )

    async def _download_file(self, download: Download) -> bool:
        """Download a file with progress tracking.

        Supports:
        - Chunked downloads
        - Resume via Range header
        - Progress tracking
        - Speed calculation
        - Provider authentication (headers/URL rewriting/redirect dances,
          all owned by the provider via `prepare_download`)

        Args:
            download: The download object

        Returns:
            True if download completed successfully
        """
        if not self.session:
            raise Exception("Download worker not started")

        # Ensure destination directory exists
        dest_path = Path(download.destination_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        # Check if partial file exists for resume
        temp_path = Path(str(dest_path) + '.part')
        self._verify_write_targets(dest_path, temp_path)
        resume_from = 0
        if temp_path.exists():
            resume_from = temp_path.stat().st_size
            download.downloaded_bytes = resume_from

        # Prepare headers and let the owning provider authenticate/rewrite the URL
        headers = {}
        download_url = download.url
        logger.info(f"Starting download for {download.filename}, provider_id={download.provider_id}")

        name_is_open = not download.filename_supplied

        provider = self._resolve_provider(download)
        if provider:
            logger.debug(f"Using provider: {provider.provider_id}")

            if name_is_open:
                provider_name = await self._provider_filename(provider, download.url)
                if provider_name:
                    dest_path, temp_path, resume_from = await self._adopt_filename(download, provider_name)
                    name_is_open = False

            download_url = await provider.prepare_download(self.session, download_url, headers)

            if name_is_open and download_url != download.url:
                extracted_filename = extract_filename_from_url(download_url)
                if extracted_filename and extracted_filename != download.filename:
                    dest_path, temp_path, resume_from = await self._adopt_filename(download, extracted_filename)
                    name_is_open = False

        if resume_from > 0:
            headers['Range'] = f'bytes={resume_from}-'
            logger.info(f"Resuming download from byte {resume_from}")

        # Start download
        async with self.session.get(download_url, headers=headers) as response:
            # Check response status
            if response.status == 416:
                # Range not satisfiable - file may be complete
                if temp_path.exists():
                    self._verify_write_targets(dest_path, temp_path)
                    # Path.replace, not rename: on Windows, rename() raises
                    # FileExistsError when dest_path already exists (a
                    # re-download); replace() atomically overwrites on both
                    # platforms, matching POSIX rename's behaviour.
                    temp_path.replace(dest_path)
                    return True
                raise Exception("Invalid range request")

            if response.status in (401, 403):
                raise DownloadAuthenticationException(
                    self._auth_failure_message(download, response.status, provider)
                )

            if response.status not in (200, 206):
                raise Exception(f"HTTP {response.status}: {response.reason}")

            # Validate Content-Type - catch HTML responses
            content_type = response.headers.get('Content-Type', '')
            if 'text/html' in content_type.lower():
                raise Exception(
                    f"Server returned HTML instead of a file. "
                    f"This usually means authentication failed or the model requires special permissions."
                )

            if name_is_open:
                header_name = derived_download_name(
                    extract_filename_from_content_disposition(response.headers.get('Content-Disposition', ''))
                )
                if not header_name and not os.path.splitext(download.filename)[1]:
                    extension = extension_for_content_type(content_type)
                    header_name = derived_download_name(download.filename + extension) if extension else None
                if header_name and header_name != download.filename:
                    dest_path, temp_path, resume_from = await self._adopt_filename(download, header_name)

            # Get total size
            content_length = response.headers.get('Content-Length')
            if content_length:
                if response.status == 206:
                    # Partial content - parse content range
                    content_range = response.headers.get('Content-Range', '')
                    if '/' in content_range:
                        download.total_bytes = int(content_range.split('/')[-1])
                    else:
                        download.total_bytes = resume_from + int(content_length)
                else:
                    download.total_bytes = int(content_length)

            # Update total bytes in database
            if download.total_bytes:
                self.repo.update_total_bytes(download.id, download.total_bytes)
                self.repo.update_progress(
                    download.id,
                    download.progress,
                    download.downloaded_bytes,
                    None
                )

            # Download in chunks
            chunk_size = self.settings.chunk_size_kb * 1024
            if response.status != 206:
                resume_from = 0
                download.downloaded_bytes = 0
            mode = 'ab' if resume_from > 0 else 'wb'

            downloaded = resume_from
            last_update = asyncio.get_event_loop().time()
            last_downloaded = downloaded
            speed = 0.0

            hasher = hashlib.sha256()
            hashed = 0
            if resume_from > 0:
                hashed = await asyncio.to_thread(self._hash_prefix, temp_path, hasher)

            with open(temp_path, mode) as f:
                async for chunk in response.content.iter_chunked(chunk_size):
                    # Check for cancellation
                    if download.id in self.cancelled_downloads:
                        raise asyncio.CancelledError()

                    # Check for pause
                    if download.id in self.paused_downloads:
                        raise asyncio.CancelledError()

                    # Write chunk
                    f.write(chunk)
                    hasher.update(chunk)
                    hashed += len(chunk)
                    downloaded += len(chunk)

                    # Calculate speed and progress
                    current_time = asyncio.get_event_loop().time()
                    elapsed = current_time - last_update

                    if elapsed >= 0.5:  # Update every 500ms
                        speed = (downloaded - last_downloaded) / elapsed
                        last_downloaded = downloaded
                        last_update = current_time

                        # Calculate progress
                        progress = downloaded / download.total_bytes if download.total_bytes else 0

                        # Update database
                        self.repo.update_progress(download.id, progress, downloaded, speed)

                        # Send WebSocket update
                        await self.conn.send_download_progress(
                            download.id,
                            progress,
                            downloaded,
                            download.total_bytes,
                            speed,
                            download.filename
                        )
                        await self._refresh_group(download, broadcast_status=False)

        # Rename temp file to final destination
        logger.debug(f"Download loop finished. Downloaded {downloaded} bytes, total_bytes={download.total_bytes}")
        self._verify_write_targets(dest_path, temp_path)
        # Path.replace, not rename: on Windows, rename() raises FileExistsError
        # when dest_path already exists (a re-download); replace() atomically
        # overwrites on both platforms, matching POSIX rename's behaviour.
        temp_path.replace(dest_path)
        self._record_streamed_digest(download, dest_path, hasher.hexdigest(), hashed)

        # Final progress update
        self.repo.update_progress(download.id, 1.0, download.total_bytes or downloaded, speed)

        await self.conn.send_download_progress(
            download.id,
            1.0,
            download.total_bytes or downloaded,
            download.total_bytes,
            speed,
            download.filename
        )

        return True

    # ========== Remote destination (straight onto a worker's depot) ==========

    async def _fetch_remote(self, download: Download) -> bool:
        """Resolve `download.url` to a credential-free URL and have
        `download.destination_backend_id`'s worker pull it directly into its
        depot, bridging the worker's own transfer record into the same
        progress/status broadcasts a local download sends.
        """
        from src.features.models.jobs import DOWNLOAD_POLL_INTERVAL_SECONDS
        from src.features.providers.remote_download import (
            RemoteDownloadResolutionError,
            resolve_url_remote_download,
        )
        from src.features.remote_execution.ops import (
            RemoteModelsBackendError,
            resolve_remote_backend_config,
            transport_for,
        )
        from src.platform.worker_protocol import ContentDigest
        from src.platform.worker_protocol.model_fetch import ModelFetchRequestV1

        provider = self._resolve_provider(download)
        try:
            ref = await resolve_url_remote_download(provider, self.session, download.url)
        except RemoteDownloadResolutionError as exc:
            raise DownloadAuthenticationException(str(exc))

        try:
            config = resolve_remote_backend_config(self.backend_registry, download.destination_backend_id)
        except RemoteModelsBackendError as exc:
            raise DownloadAuthenticationException(str(exc))

        transport = transport_for(config, transport_override=self._worker_transport_override)
        request = ModelFetchRequestV1(
            relative_path=_relative_depot_path(download, self.resolver),
            url=ref.url,
            headers=ref.headers or None,
            expected_digest=ContentDigest(algorithm="sha256", hex=download.checksum_sha256.lower())
            if download.checksum_sha256 else None,
        )
        transfer_id = await transport.fetch_model(request)
        transfer = await self._poll_remote_transfer(
            transport, transfer_id, download, DOWNLOAD_POLL_INTERVAL_SECONDS,
        )

        if transfer["state"] == "failed":
            raise Exception(transfer.get("error") or "Remote fetch failed on the worker")

        download.total_bytes = transfer.get("size_bytes") or transfer.get("total_bytes")
        download.downloaded_bytes = download.total_bytes or 0
        download.checksum_sha256 = download.checksum_sha256 or transfer.get("digest")
        self.repo.update_total_bytes(download.id, download.total_bytes)
        self.repo.update_progress(download.id, 1.0, download.downloaded_bytes, None)
        await self.conn.send_download_progress(
            download.id, 1.0, download.downloaded_bytes, download.total_bytes, None, download.filename,
        )
        return True

    async def _poll_remote_transfer(self, transport, transfer_id: str, download: Download, interval: float) -> dict:
        """Poll the worker's transfer registry for `transfer_id` until it
        leaves the `running` state, bridging byte-level progress into the
        same broadcasts a local download's chunk loop sends."""
        while True:
            transfers = await transport.list_transfers()
            transfer = next((t for t in transfers if t["id"] == transfer_id), None)
            if transfer is None:
                return {"state": "failed", "error": "transfer disappeared from the worker"}
            if transfer["state"] != "running":
                return transfer

            total = transfer.get("total_bytes")
            received = transfer.get("received_bytes", 0)
            progress = (received / total) if total else 0.0
            self.repo.update_progress(download.id, progress, received, None)
            if total:
                self.repo.update_total_bytes(download.id, total)
            await self.conn.send_download_progress(
                download.id, progress, received, total, None, download.filename,
            )
            await self._refresh_group(download, broadcast_status=False)

            if download.id in self.cancelled_downloads or download.id in self.paused_downloads:
                raise asyncio.CancelledError()

            await asyncio.sleep(interval)

    async def _index_remote_backend(self, download: Download) -> Optional[str]:
        if self.backend_registry is None:
            return None
        backend = self.backend_registry.get_backend(download.destination_backend_id)
        if backend is None:
            return None
        try:
            await self.backend_model_indexer.index_backend(backend)
        except Exception as exc:
            logger.warning(f"Indexing backend '{download.destination_backend_id}' after remote fetch failed: {exc}")
            return f"Downloaded, but the catalog could not be refreshed automatically: {exc}"
        return None

    async def _index_local_download(self, download: Download) -> Optional[Dict[str, Any]]:
        if (
            self.local_model_indexer is None
            or download.type != DownloadType.MODEL
            or download.group_id
        ):
            await self._reconcile_local_native_availability()
            return None

        try:
            fresh = await asyncio.to_thread(self.repo.get_by_id, download.id)
            path = (fresh.destination_path if fresh else None) or download.destination_path
            result = await asyncio.to_thread(self.local_model_indexer, path)
        except Exception as exc:
            logger.warning(f"Indexing downloaded model '{download.filename}' failed: {exc}")
            return None
        if result.get("duplicate_of"):
            logger.warning(
                f"Downloaded {download.filename} is the same file as {result['duplicate_of']['path']}; not indexed twice"
            )
        warning = result.get("warning")
        if warning:
            logger.warning(f"Classifying downloaded model '{download.filename}': {warning}")
        return result

    async def _fire_after_complete(self, download: Download, indexed: Optional[Dict[str, Any]]) -> None:
        if self.plugins is None:
            return
        try:
            await asyncio.wait_for(
                asyncio.to_thread(self._execute_after_complete, download, indexed),
                timeout=AFTER_COMPLETE_HOOK_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"download.after_complete for '{download.filename}' is still running after "
                f"{AFTER_COMPLETE_HOOK_TIMEOUT_S:g}s; not waiting for it"
            )
        except Exception as exc:
            logger.warning(f"download.after_complete for '{download.filename}' failed: {exc}")

    def _execute_after_complete(self, download: Download, indexed: Optional[Dict[str, Any]]) -> None:
        from src.features.downloads.hooks import DOWNLOAD_HOOKS
        from src.platform.plugins.hooks import execute_hook

        fresh = self.repo.get_by_id(download.id) or download
        duplicate_of = (indexed or {}).get("duplicate_of") or {}
        execute_hook(self.plugins, DOWNLOAD_HOOKS.after_complete, {
            "download_id": download.id,
            "url": download.url,
            "type": download.type.value if hasattr(download.type, "value") else str(download.type),
            "filename": fresh.filename,
            "destination_path": fresh.destination_path,
            "checksum_sha256": download.checksum_sha256,
            "created_by": download.created_by,
            "destination_backend_id": download.destination_backend_id,
            "model_id": (indexed or {}).get("model_id"),
            "duplicate_of": duplicate_of.get("model_id"),
            "warning": (indexed or {}).get("warning"),
        })

    async def _reconcile_local_native_availability(self) -> None:
        from src.features.models.native_availability_reconciler import (
            native_availability_projector,
        )

        await native_availability_projector.reconcile(self.backend_registry)

    # ========== Group aggregation ==========

    async def _refresh_group(self, download: Download, broadcast_status: bool = True) -> None:
        """Recompute and broadcast the aggregate state of a grouped parent
        after one of its children moved."""
        if not download.group_id:
            return

        try:
            parent, status_changed = self.repo.refresh_group(download.group_id)
        except Exception as e:
            logger.error(f"Failed to refresh download group {download.group_id}: {e}")
            return
        if parent is None:
            return

        await self.conn.send_download_progress(
            parent.id,
            parent.progress,
            parent.downloaded_bytes,
            parent.total_bytes,
            parent.speed_bytes_per_sec,
            parent.filename
        )

        if broadcast_status and status_changed:
            event = _GROUP_STATUS_EVENTS.get(parent.status)
            if event:
                await self.conn.send_download_status(
                    parent.id,
                    event,
                    parent.filename,
                    error_message=parent.error_message,
                    path=parent.destination_path if parent.status == DownloadStatus.COMPLETED else None
                )
            if parent.status == DownloadStatus.COMPLETED:
                await self.conn.send_notification(
                    'download',
                    'success',
                    'Download Complete',
                    f'{parent.filename} has been downloaded successfully'
                )

    @staticmethod
    def _hash_prefix(path: Path, hasher: Any) -> int:
        total = 0
        with open(path, 'rb') as handle:
            while chunk := handle.read(4 * 1024 * 1024):
                hasher.update(chunk)
                total += len(chunk)
        return total

    def _record_streamed_digest(self, download: Download, dest_path: Path, digest: str, hashed: int) -> None:
        try:
            stat = os.stat(dest_path)
        except OSError:
            return
        if stat.st_size != hashed:
            return
        if download.checksum_sha256:
            self._streamed_digests[download.id] = digest
        self._seed_hash_cache(str(dest_path), digest, stat.st_size, stat.st_mtime_ns)

    @staticmethod
    def _seed_hash_cache(destination_path: str, digest: str, size: int, mtime_ns: int) -> None:
        try:
            from src.features.models.hash_cache_repository import model_hash_cache_repo

            model_hash_cache_repo.put(str(Path(destination_path)), size, mtime_ns, digest)
        except Exception as e:
            logger.debug(f"Could not seed the model hash cache for {destination_path}: {e}")

    @staticmethod
    def _hash_for_verification(path: str, pacing: Optional[Any]) -> Tuple[str, os.stat_result]:
        from src.features.models.file_digest import read_chunks

        before = os.stat(path)
        digest = hashlib.sha256()
        for chunk in read_chunks(path, pacing=pacing):
            digest.update(chunk)
        return digest.hexdigest().lower(), before

    async def _verify_checksum(self, download: Download) -> bool:
        """Verify SHA256 checksum of downloaded file.

        Args:
            download: The download with checksum to verify

        Returns:
            True if checksum matches, False otherwise
        """
        if not download.checksum_sha256:
            return True

        logger.info(f"Verifying checksum for {download.filename}")

        streamed = self._streamed_digests.pop(download.id, None)
        if streamed is not None:
            if streamed != download.checksum_sha256.lower():
                logger.error(
                    f"Checksum mismatch for {download.filename}: expected {download.checksum_sha256.lower()}, got {streamed}"
                )
                return False
            logger.info(f"Checksum verified for {download.filename}")
            return True

        try:
            pacing = self.verify_throttle() if self.verify_throttle is not None else None
            calculated, before = await asyncio.to_thread(
                self._hash_for_verification, download.destination_path, pacing
            )

            expected = download.checksum_sha256.lower()

            if calculated != expected:
                logger.error(f"Checksum mismatch for {download.filename}: expected {expected}, got {calculated}")
                return False

            logger.info(f"Checksum verified for {download.filename}")
            self._seed_hash_cache(download.destination_path, calculated, before.st_size, before.st_mtime_ns)
            return True

        except Exception as e:
            logger.error(f"Checksum verification error for {download.filename}: {e}")
            return False

    def _verify_write_targets(self, dest_path: Path, temp_path: Path) -> None:
        """The final file and its `.part` sibling are writable inside the
        destination directory the queue already contained against the depot.

        Re-run at each write, resume and rename boundary: the check is taken
        against the filesystem as it stands, so repeating it is what narrows
        the window, not a redundancy (see `verify_file_target`'s honest
        statement of what it does not guarantee).
        """
        approved_dir = dest_path.parent
        verify_file_target(dest_path, approved_dir)
        verify_file_target(temp_path, approved_dir)

    async def _provider_filename(self, provider, url: str) -> Optional[str]:
        try:
            return derived_download_name(await provider.resolve_download_filename(self.session, url))
        except Exception as e:
            logger.warning(f"Provider filename lookup failed for {url}: {e}")
            return None

    def _claim_temp_path(self, download: Download, new_dest: Path, old_temp: Path, new_temp: Path) -> bool:
        if new_dest.exists() or self.repo.is_destination_claimed(str(new_dest), download.id):
            return False
        if old_temp.exists():
            return not new_temp.exists()
        try:
            with open(new_temp, 'xb'):
                pass
        except FileExistsError:
            return False
        return True

    async def _adopt_filename(self, download: Download, new_filename: str):
        async with self._adopt_lock:
            old_dest = Path(download.destination_path)
            old_temp = Path(str(old_dest) + '.part')
            new_dest = old_dest.parent / new_filename
            new_temp = old_dest.parent / (new_filename + '.part')
            if new_dest != old_dest and not self._claim_temp_path(download, new_dest, old_temp, new_temp):
                logger.warning(f"Keeping filename {download.filename}: {new_filename} belongs to another download")
                resume_from = old_temp.stat().st_size if old_temp.exists() else 0
                download.downloaded_bytes = resume_from
                return old_dest, old_temp, resume_from
            await self._update_download_filename(download, new_filename)
            dest_path = Path(download.destination_path)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = Path(str(dest_path) + '.part')
            self._verify_write_targets(dest_path, temp_path)
            if old_temp != temp_path and old_temp.exists():
                old_temp.replace(temp_path)
            resume_from = temp_path.stat().st_size if temp_path.exists() else 0
            download.downloaded_bytes = resume_from
            return dest_path, temp_path, resume_from

    async def _update_download_filename(self, download: Download, new_filename: str) -> None:
        """Update a download's filename and destination path.

        Called when the real filename surfaces from a provider-resolved URL.
        The new name stays a single segment inside the directory the queue
        already resolved: a provider cannot move a download by renaming it.

        Args:
            download: The download to update
            new_filename: The new filename

        Raises:
            UnsafeFilenameException: If `new_filename` would leave the
                download's destination directory
        """
        old_filename = download.filename
        old_dest_path = download.destination_path

        dest_dir = os.path.dirname(old_dest_path) or "."
        safe_name = safe_download_name(new_filename)
        new_dest_path = os.path.join(dest_dir, safe_name)
        verify_file_target(Path(new_dest_path), Path(dest_dir))

        download.filename = safe_name
        download.destination_path = new_dest_path
        download.filename_supplied = True

        # Update in database
        self.repo.update_filename(download.id, safe_name, new_dest_path)

        logger.info(f"Updated download filename: {old_filename} -> {safe_name}")

    async def _resume_pending_downloads(self) -> None:
        """Resume downloads that were in progress when worker stopped."""
        # Mark any "downloading" status back to pending
        active_downloads = self.repo.get_active()
        for download in active_downloads:
            if download.type == DownloadType.HF_REPO:
                continue
            self.repo.update_status(download.id, DownloadStatus.PENDING)

        # Queue pending downloads (grouped parents carry no bytes of their own)
        pending_downloads = self.repo.get_pending()
        for download in pending_downloads:
            if download.type == DownloadType.HF_REPO:
                continue
            await self.queue.put(download.id)
