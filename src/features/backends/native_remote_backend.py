"""The `native.remote` driver: dispatches a generation's whole pipeline to a
headless Remote Native worker (`src/features/remote_execution/worker/`) over
HTTP/SSE instead of running it in this process.

Unlike `NativeBackend`/`ComfyUIBackend` (both `InProcessBackend`s that hand
pipes to a local `PipelineExecutor`), this backend never touches a
`PipelineExecutor` at all - the whole point is that pipe execution happens on
the worker's hardware, not this host's. It extends `BaseBackend` directly and
owns its own async dispatch loop.

Collaborators this needs beyond `backend_config` (a `PipeCatalog` and the
`PluginRegistry`, to compute the fingerprints the worker handshake is checked
against) are late-bound via `bind_remote_context` rather than constructor
injection, because `BackendRegistry._create_backend_instance` builds every
backend the same uniform way (`backend_class(backend_config=config)`) - see
that method for the duck-typed call.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Optional, Set

from src.features.backends.base_backend import BaseBackend, ExecutionDevice
from src.features.generation.error_classification import (
    ERROR_CATEGORIES,
    WORKER_GPU_RESTART_REQUIRED,
    worker_failure_category,
)
from src.features.generation.input_assets import collect_input_assets
from src.features.generation.package_assembly import (
    assemble_execution_package,
    build_processed_pipeline,
)
from src.features.generation.pipeline_builder import BuiltPipeline
from src.features.models.availability_repository import model_availability_repo
from src.features.remote_execution.model_bundle_builder import (
    ModelBundleResolutionError,
    build_model_bundle,
)
from src.features.remote_execution.model_bundle_staging import find_unstaged_entries
from src.features.remote_execution.model_stager import ModelWaitCancelled
from src.features.remote_execution.output_codec import decode_output, resolve_import_destination
from src.features.remote_execution.policy import RemoteExecutionPolicy
from src.features.remote_execution.records import (
    IllegalStateTransition,
    RemoteExecution,
    RemoteExecutionState,
)
from src.features.remote_execution.repository import RemoteExecutionRepository
from src.features.remote_execution.submit import SETTLED_OUTCOMES, SubmitAmbiguous, submit_checked
from src.features.remote_execution.transport import (
    WorkerProtocolError,
    WorkerTransport,
    WorkerTransportError,
    WorkerUnreachableError,
)
from src.pipelines.contracts import resolve_display_title
from src.pipelines.outputs import (
    ErrorGenerationOutput,
    GenerationOutput,
    ProgressGenerationOutput,
)
from src.pipelines.remote_fingerprint import (
    compute_build_fingerprint,
    compute_pipe_catalog_fingerprint,
    compute_remote_plugin_bundle_fingerprint,
)
from src.platform.observability.logger import logger
from src.platform.runtime.cuda_allocator import CudaAllocatorDamaged, pipe_config_runs_on_cuda
from src.platform.settings.runtime_flags import engine_flag_values
from src.platform.util.ids import generate_ulid
from src.platform.worker_protocol import (
    FingerprintMismatchV1,
    JobErrorV1,
    JobEventV1,
    WorkerInfoV1,
)
from src.platform.worker_protocol.worker_info import ALLOCATOR_DAMAGED_FEATURE

#: A closed SSE connection before a terminal event is a dropped connection,
#: not a finished execution (see `_consume_events`) - bounded so a worker
#: that genuinely never terminates an execution still fails the dispatch
#: rather than retrying forever.
_MAX_EVENT_STREAM_RECONNECTS = 3
_EVENT_STREAM_RECONNECT_DELAY_SECONDS = 0.05

_CUDA_UNAVAILABLE_MESSAGE = (
    "Worker reports CUDA unavailable — generation would run on CPU. The pod's "
    "driver is too old for the worker image's torch build."
)


class WorkerSilent(WorkerTransportError):
    error_code = "backend_unreachable"


class RemoteNativeBackend(BaseBackend):
    """A configured Remote Native worker."""

    execution_device: ClassVar[ExecutionDevice] = "remote"
    supports_prompt_batch: ClassVar[bool] = True

    def __init__(self, backend_config, *, transport_override=None):
        super().__init__(backend_config)
        self._active: Set[str] = set()
        self._repository = RemoteExecutionRepository()
        self._policy = RemoteExecutionPolicy()
        self._pipe_catalog = None
        self._plugin_registry = None
        self._model_locator = None
        self._model_digests = None
        self._model_stager = None
        self._model_waits: Dict[str, asyncio.Event] = {}
        self._fingerprints: Dict[str, str] = {}
        self._owner = f"native-remote-backend:{backend_config.id}:{os.getpid()}"
        # Test-only seam: an httpx.AsyncBaseTransport (e.g. httpx.ASGITransport
        # pointed at a real worker app) instead of a real socket. Never set in
        # production, where WorkerTransport's own default (a real connection)
        # is what's wanted.
        self._transport_override = transport_override

    # -- late-bound collaborators -----------------------------------------

    def bind_model_locator(self, *, locator) -> None:
        self._model_locator = locator

    def bind_model_digests(self, *, digests) -> None:
        self._model_digests = digests

    def bind_model_stager(self, *, stager) -> None:
        self._model_stager = stager

    def can_obtain_models(self, model_ids) -> bool:
        if self._model_stager is None:
            return False
        missing = [m for m in model_ids if model_availability_repo.get(m, self.backend_id) is None]
        return bool(missing) and self._model_stager.can_obtain(missing)

    def bind_remote_context(self, *, pipe_catalog, plugin_registry) -> None:
        """Give this backend the `PipeCatalog`/`PluginRegistry` it needs to
        compute its own compatibility fingerprints. Called once, right after
        construction, by `BackendRegistry._create_backend_instance`.

        Fingerprints are computed here and cached rather than per-dispatch:
        `compute_pipe_catalog_fingerprint` forces eager pipe discovery the
        first time it runs (see its docstring) - paying that cost once at
        bind time, not on every generation, is the whole reason the upstream
        function documents caching as the expected usage.
        """
        self._pipe_catalog = pipe_catalog
        self._plugin_registry = plugin_registry
        enabled_plugins = plugin_registry.get_enabled_plugins() if plugin_registry else ()
        self._fingerprints = {
            "pipe_catalog": compute_pipe_catalog_fingerprint(pipe_catalog),
            "plugin_bundle": compute_remote_plugin_bundle_fingerprint(pipe_catalog, enabled_plugins),
            "build": compute_build_fingerprint(os.getenv("POTIONUI_BUILD_ID") or None),
        }

    def supports_model_listing(self) -> bool:
        return True

    async def list_models(self):
        """The worker depot's own listing, not the host's - mirrors how
        ComfyUIBackend reports its own server's models."""
        from src.platform.filesystem.model_types import directory_to_type

        from .model_listing import BackendModel, deduplicate

        entries = await self._transport().list_models()
        models = [
            BackendModel(
                model_type=directory_to_type().get(
                    entry["relative_path"].split("/", 1)[0], entry["relative_path"].split("/", 1)[0],
                ),
                filename=entry["relative_path"].rsplit("/", 1)[-1],
                ref=entry["relative_path"],
                size=entry.get("size_bytes"),
                sha256=entry.get("digest"),
            )
            for entry in entries
        ]
        return deduplicate(models)

    def prepare_pipes(self, pipes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """No-op, deliberately. Unlike `NativeBackend.prepare_pipes`, this
        backend must NOT inject device/dtype/vram_limit_gb into pipe configs -
        that decision belongs to whichever worker actually executes the
        pipeline (`device_injection.py`, worker-side). Injecting it here would
        defeat the reason `native.remote` exists: a package that already
        pins a device could not run on a worker with different hardware.
        """
        return pipes

    def _transport(self) -> WorkerTransport:
        return WorkerTransport(
            self.config.base_url, self.config.worker_token,
            connect_timeout=self.config.connect_timeout_seconds,
            request_timeout=self.config.request_timeout_seconds,
            transport=self._transport_override,
            tls_certificate=self.config.tls_certificate,
        )

    # -- health / info ------------------------------------------------------

    async def health_check(self) -> Dict[str, Any]:
        try:
            info = await self._transport().handshake()
        except WorkerUnreachableError as exc:
            return {"status": "offline", "engine": "native", "error": str(exc), "detail": exc.reason}
        except WorkerProtocolError as exc:
            return {"status": "error", "engine": "native", "error": str(exc)}

        health: Dict[str, Any] = {
            "status": "healthy",
            "engine": "native",
            "worker_id": info.worker_id,
            "provider": info.provider,
            "active_generations": len(self._active),
        }
        mismatch = self._fingerprint_mismatch(info)
        if mismatch is not None:
            health["status"] = "degraded"
            health["reason"] = (
                f"Worker '{info.worker_id}' reports a different {mismatch.domain} than this "
                "installation. Every generation dispatched here will be rejected until both "
                "sides run the same build."
            )
        cuda_reason = self._cuda_unavailable_reason(info)
        if cuda_reason is not None:
            # Deliberately overwrites a fingerprint reason: a worker that
            # cannot reach its GPU still produces wrong output once both sides
            # run the same build, so it is the reason worth reading first.
            health["status"] = "degraded"
            health["reason"] = cuda_reason
        damage_reason = self._allocator_damage_reason(info)
        if damage_reason is not None:
            health["status"] = "degraded"
            health["reason"] = damage_reason
        catalog_note = self._catalog_mismatch_note(info)
        if catalog_note is not None:
            health["catalog_note"] = catalog_note
        return health

    async def get_system_info(self) -> Dict[str, Any]:
        try:
            info = await self._transport().handshake()
        except WorkerTransportError as exc:
            return {"engine": "native", "connected": False, "error": str(exc)}

        caps = info.capabilities
        return {
            "engine": "native",
            "connected": True,
            "worker_id": info.worker_id,
            "provider": info.provider,
            "gpus": [g.model_dump(mode="json") for g in caps.gpus],
            "cpu_count": caps.cpu_count,
            "total_memory_bytes": caps.total_memory_bytes,
            "torch_version": caps.torch_version,
            "free_disk_bytes": caps.free_disk_bytes,
            "cuda_version": caps.cuda_version,
        }

    def _fingerprint_mismatch(self, info: WorkerInfoV1) -> Optional[FingerprintMismatchV1]:
        """Pre-gate on ``build`` only - pipe_catalog/plugin_bundle are gated
        per-package by the worker now (WorkerCoordinator._fingerprint_mismatch)."""
        expected = self._fingerprints.get("build")
        actual = info.fingerprints.get("build")
        if expected is not None and expected != actual:
            return FingerprintMismatchV1(domain="build", expected=expected, actual=actual or "")
        return None

    def _cuda_unavailable_reason(self, info: WorkerInfoV1) -> Optional[str]:
        """None when the worker never reported the field: a handshake that
        predates it is silence, not a denial, and must not gate dispatch."""
        if info.cuda_available is not False:
            return None
        if not (info.device or "").startswith("cuda"):
            return None
        if info.cuda_error:
            return f"{_CUDA_UNAVAILABLE_MESSAGE} Worker reports: {info.cuda_error}"
        return _CUDA_UNAVAILABLE_MESSAGE

    def _allocator_damage_reason(self, info: WorkerInfoV1) -> Optional[str]:
        if ALLOCATOR_DAMAGED_FEATURE not in info.capabilities.features:
            return None
        if not (info.device or "").startswith("cuda"):
            return None
        return f"Worker '{info.worker_id}': {CudaAllocatorDamaged(None, worker=True)}"

    def _catalog_mismatch_note(self, info: WorkerInfoV1) -> Optional[str]:
        mismatched = [
            domain for domain in ("pipe_catalog", "plugin_bundle")
            if self._fingerprints.get(domain) not in (None, info.fingerprints.get(domain))
        ]
        if not mismatched:
            return None
        return (
            f"Worker '{info.worker_id}'s {'/'.join(mismatched)} differs from this "
            "installation - informational only, dispatch is gated per pipeline."
        )

    # -- cancel ---------------------------------------------------------

    def may_still_run(self, generation_id: str) -> bool:
        if generation_id in self._active:
            return True
        row = self._repository.get_by_id(generation_id)
        return row is not None and not row.is_terminal

    async def cancel_generation(self, generation_id: str) -> bool:
        if generation_id not in self._active:
            return False
        waiting = self._model_waits.get(generation_id)
        if waiting is not None:
            waiting.set()
            return True
        try:
            result = await self._transport().cancel(generation_id)
        except WorkerTransportError as exc:
            logger.error(f"[NATIVE_REMOTE_BACKEND] Failed to cancel {generation_id}: {exc}")
            return False

        if result == "accepted":
            # The state machine only allows a worker's eventual `cancelled`
            # event to land the row from CANCELLING, never straight from
            # RUNNING/STAGING/DISPATCHING (see LEGAL_TRANSITIONS) - without
            # this, apply_job_event would raise IllegalStateTransition the
            # moment that event arrives and the row would be stuck FAILED
            # with a state-machine error instead of CANCELLED.
            row = self._repository.get_by_id(generation_id)
            if row is not None and not row.is_terminal and row.state != RemoteExecutionState.CANCELLING:
                try:
                    self._repository.apply_state(generation_id, RemoteExecutionState.CANCELLING)
                except IllegalStateTransition:
                    # Raced ahead of _dispatch's own claim (e.g. still
                    # PENDING) - the worker's own cancel outcome still
                    # answers the caller; the row catches up via the normal
                    # event stream once dispatch actually claims it.
                    logger.warning(
                        f"[NATIVE_REMOTE_BACKEND] Could not move {generation_id} to CANCELLING "
                        f"from {row.state.value} - cancel requested before dispatch claimed the row"
                    )

        return result in ("accepted", "already_terminal")

    # -- dispatch ---------------------------------------------------------

    async def start_generation(
        self, pipeline_data: Dict[str, Any], emit: Callable[[Optional[GenerationOutput]], None],
    ) -> str:
        if not self.config.is_configured():
            # Belt and braces: disabled/unconfigured backends shouldn't be
            # selectable for dispatch in the first place (see the enable
            # guard in BackendController), but a generation must never be
            # silently swallowed if one is somehow reached anyway.
            raise RuntimeError(
                f"Backend '{self.config.id}' has no worker URL/token configured - "
                "connect or provision it before dispatching generations to it."
            )

        generation_id = pipeline_data.get('generation_id') or generate_ulid()
        pipes = pipeline_data.get('pipes')
        if not pipes:
            raise ValueError("No pipeline configuration provided")
        if self._pipe_catalog is None:
            raise RuntimeError(
                "RemoteNativeBackend has no pipe catalog bound - bind_remote_context "
                "was never called on this instance"
            )

        self._active.add(generation_id)
        self._model_waits[generation_id] = asyncio.Event()
        asyncio.create_task(
            self._run(generation_id, pipeline_data.get('preset_id'), pipes, emit)
        )
        logger.info(f"[NATIVE_REMOTE_BACKEND] Dispatching generation {generation_id} to {self.config.base_url}")
        return generation_id

    async def _run(
        self, generation_id: str, preset_id: Optional[str], pipes: List[Dict[str, Any]],
        emit: Callable[[Optional[GenerationOutput]], None],
    ) -> None:
        def emit_from_worker(output: GenerationOutput) -> None:
            if isinstance(output, ErrorGenerationOutput):
                output.error_code = worker_failure_category(output.error_code, output.error)
            emit(output)

        try:
            await self._dispatch(generation_id, preset_id, pipes, emit_from_worker)
        except Exception as exc:
            logger.error(f"[NATIVE_REMOTE_BACKEND] Generation {generation_id} failed: {exc}")
            emit_from_worker(ErrorGenerationOutput(error=str(exc), error_code=getattr(exc, "error_code", None)))
        finally:
            self._active.discard(generation_id)
            self._model_waits.pop(generation_id, None)
            emit(None)

    async def _dispatch(
        self, generation_id: str, preset_id: Optional[str], pipes: List[Dict[str, Any]],
        emit: Callable[[Optional[GenerationOutput]], None],
    ) -> None:
        from src.platform.settings.settings import Settings
        from src.platform.settings.repository import SettingRepository

        storage_dir = Path(Settings(SettingRepository()).get_file_storage_directory())

        processed = build_processed_pipeline(pipes, self._pipe_catalog)
        _rewritten, _manifest, sources = collect_input_assets(processed.pipes, storage_dir)
        try:
            model_bundle = await asyncio.to_thread(
                build_model_bundle, processed.pipes, model_locator=self._model_locator,
                digests=self._model_digests,
            )
        except ModelBundleResolutionError as exc:
            # Fails before any row is created or the worker is ever
            # contacted - same as every other resolution error this raises,
            # just with the preset named so the operator knows which preset
            # to fix rather than only which file.
            preset_label = f"preset {preset_id!r}" if preset_id else "this pipeline"
            emit(ErrorGenerationOutput(
                error=f"Cannot dispatch {preset_label} to a remote worker: {exc}",
            ))
            return

        built = BuiltPipeline(
            generation_id=generation_id, preset_id=preset_id, preset_template=None, pipes=pipes,
        )
        package = assemble_execution_package(
            built,
            pipe_catalog=self._pipe_catalog,
            model_bundle=model_bundle,
            engine=self.engine,
            execution_id=generation_id,
            required_fingerprints=self._fingerprints,
            policy=self._policy,
            storage_dir=storage_dir,
            engine_flags=engine_flag_values(getattr(self.config, "engine_flags", {})),
        )

        row = self._repository.create(RemoteExecution(
            id=generation_id,
            provider=self.config.driver,
            state=RemoteExecutionState.PENDING,
            idempotency_key=generation_id,
            request_digest=str(package.request_digest),
            generation_id=generation_id,
            backend_id=self.backend_id,
            expires_at_ms=int(package.expires_at.timestamp() * 1000) if package.expires_at else None,
            metadata={'preset_id': preset_id} if preset_id else {},
        ))
        if row.is_terminal:
            # A resubmission of an already-finished execution (idempotency
            # key collision) - nothing left to dispatch.
            return

        transport = self._transport()

        try:
            info = await transport.handshake()
        except WorkerTransportError as exc:
            self._repository.apply_state(
                row.id, RemoteExecutionState.FAILED,
                error_code="worker_unreachable", error_message=str(exc),
            )
            emit(ErrorGenerationOutput(error=f"Remote worker unreachable: {exc}"))
            return

        cuda_reason = self._cuda_unavailable_reason(info)
        if cuda_reason is not None:
            self._repository.apply_state(
                row.id, RemoteExecutionState.FAILED,
                error_code="cuda_unavailable", error_message=cuda_reason,
            )
            emit(ErrorGenerationOutput(error=cuda_reason))
            return

        damage_reason = self._allocator_damage_reason(info)
        if damage_reason is not None and any(
            pipe.enabled and pipe_config_runs_on_cuda(pipe.config) for pipe in processed.pipes
        ):
            self._repository.apply_state(
                row.id, RemoteExecutionState.FAILED,
                error_code=WORKER_GPU_RESTART_REQUIRED, error_message=damage_reason,
            )
            emit(ErrorGenerationOutput(error=damage_reason, error_code=WORKER_GPU_RESTART_REQUIRED))
            return

        mismatch = self._fingerprint_mismatch(info)
        if mismatch is not None:
            self._repository.apply_state(
                row.id, RemoteExecutionState.FAILED,
                error_code="fingerprint_mismatch",
                error_message=(
                    f"{mismatch.domain} fingerprint mismatch with worker {info.worker_id} "
                    f"(expected {mismatch.expected}, worker reports {mismatch.actual})"
                ),
            )
            emit(ErrorGenerationOutput(
                error=(
                    f"Remote worker's {mismatch.domain} does not match this installation "
                    "- refusing to dispatch."
                ),
            ))
            return

        missing = await find_unstaged_entries(model_bundle, transport)
        failures: List[str] = []
        waiting = self._model_waits.get(generation_id)
        if missing and waiting is not None and self._model_stager is not None and self._model_stager.enabled():
            try:
                failures = await self._model_stager.ensure(self.backend_id, missing, transport, emit, waiting)
            except ModelWaitCancelled:
                self._repository.apply_state(row.id, RemoteExecutionState.CANCELLED)
                return
            missing = await find_unstaged_entries(model_bundle, transport)
        if missing:
            backend_name = self.config.name or self.config.id
            filenames = ", ".join(Path(entry.relative_path).name for entry in missing)
            reason = f" {'; '.join(failures)}." if failures else ""
            error_message = (
                f"Models not present on worker '{backend_name}': {filenames}.{reason} "
                f"Sync them in Admin → Backends → {backend_name} → Models."
            )
            self._repository.apply_state(
                row.id, RemoteExecutionState.FAILED,
                error_code="models_not_staged", error_message=error_message,
            )
            emit(ErrorGenerationOutput(error=error_message))
            return

        if waiting is not None and waiting.is_set():
            self._repository.apply_state(row.id, RemoteExecutionState.CANCELLED)
            return
        self._model_waits.pop(generation_id, None)

        claimed = self._repository.claim_specific(row.id, self._owner, self._policy.lease_seconds)
        if claimed is None:
            # Already claimed by a concurrent call (duplicate submit racing
            # in) - nothing left for this call to do.
            return

        renew_task = asyncio.create_task(self._renew_lease_loop(row.id, claimed.lease_epoch))
        try:
            try:
                answer = await submit_checked(
                    transport, package,
                    attempts=self._policy.submit_attempts,
                    retry_delay=self._policy.submit_retry_delay_seconds,
                    busy_wait_seconds=self._policy.busy_wait_seconds,
                    on_busy=lambda delay: self._announce_busy(emit, delay),
                )

                if package.input_assets is not None and answer.outcome not in SETTLED_OUTCOMES:
                    for asset in package.input_assets.assets:
                        source_path = sources.get(asset.logical_id)
                        if source_path is None:
                            raise RuntimeError(
                                f"no local source path recorded for input asset {asset.logical_id!r}"
                            )
                        await transport.upload_asset(row.id, asset.logical_id, source_path)

                await self._consume_events(row.id, package, transport, storage_dir, emit)
            except Exception as exc:
                await self._fail_dispatch(row.id, exc, transport)
                raise
        finally:
            renew_task.cancel()
            try:
                await renew_task
            except asyncio.CancelledError:
                pass

    async def _announce_busy(self, emit, delay: float) -> None:
        emit(ProgressGenerationOutput(state=f"The worker is busy with another job, retrying in {int(delay)}s"))

    async def _fail_dispatch(self, row_id: str, exc: Exception, transport: WorkerTransport) -> None:
        current = self._repository.get_by_id(row_id)
        if current is not None and not current.is_terminal:
            self._repository.apply_state(
                row_id, RemoteExecutionState.FAILED,
                error_code="dispatch_error", error_message=str(exc),
            )
        if isinstance(exc, (WorkerSilent, SubmitAmbiguous)):
            try:
                await transport.cancel(row_id)
            except WorkerTransportError:
                pass

    async def _renew_lease_loop(self, execution_id: str, epoch: int) -> None:
        interval = max(1.0, self._policy.lease_seconds / 2)
        while True:
            await asyncio.sleep(interval)
            renewed = self._repository.renew_lease(
                execution_id, self._owner, epoch, self._policy.lease_seconds,
            )
            if not renewed:
                logger.warning(
                    f"[NATIVE_REMOTE_BACKEND] Lost the lease on {execution_id} - "
                    "another owner must have reclaimed it"
                )
                return

    async def _consume_events(
        self, execution_id: str, package, transport: WorkerTransport, storage_dir: Path,
        emit: Callable[[Optional[GenerationOutput]], None],
    ) -> None:
        pipe_type_by_id = {p.pipe_id: p.pipe_type for p in package.processed_pipes.pipes}
        pipe_index_by_id = {p.pipe_id: idx for idx, p in enumerate(package.processed_pipes.pipes)}
        imports_dir = storage_dir / "remote_imports" / execution_id

        cursor = 0
        heard_from_worker = False
        for attempt in range(_MAX_EVENT_STREAM_RECONNECTS):
            deadline = {"cm": None}

            def alive() -> None:
                cm = deadline["cm"]
                if cm is not None and cm.when() is not None:
                    cm.reschedule(asyncio.get_running_loop().time() + self._policy.event_idle_timeout_seconds)

            events = transport.stream_events(execution_id, after=cursor, on_alive=alive).__aiter__()
            while True:
                limit = self._policy.event_idle_timeout_seconds if heard_from_worker else self._policy.first_event_timeout_seconds
                try:
                    async with asyncio.timeout(limit) as cm:
                        deadline["cm"] = cm if heard_from_worker else None
                        event = await anext(events)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    raise WorkerSilent(
                        f"The worker took the job but sent nothing for {int(limit)} seconds, so it was stopped."
                    ) from None
                heard_from_worker = True
                cursor = event.cursor
                self._repository.apply_job_event(execution_id, event)
                await self._handle_event(
                    event, transport, imports_dir, pipe_type_by_id, pipe_index_by_id, emit,
                )
                if event.is_terminal:
                    return
            # The stream closed (the worker's response ended) without ever
            # delivering a terminal event - a dropped connection, not
            # necessarily a finished execution. Reconnect from the last
            # cursor we actually saw rather than treating a closed stream as
            # a completed one; the worker still has the full history in its
            # journal regardless of why this particular connection ended.
            if attempt < _MAX_EVENT_STREAM_RECONNECTS - 1:
                await asyncio.sleep(_EVENT_STREAM_RECONNECT_DELAY_SECONDS)

        raise WorkerProtocolError(
            f"event stream for {execution_id!r} closed without a terminal event after "
            f"{_MAX_EVENT_STREAM_RECONNECTS} attempts"
        )

    async def _handle_event(
        self, event: JobEventV1, transport: WorkerTransport, imports_dir: Path,
        pipe_type_by_id: Dict[str, str], pipe_index_by_id: Dict[str, int],
        emit: Callable[[Optional[GenerationOutput]], None],
    ) -> None:
        pipe_type = pipe_type_by_id.get(event.pipe_id) if event.pipe_id else None
        pipe_index = pipe_index_by_id.get(event.pipe_id) if event.pipe_id else None

        if isinstance(event.payload, dict) and "output" in event.payload:
            # Every media artifact this output references must download and
            # verify cleanly before it is decoded - a corrupted or missing
            # one must fail the generation, not be silently dropped. Left to
            # propagate out of _consume_events, where _dispatch's catch-all
            # marks the row FAILED.
            artifact_paths: Dict[str, Path] = {}
            for artifact in event.artifacts:
                dest = resolve_import_destination(imports_dir, artifact)
                await transport.download_artifact(artifact, dest)
                artifact_paths[artifact.artifact_id] = dest

            output = decode_output(
                event.payload["output"], artifact_paths, pipe_index=pipe_index, pipe_name=pipe_type,
            )
            emit(output)
            return

        # Worker lifecycle, not a pipe output: no GenerationOutput was
        # emitted worker-side for these, so core synthesizes the same
        # ProgressGenerationOutput it always has. A genuine pipe's own
        # ProgressGenerationOutput (kind == "pipe_progress") always carries a
        # payload and returns above instead, so it never reaches here.
        if event.kind in ("staging", "running", "pipe_started"):
            emit(ProgressGenerationOutput(
                state=event.kind,
                title=f"<<PIPE:{resolve_display_title(pipe_type)}>>" if pipe_type else None,
                pipe_name=pipe_type,
            ))
            return

        if event.kind in ("failed", "rejected") and event.error is not None:
            emit(worker_failure_output(event.error))


def worker_failure_output(error: JobErrorV1) -> ErrorGenerationOutput:
    if error.code in ERROR_CATEGORIES:
        return ErrorGenerationOutput(error=error.message, detail=error.detail, error_code=error.code)
    code_line = f"Worker error code: {error.code}"
    detail = code_line if not error.detail else f"{code_line}\n\n{error.detail}"
    return ErrorGenerationOutput(error=error.message, detail=detail)
