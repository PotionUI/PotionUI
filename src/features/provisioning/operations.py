"""Mutations for provisioned compute: provision/refresh/stop/start/terminate.

Plain functions over a `ComputeProvisionerRegistry` + `ProvisionedComputeRepository`
+ `BackendRegistry` - no manager/service class. `provision_compute` fills in
an EXISTING `native.remote` backend row (created ahead of time, unconfigured)
rather than minting a new one - the backend is the durable, user-facing
object; provisioning just connects it.

The bring-up itself runs in the background: `provision_compute` returns a
`provisioning` row at once and `ComputeProvisioningJobs` drives the
provisioner's `provision()` in an asyncio task, streaming every reported
step onto the row and out over the admin WebSocket as `compute_status`.
`start_compute` does the same for a stopped resource through the
provisioner's `start()`, with the row in `starting`.
"""

import asyncio
import dataclasses
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from src.features.backends import backend_lifecycle
from src.features.backends.backend_config import NATIVE_ENGINE, NATIVE_REMOTE_DRIVER
from src.features.backends.backend_registry import BackendRegistry
from src.features.provisioning.contracts import (
    STATE_FAILED,
    STATE_MISSING,
    STATE_PAUSED,
    STATE_PROVISIONING,
    STATE_RUNNING,
    STATE_STARTING,
    STATE_STOPPED,
    STATE_UNKNOWN,
    STATE_UNREACHABLE,
    STAGE_MODEL_PACKAGES,
    STAGE_PREPARING,
    ComputeCapacityError,
    ComputeFieldDescriptorV1,
    ComputeFieldOptionV1,
    ComputeProvisioner,
    ComputeProvisionerError,
    ConnectionTestResult,
    ProgressReporter,
    ProvisionProgress,
    ProvisionRequest,
    ProvisionResult,
)
from src.features.provisioning.records import ProvisionedCompute
from src.features.provisioning.retry import RetryPolicy, parse_retry_policy, split_retry_values, with_retry_fields
from src.features.provisioning.registry import ComputeProvisionerRegistry
from src.features.provisioning.repository import ProvisionedComputeRepository

logger = logging.getLogger(__name__)

#: The one admin WebSocket message this feature emits. `row` is the whole
#: `ProvisionedCompute.to_dict()` every time - the client replaces, never merges.
COMPUTE_STATUS_MESSAGE_TYPE = "compute_status"

#: Sent once when a row is deleted by terminate: `{row_id, backend_id}`. A row
#: that no longer exists can never be pushed as a `compute_status`, so this is
#: how every open admin page learns the compute is gone.
COMPUTE_REMOVED_MESSAGE_TYPE = "compute_removed"

#: States `start_compute` accepts: the resource exists on the provider and
#: is not (as far as core knows) already up. `starting`/`provisioning` have a
#: job running; `running` needs nothing; `missing` has nothing to start;
#: `failed` never got a handle (or the monitor will move it to `stopped` /
#: `unreachable` on its next tick, at which point it becomes startable).
STARTABLE_STATES = frozenset({STATE_STOPPED, STATE_UNREACHABLE, STATE_UNKNOWN})

#: States with a background job driving the row - the monitor and on-demand
#: refresh leave these alone while the job runs.
BRING_UP_STATES = frozenset({STATE_PROVISIONING, STATE_STARTING})


class UnknownProviderError(ValueError):
    """Raised when `provider_id` names no registered `ComputeProvisioner`."""


class ProvisionedComputeNotFoundError(ValueError):
    """Raised when a `ProvisionedCompute` row id does not exist."""


class InvalidProvisionValuesError(ValueError):
    """Raised when a provision request's `values` fail validation against the
    provider's own `describe_fields()` descriptors - a missing required
    field, a non-numeric number, or a select value outside its options."""


class BackendNotFoundError(ValueError):
    """Raised when `provision_compute`'s target `backend_id` names no backend."""


class NotARemoteBackendError(ValueError):
    """Raised when `provision_compute`'s target backend is not a `native.remote`
    backend - provisioning only ever fills an existing remote-worker row."""


class BackendAlreadyProvisionedError(ValueError):
    """Raised when `provision_compute`'s target backend is already linked to a
    live `ProvisionedCompute` row (anything but `failed`) - re-provisioning
    must go through that row (stop/terminate it first), not create a second
    link onto the same backend."""


class ComputeNameInUseError(ValueError):
    pass


class ComputeNotCloneableError(ValueError):
    pass


class ComputeBidNotSupportedError(ValueError):
    pass


class ConnectionTestNotSupportedError(ValueError):
    pass


class ComputeNotStartableError(ValueError):
    """Raised when `start_compute` is asked to start a row that is not in one
    of `STARTABLE_STATES` (already running, still being brought up, gone on
    the provider, or never provisioned)."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _get_provisioner(registry: ComputeProvisionerRegistry, provider_id: str) -> ComputeProvisioner:
    provisioner = registry.get(provider_id)
    if provisioner is None:
        raise UnknownProviderError(f"Unknown compute provider '{provider_id}'")
    return provisioner


def _get_row(repository: ProvisionedComputeRepository, row_id: str) -> ProvisionedCompute:
    row = repository.get_by_id(row_id)
    if row is None:
        raise ProvisionedComputeNotFoundError(f"No provisioned compute with id '{row_id}'")
    return row


def _get_target_backend(backend_registry: BackendRegistry, backend_id: str):
    backend = backend_registry.backend_config_store.get_backend(backend_id)
    if backend is None:
        raise BackendNotFoundError(f"No backend with id '{backend_id}'")
    if backend.driver != NATIVE_REMOTE_DRIVER:
        raise NotARemoteBackendError(
            f"Backend '{backend_id}' is a '{backend.driver}' backend, not a "
            "native.remote backend - provisioning only fills an existing "
            "native.remote backend"
        )
    return backend


def _validate_values(descriptors: List[ComputeFieldDescriptorV1], values: Dict[str, Any]) -> None:
    for descriptor in descriptors:
        value = values.get(descriptor.key)
        # "" counts as absent: an empty form input arrives as an empty string,
        # not None, and a required field must reject both.
        if value is None or value == "":
            if descriptor.required:
                raise InvalidProvisionValuesError(f"'{descriptor.key}' is required")
            continue

        if descriptor.type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidProvisionValuesError(f"'{descriptor.key}' must be a number")
        elif descriptor.type == "select":
            legal = {option.value for option in (descriptor.options or [])}
            if value not in legal:
                raise InvalidProvisionValuesError(
                    f"'{descriptor.key}' must be one of {sorted(legal)}"
                )


async def broadcast_compute_status(hub, row: ProvisionedCompute) -> None:
    """Push the whole row to every admin socket. Never raises: a dead socket
    must not turn a finished bring-up or a status tick into a failure."""
    try:
        await hub.broadcast({"type": COMPUTE_STATUS_MESSAGE_TYPE, "row": row.to_dict()})
    except Exception as exc:
        logger.warning("Failed to broadcast %s for row %s: %s", COMPUTE_STATUS_MESSAGE_TYPE, row.id, exc)


def record_reported_billing(repository: ProvisionedComputeRepository, row_id: str, status) -> None:
    repository.update_billing(
        row_id,
        price_per_hour=status.price_per_hour,
        stopped_price_per_hour=status.stopped_price_per_hour,
        started_at=status.started_at,
    )


async def set_idle_stop(
    repository: ProvisionedComputeRepository, hub, row_id: str, minutes: Optional[int]
) -> ProvisionedCompute:
    _get_row(repository, row_id)
    repository.set_idle_stop_minutes(row_id, minutes)
    row = _get_row(repository, row_id)
    await broadcast_compute_status(hub, row)
    return row


async def broadcast_compute_removed(hub, row: ProvisionedCompute) -> None:
    try:
        await hub.broadcast(
            {"type": COMPUTE_REMOVED_MESSAGE_TYPE, "row_id": row.id, "backend_id": row.backend_id}
        )
    except Exception as exc:
        logger.warning("Failed to broadcast %s for row %s: %s", COMPUTE_REMOVED_MESSAGE_TYPE, row.id, exc)


async def disable_backend(backend_registry: BackendRegistry, backend_id: Optional[str]) -> bool:
    """Disable (never remove) a linked backend so it stops being selected for
    new generations - the rule a stopped/paused/vanished pod triggers, whether
    the operator stopped it here or in the provider's own console."""
    if not backend_id:
        return False
    backend = backend_registry.backend_config_store.get_backend(backend_id)
    if backend is None or not backend.enabled:
        return False
    backend.enabled = False
    await backend_registry.update_backend(backend_id, backend)
    return True


async def enable_backend(backend_registry: BackendRegistry, backend_id: Optional[str]) -> bool:
    if not backend_id:
        return False
    backend = backend_registry.backend_config_store.get_backend(backend_id)
    if backend is None or backend.enabled or not backend.is_configured():
        return False
    backend.enabled = True
    await backend_registry.update_backend(backend_id, backend)
    return True


async def follow_backend_to_state(
    backend_registry: BackendRegistry, backend_id: Optional[str], previous_state: str, state: str
) -> None:
    if state == STATE_PAUSED:
        await disable_backend(backend_registry, backend_id)
    elif state == STATE_RUNNING and previous_state == STATE_PAUSED:
        await enable_backend(backend_registry, backend_id)


class ComputeProvisioningJobs:
    """Owns the background bring-up task per `ProvisionedCompute` row.

    One process singleton (built in the container). `start()` schedules the
    provisioner's `provision()`, `resume()` its `start()`; either task writes
    progress and the outcome onto the row and broadcasts each change.
    `cancel()` is what terminating a `provisioning`/`starting` row does - the
    provisioner sees `CancelledError` and cleans up its own half-built
    resource.
    """

    def __init__(
        self,
        registry: ComputeProvisionerRegistry,
        repository: ProvisionedComputeRepository,
        backend_registry: BackendRegistry,
        hub,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._registry = registry
        self._repository = repository
        self._backend_registry = backend_registry
        self._hub = hub
        self._sleep = sleep
        self._clock = clock
        self._tasks: Dict[str, asyncio.Task] = {}
        self._package_tasks: Dict[str, asyncio.Task] = {}
        self._package_fetcher = None

    def bind_package_fetcher(self, fetcher) -> None:
        self._package_fetcher = fetcher

    def is_running(self, row_id: str) -> bool:
        task = self._tasks.get(row_id)
        return task is not None and not task.done()

    def start(self, row_id: str, provisioner: ComputeProvisioner, request: ProvisionRequest) -> asyncio.Task:
        provider_values, retry_values = split_retry_values(request.values)
        provider_request = dataclasses.replace(request, values=provider_values)
        policy = parse_retry_policy(retry_values)
        return self._launch(
            row_id, lambda report: self._provision_with_retry(provisioner, provider_request, policy, report), "Provisioning"
        )

    async def _provision_with_retry(
        self,
        provisioner: ComputeProvisioner,
        request: ProvisionRequest,
        policy: RetryPolicy,
        report: ProgressReporter,
    ) -> ProvisionResult:
        started = self._clock()
        attempt = 1
        while True:
            try:
                return await provisioner.provision(request, report)
            except ComputeCapacityError as exc:
                if not policy.enabled:
                    raise
                elapsed = self._clock() - started
                limit = policy.stop_after_minutes * 60
                if limit and elapsed + policy.every_seconds > limit:
                    raise ComputeCapacityError(
                        f"{exc} - gave up after {attempt} attempt{'s' if attempt != 1 else ''} "
                        f"over {int(elapsed // 60)} min"
                    ) from exc
                await report(ProvisionProgress(
                    STAGE_PREPARING,
                    f"No GPU free yet - trying again in {int(policy.every_seconds)} s (attempt {attempt})",
                ))
                await self._sleep(policy.every_seconds)
                attempt += 1

    def resume(self, row_id: str, provisioner: ComputeProvisioner, handle: str) -> asyncio.Task:
        return self._launch(row_id, lambda report: provisioner.start(handle, report), "Starting")

    def _launch(
        self,
        row_id: str,
        run: Callable[[ProgressReporter], Awaitable[ProvisionResult]],
        verb: str,
    ) -> asyncio.Task:
        task = asyncio.create_task(self._run(row_id, run, verb))
        self._tasks[row_id] = task
        task.add_done_callback(lambda done: self._forget(row_id, done))
        return task

    def _forget(self, row_id: str, task: asyncio.Task) -> None:
        if self._tasks.get(row_id) is task:
            del self._tasks[row_id]

    async def cancel(self, row_id: str) -> bool:
        cancelled = await self._cancel_task(self._package_tasks.get(row_id), row_id)
        return await self._cancel_task(self._tasks.get(row_id), row_id) or cancelled

    @staticmethod
    async def _cancel_task(task: Optional[asyncio.Task], row_id: str) -> bool:
        if task is None or task.done():
            return False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Provisioning job for row %s raised while being cancelled: %s", row_id, exc)
        return True

    async def wait(self, row_id: str) -> None:
        """Block until the row's job has finished - for tests and shutdown."""
        for tasks in (self._tasks, self._package_tasks):
            task = tasks.get(row_id)
            if task is None:
                continue
            try:
                await task
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise

    async def _report(self, row_id: str, progress: ProvisionProgress) -> None:
        entry = {
            "stage": progress.stage,
            "message": progress.message,
            "percent": progress.percent,
            "at": _now().isoformat(),
        }
        try:
            self._repository.append_progress(row_id, entry)
        except Exception as exc:
            logger.warning("Failed to record provisioning progress for row %s: %s", row_id, exc)
            return
        row = self._repository.get_by_id(row_id)
        if row is not None:
            await broadcast_compute_status(self._hub, row)

    async def _run(
        self,
        row_id: str,
        run: Callable[[ProgressReporter], Awaitable[ProvisionResult]],
        verb: str,
    ) -> None:
        async def report(progress: ProvisionProgress) -> None:
            await self._report(row_id, progress)

        try:
            result = await run(report)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("%s row %s failed: %s", verb, row_id, exc, exc_info=True)
            await self._finish(row_id, STATE_FAILED, str(exc) or type(exc).__name__)
            return

        await self._connect(row_id, result)

    async def _connect(self, row_id: str, result: ProvisionResult) -> None:
        """The shared tail of a bring-up: record the handle, write the
        connection details onto the linked backend and enable it, then land
        the row on `running`/`unreachable` by `result.ready`."""
        row = self._repository.get_by_id(row_id)
        if row is None:
            return
        self._repository.update_handle(row_id, result.handle, result.resource_ref)
        self._repository.merge_submitted_values(row_id, result.values)
        self._repository.update_billing(
            row_id,
            price_per_hour=result.price_per_hour,
            stopped_price_per_hour=result.stopped_price_per_hour,
            started_at=result.started_at,
        )

        backend = self._backend_registry.backend_config_store.get_backend(row.backend_id) if row.backend_id else None
        if backend is None:
            await self._finish(
                row_id, STATE_FAILED,
                "The target backend was deleted while its compute was being brought up",
            )
            return

        backend.base_url = result.base_url
        backend.worker_token = result.worker_token
        backend.tls_certificate = result.tls_certificate
        backend.enabled = True
        await self._backend_registry.update_backend(row.backend_id, backend)

        if result.ready:
            await self._finish(row_id, STATE_RUNNING, "Worker is up", checked=True)
            self._launch_package_fetch(row_id, row.backend_id, list(row.package_ids))
        else:
            await self._finish(
                row_id, STATE_UNREACHABLE,
                "Compute is up but the worker did not answer the handshake yet",
                checked=True,
            )

    def _launch_package_fetch(self, row_id: str, backend_id: str, package_ids: List[str]) -> None:
        if self._package_fetcher is None or not package_ids:
            return
        task = asyncio.create_task(self._fetch_packages(row_id, backend_id, package_ids))
        self._package_tasks[row_id] = task
        task.add_done_callback(lambda done: self._forget_package_task(row_id, done))

    def _forget_package_task(self, row_id: str, task: asyncio.Task) -> None:
        if self._package_tasks.get(row_id) is task:
            del self._package_tasks[row_id]

    async def _fetch_packages(self, row_id: str, backend_id: str, package_ids: List[str]) -> None:
        async def report(message: str) -> None:
            await self._report(row_id, ProvisionProgress(STAGE_MODEL_PACKAGES, message))

        async def progress(snapshot: Dict[str, Any]) -> None:
            try:
                self._repository.set_package_progress(row_id, snapshot)
            except Exception as exc:
                logger.warning("Failed to record package progress for row %s: %s", row_id, exc)
                return
            row = self._repository.get_by_id(row_id)
            if row is not None:
                await broadcast_compute_status(self._hub, row)

        try:
            await self._package_fetcher.apply(backend_id, package_ids, report, progress=progress)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Fetching model packages for row %s failed: %s", row_id, exc, exc_info=True)
            await report(f"Model packages could not be fetched: {str(exc) or type(exc).__name__}")

    async def _finish(self, row_id: str, status: str, detail: str, *, checked: bool = False) -> None:
        self._repository.update_status(row_id, status, detail=detail, checked_at=_now() if checked else None)
        row = self._repository.get_by_id(row_id)
        if row is not None:
            await broadcast_compute_status(self._hub, row)


async def check_connection(registry: ComputeProvisionerRegistry, provider_id: str) -> ConnectionTestResult:
    provisioner = _get_provisioner(registry, provider_id)
    if not provisioner.supports_connection_test:
        raise ConnectionTestNotSupportedError(
            f"Provider '{provider_id}' does not support testing the connection"
        )
    try:
        return await provisioner.test_connection()
    except ComputeProvisionerError as e:
        return ConnectionTestResult(ok=False, summary=str(e))


async def setting_options(
    registry: ComputeProvisionerRegistry, provider_id: str, name: str
) -> List[ComputeFieldOptionV1]:
    return await _get_provisioner(registry, provider_id).setting_options(name)


def list_providers(registry: ComputeProvisionerRegistry) -> List[ComputeProvisioner]:
    return registry.list_provisioners()


async def describe_fields(
    registry: ComputeProvisionerRegistry, provider_id: str, values: Optional[Dict[str, Any]] = None
) -> List[ComputeFieldDescriptorV1]:
    provisioner = _get_provisioner(registry, provider_id)
    provider_values, _ = split_retry_values(values or {})
    return with_retry_fields(await provisioner.describe_fields(provider_values))


async def provision_compute(
    registry: ComputeProvisionerRegistry,
    repository: ProvisionedComputeRepository,
    backend_registry: BackendRegistry,
    jobs: ComputeProvisioningJobs,
    *,
    provider_id: str,
    backend_id: str,
    values: Dict[str, Any],
    profile_name: Optional[str] = None,
    created_by: Optional[str] = None,
    package_ids: Optional[List[str]] = None,
    idle_stop_minutes: Optional[int] = None,
) -> ProvisionedCompute:
    """Start filling an existing `native.remote` backend (`backend_id`)
    through `provider_id`: validate `values` against the provider's own field
    descriptors - resolved WITH those same `values`, so a dependent field's
    options are checked against the right set - create the row as
    `provisioning`, link it to the backend, and hand the bring-up to `jobs`.
    Returns at once; the job writes the connection details onto the backend
    (enabling it) when the provisioner is done. `profile_name` defaults to
    the target backend's name.

    A backend whose row is `failed` may be provisioned again: the failed row
    is replaced (deleted, then recreated) so the timeline starts clean. Any
    other linked row - `provisioning` included - refuses.
    """
    provisioner = _get_provisioner(registry, provider_id)
    backend = _get_target_backend(backend_registry, backend_id)
    existing = repository.get_by_backend_id(backend_id)
    if existing is not None:
        if existing.status in BRING_UP_STATES:
            raise BackendAlreadyProvisionedError(
                f"Backend '{backend_id}' is already being brought up - wait for it to finish or terminate it"
            )
        if existing.status != STATE_FAILED:
            raise BackendAlreadyProvisionedError(
                f"Backend '{backend_id}' is already linked to provisioned compute - "
                "stop or terminate it before provisioning again"
            )

    resolved_profile_name = profile_name or backend.name
    for other in repository.list_all():
        if other.backend_id == backend_id or other.profile_name != resolved_profile_name:
            continue
        if other.status == STATE_MISSING or (other.status == STATE_FAILED and not other.handle):
            continue
        raise ComputeNameInUseError(
            f"Another backend already uses the name '{resolved_profile_name}' for its rented compute - "
            "pick a different name"
        )

    provider_values, _ = split_retry_values(values)
    descriptors = await provisioner.describe_fields(provider_values)
    _validate_values(descriptors, provider_values)

    if existing is not None:
        repository.delete(existing.id)

    row = repository.create(
        provider_id=provider_id,
        handle="",
        profile_name=resolved_profile_name,
        status=STATE_PROVISIONING,
        status_detail="Starting",
        backend_id=backend_id,
        gpu_type_id=values.get("gpu_type_id"),
        region=values.get("region"),
        created_by=created_by,
        submitted_values=dict(values),
        package_ids=list(package_ids or []),
        idle_stop_minutes=idle_stop_minutes,
    )
    jobs.start(row.id, provisioner, ProvisionRequest(profile_name=resolved_profile_name, values=values))
    return row


_CLONE_IDENTITY_FIELDS = frozenset({"id", "name", "base_url", "worker_token", "tls_certificate", "enabled"})
_TRAILING_NUMBER = re.compile(r"^(.*\S)\s+\d+$")


def _taken_names(repository: ProvisionedComputeRepository, backend_registry: BackendRegistry) -> set:
    names = {backend.name for backend in backend_registry.backend_config_store.get_backends()}
    for row in repository.list_all():
        if row.status == STATE_MISSING or (row.status == STATE_FAILED and not row.handle):
            continue
        names.add(row.profile_name)
    return names


def _derive_clone_name(source_name: str, taken: set) -> str:
    match = _TRAILING_NUMBER.match(source_name)
    base = match.group(1) if match else source_name
    number = 2
    while f"{base} {number}" in taken:
        number += 1
    return f"{base} {number}"


async def clone_compute(
    registry: ComputeProvisionerRegistry,
    repository: ProvisionedComputeRepository,
    backend_registry: BackendRegistry,
    jobs: ComputeProvisioningJobs,
    row_id: str,
    *,
    name: Optional[str] = None,
    created_by: Optional[str] = None,
) -> ProvisionedCompute:
    source = _get_row(repository, row_id)
    if not source.handle or source.status == STATE_MISSING:
        raise ComputeNotCloneableError(
            f"Provisioned compute '{row_id}' is '{source.status}' and has no compute to copy - "
            "only compute that exists at the provider can be rented again"
        )
    provisioner = _get_provisioner(registry, source.provider_id)

    values = dict(source.submitted_values)
    if not values:
        if not source.gpu_type_id:
            raise ComputeNotCloneableError(
                "This compute was rented before the app remembered its options - "
                "rent it once from the form instead"
            )
        values = {"gpu_type_id": source.gpu_type_id}
    provider_values, retry_values = split_retry_values(values)
    values = {**await provisioner.values_for_another(source.handle, provider_values), **retry_values}

    source_backend = _get_target_backend(backend_registry, source.backend_id or "")
    taken = _taken_names(repository, backend_registry)
    if name:
        if name in taken:
            raise ComputeNameInUseError(f"The name '{name}' is already in use - pick a different name")
        clone_name = name
    else:
        clone_name = _derive_clone_name(source_backend.name, taken)

    backend_data = source_backend.model_dump(exclude=_CLONE_IDENTITY_FIELDS)
    backend_data["name"] = clone_name
    return await _create_backend_and_provision(
        registry,
        repository,
        backend_registry,
        jobs,
        provider_id=source.provider_id,
        backend_data=backend_data,
        values=values,
        created_by=created_by,
        package_ids=list(source.package_ids),
        idle_stop_minutes=source.idle_stop_minutes,
    )


async def _create_backend_and_provision(
    registry: ComputeProvisionerRegistry,
    repository: ProvisionedComputeRepository,
    backend_registry: BackendRegistry,
    jobs: ComputeProvisioningJobs,
    *,
    provider_id: str,
    backend_data: Dict[str, Any],
    values: Dict[str, Any],
    created_by: Optional[str],
    package_ids: Optional[List[str]] = None,
    idle_stop_minutes: Optional[int] = None,
) -> ProvisionedCompute:
    created = await backend_lifecycle.create_backend(backend_registry, backend_data)
    try:
        return await provision_compute(
            registry,
            repository,
            backend_registry,
            jobs,
            provider_id=provider_id,
            backend_id=created.id,
            values=values,
            created_by=created_by,
            package_ids=package_ids,
            idle_stop_minutes=idle_stop_minutes,
        )
    except (Exception, asyncio.CancelledError):
        await backend_lifecycle.delete_backend(backend_registry, created.id)
        raise


async def rent_compute(
    registry: ComputeProvisionerRegistry,
    repository: ProvisionedComputeRepository,
    backend_registry: BackendRegistry,
    jobs: ComputeProvisioningJobs,
    *,
    provider_id: str,
    values: Dict[str, Any],
    name: Optional[str] = None,
    created_by: Optional[str] = None,
    package_ids: Optional[List[str]] = None,
    idle_stop_minutes: Optional[int] = None,
) -> ProvisionedCompute:
    provisioner = _get_provisioner(registry, provider_id)
    taken = _taken_names(repository, backend_registry)
    requested = (name or "").strip()
    if requested:
        if requested in taken:
            raise ComputeNameInUseError(f"The name '{requested}' is already in use - pick a different name")
        rent_name = requested
    else:
        label = provisioner.label or provider_id
        rent_name = label if label not in taken else _derive_clone_name(label, taken)

    backend_data = {
        "name": rent_name,
        "engine": NATIVE_ENGINE,
        "driver": NATIVE_REMOTE_DRIVER,
        "enabled": False,
    }
    return await _create_backend_and_provision(
        registry,
        repository,
        backend_registry,
        jobs,
        provider_id=provider_id,
        backend_data=backend_data,
        values=values,
        created_by=created_by,
        package_ids=package_ids,
        idle_stop_minutes=idle_stop_minutes,
    )


async def refresh_status(
    registry: ComputeProvisionerRegistry,
    repository: ProvisionedComputeRepository,
    hub,
    row_id: str,
    backend_registry: Optional[BackendRegistry] = None,
) -> ProvisionedCompute:
    """On-demand reconcile against the provider. A row still `provisioning`
    or `starting` (its job owns the row until it lands) or one that never got
    a handle has nothing to ask the provider about and comes back as is."""
    row = _get_row(repository, row_id)
    if row.status in BRING_UP_STATES or not row.handle:
        return row
    provisioner = _get_provisioner(registry, row.provider_id)
    previous_state = row.status
    status = await provisioner.status(row.handle)
    record_reported_billing(repository, row_id, status)
    repository.update_status(row_id, status.state, detail=status.detail, checked_at=_now())
    if backend_registry is not None:
        await follow_backend_to_state(backend_registry, row.backend_id, previous_state, status.state)
    row = _get_row(repository, row_id)
    await broadcast_compute_status(hub, row)
    return row


async def stop_compute(
    registry: ComputeProvisionerRegistry,
    repository: ProvisionedComputeRepository,
    backend_registry: BackendRegistry,
    hub,
    row_id: str,
) -> ProvisionedCompute:
    """Stop the underlying resource and disable (never remove) its linked
    backend row - a stopped pod's backend must stop being selected for new
    generations without losing its configuration."""
    row = _get_row(repository, row_id)
    provisioner = _get_provisioner(registry, row.provider_id)
    await provisioner.stop(row.handle)
    repository.update_status(row_id, STATE_STOPPED, detail="Stopped by operator", checked_at=_now())

    await disable_backend(backend_registry, row.backend_id)

    row = _get_row(repository, row_id)
    await broadcast_compute_status(hub, row)
    return row


async def start_compute(
    registry: ComputeProvisionerRegistry,
    repository: ProvisionedComputeRepository,
    backend_registry: BackendRegistry,
    hub,
    jobs: ComputeProvisioningJobs,
    row_id: str,
) -> ProvisionedCompute:
    """Bring a stopped resource back: the row goes `starting` with a fresh
    timeline, the provisioner's `start()` runs in the background through
    `jobs`, and on success the (possibly new) connection details are written
    onto the linked backend and it is ENABLED - an explicit operator start,
    unlike the monitor, which never re-enables on its own. On failure the row
    lands on `failed` with the message and the backend stays disabled.

    Only a row in `STARTABLE_STATES` qualifies; anything else raises
    `ComputeNotStartableError` (409 at the route).
    """
    row = _get_row(repository, row_id)
    provisioner = _get_provisioner(registry, row.provider_id)
    if row.status not in STARTABLE_STATES or not row.handle:
        raise ComputeNotStartableError(
            f"Provisioned compute '{row_id}' is '{row.status}' - only stopped, unreachable "
            "or unknown compute can be started"
        )

    repository.clear_progress(row_id)
    repository.update_status(row_id, STATE_STARTING, detail="Starting")
    row = _get_row(repository, row_id)
    await broadcast_compute_status(hub, row)
    jobs.resume(row.id, provisioner, row.handle)
    return row


async def change_bid(
    registry: ComputeProvisionerRegistry,
    repository: ProvisionedComputeRepository,
    hub,
    row_id: str,
    price: float,
) -> ProvisionedCompute:
    row = _get_row(repository, row_id)
    provisioner = _get_provisioner(registry, row.provider_id)
    if not provisioner.supports_bid_change or not row.handle:
        raise ComputeBidNotSupportedError(
            f"Provisioned compute '{row_id}' has no bid to change - only interruptible compute can be re-bid"
        )
    values = await provisioner.change_bid(row.handle, price)
    repository.merge_submitted_values(row_id, values)
    row = _get_row(repository, row_id)
    await broadcast_compute_status(hub, row)
    return row


async def terminate_compute(
    registry: ComputeProvisionerRegistry,
    repository: ProvisionedComputeRepository,
    backend_registry: BackendRegistry,
    hub,
    jobs: ComputeProvisioningJobs,
    row_id: str,
) -> None:
    """Tear the resource down and delete the `ProvisionedCompute` row - the
    one irreversible step in this lifecycle. The linked backend row survives:
    it is the durable, user-facing object, so terminating only clears its
    connection details (base_url/worker_token) and disables it, returning it
    to "not configured" so the same row can be provisioned into again later.

    Terminating a row still `provisioning`/`starting` is how a bring-up is
    cancelled: the job is cancelled first (the provisioner cleans up what it
    created on `CancelledError`), and a row that never got a handle skips the
    provider's `terminate` - there is nothing it could name.
    """
    row = _get_row(repository, row_id)
    provisioner = _get_provisioner(registry, row.provider_id)
    await jobs.cancel(row_id)
    row = _get_row(repository, row_id)
    if row.handle:
        await provisioner.terminate(row.handle)

    if row.backend_id:
        backend = backend_registry.backend_config_store.get_backend(row.backend_id)
        if backend is not None:
            backend.base_url = ""
            backend.worker_token = ""
            backend.tls_certificate = None
            backend.enabled = False
            await backend_registry.update_backend(row.backend_id, backend)

    repository.delete(row_id)
    await broadcast_compute_removed(hub, row)
