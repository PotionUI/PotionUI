"""The `ComputeProvisioner` contract: what a plugin implements to let core
provision rented GPU compute.

A provisioner turns a `ProvisionRequest` into a running Remote Native worker
and reports/tears down its lifecycle. It never touches a `native.remote`
backend row - that's core's job (`src.features.provisioning.operations`),
driven by the `handle` a provisioner hands back from `provision()` and
expects unchanged in later `status`/`start`/`stop`/`terminate` calls. `handle` is
entirely the provisioner's choice; core only stores and echoes it back.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable, ClassVar, Dict, List, Optional

#: Every state a `ProvisionedCompute` row can be in. `provisioning`, `starting`
#: and `failed` are core's own (the background bring-up jobs set them); a
#: provisioner's `status()` reports the rest:
#:   provisioning - `provision()` is running in the background.
#:   starting    - `start()` is running in the background (a stopped resource
#:                 being brought back).
#:   running     - the provider says the resource is up AND the worker answers.
#:   stopped     - paused/exited, by the operator or by the provider.
#:   missing     - the provider no longer knows the handle.
#:   unreachable - the provider says running but the worker handshake fails.
#:   failed      - `provision()`/`start()` raised; the row keeps the message as detail.
#:   unknown     - the provider could not be asked (an API error, a timeout).
STATE_PROVISIONING = "provisioning"
STATE_STARTING = "starting"
STATE_RUNNING = "running"
STATE_STOPPED = "stopped"
STATE_MISSING = "missing"
STATE_UNREACHABLE = "unreachable"
STATE_PAUSED = "paused"
STATE_FAILED = "failed"
STATE_UNKNOWN = "unknown"
COMPUTE_STATES = (
    STATE_PROVISIONING, STATE_STARTING, STATE_RUNNING, STATE_STOPPED, STATE_MISSING,
    STATE_UNREACHABLE, STATE_PAUSED, STATE_FAILED, STATE_UNKNOWN,
)

#: Conventional `ProvisionProgress.stage` values, in the order a bring-up
#: usually passes through them. A provisioner may report any string; these
#: are the ones the admin UI has labels for.
STAGE_PREPARING = "preparing"
STAGE_CREATING = "creating"
STAGE_STARTING = "starting"
STAGE_WAITING_WORKER = "waiting_worker"
STAGE_READY = "ready"
STAGE_MODEL_PACKAGES = "model_packages"


class ComputeProvisionerError(RuntimeError):
    """Raised by a `ComputeProvisioner` when the underlying provider call fails
    (a rejected API key, a rate limit, a resource that no longer exists, ...)."""

class ComputeCapacityError(ComputeProvisionerError):
    pass


BADGE_TONES = ("neutral", "success", "warning", "danger", "info", "signal")


def normalize_badge_tone(tone: Any) -> str:
    return tone if isinstance(tone, str) and tone in BADGE_TONES else "neutral"


@dataclass(frozen=True)
class ComputeFieldBadgeV1:
    label: str
    tone: str = "neutral"

    def __post_init__(self) -> None:
        object.__setattr__(self, "tone", normalize_badge_tone(self.tone))


COLUMN_KINDS = ("text", "gb", "money_hr", "stock", "chips", "percent", "rate")


def normalize_column_kind(kind: Any) -> str:
    return kind if isinstance(kind, str) and kind in COLUMN_KINDS else "text"


@dataclass(frozen=True)
class ComputeFieldColumnV1:
    key: str
    label: str
    kind: str = "text"

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", normalize_column_kind(self.kind))


@dataclass(frozen=True)
class ComputeFieldGroupV1:
    key: str
    label: str
    detail: Optional[str] = None


@dataclass(frozen=True)
class ComputeFieldOptionV1:
    """One choice in a `ComputeFieldDescriptorV1` of type "select"."""
    value: str
    label: str
    detail: Optional[str] = None
    badges: List[ComputeFieldBadgeV1] = field(default_factory=list)
    cells: Optional[Dict[str, Any]] = None
    group: Optional[str] = None


@dataclass(frozen=True)
class ComputeFieldDescriptorV1:
    """One field a `ComputeProvisioner.describe_fields()` reports, describing
    its own `provision()` inputs to the admin UI."""
    key: str
    label: str
    type: str  # "text" | "number" | "select"
    required: bool = False
    default: Optional[Any] = None
    help_text: Optional[str] = None
    options: Optional[List[ComputeFieldOptionV1]] = None
    # Keys of other fields this descriptor's options depend on (e.g. a
    # "gpu_type_id" select narrowed once "data_center" is picked). Advisory
    # for the admin UI only - actual resolution happens in
    # describe_fields(values).
    depends_on: List[str] = field(default_factory=list)
    visible_when: Optional[Dict[str, Any]] = None
    min_value: Optional[float] = None
    unit: Optional[str] = None
    display: Optional[str] = None
    columns: Optional[List[ComputeFieldColumnV1]] = None
    groups: Optional[List[ComputeFieldGroupV1]] = None
    group: Optional[str] = None


@dataclass(frozen=True)
class ConnectionTestResult:
    ok: bool
    summary: str


@dataclass(frozen=True)
class ProvisionRequest:
    """What to provision. `profile_name` is the operator-chosen label a
    provisioner may use to identify/reuse its own resources (e.g. a network
    volume) across repeated provisions - it is not core's row id. `values`
    holds the provider's own fields (as described by `describe_fields()`),
    already validated against those descriptors by
    `src.features.provisioning.operations.provision_compute`."""
    profile_name: str
    values: Dict[str, Any]


@dataclass(frozen=True)
class ProvisionResult:
    """What a provisioner hands back after a successful `provision()` or
    `start()`.

    `handle` is passed back unchanged to every later `status`/`start`/`stop`/
    `terminate` call - it is the provisioner's own identifier for the
    resource, not anything core invents. `base_url`/`worker_token` are what
    core needs to create the `native.remote` backend row; `start()` returns
    them again because a provider may hand out a different port (and so a
    different URL) when a stopped resource comes back.
    """
    handle: str
    base_url: str
    worker_token: str
    ready: bool
    resource_ref: Optional[str] = None
    tls_certificate: Optional[str] = None
    values: Dict[str, Any] = field(default_factory=dict)
    price_per_hour: Optional[float] = None
    stopped_price_per_hour: Optional[float] = None
    started_at: Optional[datetime] = None


@dataclass(frozen=True)
class ComputeStatus:
    """Reconciled state of a provisioned resource. `state` is one of
    `COMPUTE_STATES`; `detail` is the provider-facing reason behind it
    ("pod EXITED", "handshake failed after 3 attempts"), shown verbatim to
    the admin."""
    state: str
    detail: Optional[str] = None
    price_per_hour: Optional[float] = None
    stopped_price_per_hour: Optional[float] = None
    started_at: Optional[datetime] = None


@dataclass(frozen=True)
class ProvisionProgress:
    """One step of a bring-up, reported by `provision()` through its
    `report` callable as soon as the provisioner observes it. `stage` is a
    free string (see the `STAGE_*` conventions); `message` is what the admin
    reads; `percent` is optional and only meaningful when the provisioner
    can estimate it."""
    stage: str
    message: str
    percent: Optional[int] = None


#: What core hands `provision()` to stream progress back. Awaiting it never
#: raises into the provisioner - core swallows its own persistence/broadcast
#: failures - so a provisioner calls it freely at every phase it can see.
ProgressReporter = Callable[[ProvisionProgress], Awaitable[None]]


class ComputeProvisioner(ABC):
    """Implemented by a plugin (manifest `hooks: backend: - hook: "compute.register"`)
    to provision rented GPU compute running the Remote Native worker.

    Registered by class, not instance - `ComputeProvisionerRegistry`
    instantiates it once per process.
    """

    #: Stable id this provisioner registers under (e.g. "runpod"). Used as the
    #: `provider_id` on every `ProvisionedCompute` row this provisioner creates.
    provider_id: ClassVar[str]

    #: Human-readable label for the admin UI. Falls back to `provider_id`.
    label: ClassVar[str] = ""

    #: Optional signup/referral notice the admin UI shows for this provider —
    #: a plugin may credit the project through the provider's referral program.
    #: Rendered as one understated line with an external link; both empty = no
    #: notice.
    signup_url: ClassVar[str] = ""
    signup_note: ClassVar[str] = ""

    supports_bid_change: ClassVar[bool] = False
    supports_connection_test: ClassVar[bool] = False

    @abstractmethod
    async def describe_fields(
        self, values: Optional[Dict[str, Any]] = None
    ) -> List[ComputeFieldDescriptorV1]:
        """Describe this provider's own `provision()` inputs for the admin UI
        (e.g. a `gpu_type` select sourced from this provider's own catalog, a
        `volume_size_gb` number). Core validates a provision request's
        `values` against these descriptors before calling `provision()` -
        the provisioner never sees an unvalidated value.

        `values` is whatever the form has been filled in with so far
        (possibly partial, possibly empty) - a provisioner whose descriptors
        declare `depends_on` uses it to resolve a dependent field's options
        (e.g. narrowing `gpu_type_id`'s choices once `data_center` is
        picked). A provisioner with no dependent fields ignores it."""

    async def test_connection(self) -> ConnectionTestResult:
        raise ComputeProvisionerError("This provider does not support testing the connection")

    async def setting_options(self, name: str) -> List[ComputeFieldOptionV1]:
        return []

    async def change_bid(self, handle: str, price: float) -> Dict[str, Any]:
        raise ComputeProvisionerError("This provider does not support changing a bid")

    async def values_for_another(self, handle: str, values: Dict[str, Any]) -> Dict[str, Any]:
        return values

    @abstractmethod
    async def provision(self, request: ProvisionRequest, report: ProgressReporter) -> ProvisionResult:
        """Create (or reuse) the underlying compute and start the Remote Native
        worker on it. Raises `ComputeProvisionerError` on failure.

        Runs as a background task: the admin request that started it has
        long returned, so `report` is the only channel back to the operator -
        call it at every phase the provisioner can observe (see `STAGE_*`),
        including each poll while waiting on the provider.

        Cancellation: an operator terminating the row mid-bring-up cancels
        the task, so `asyncio.CancelledError` may surface from any await in
        here. A provisioner must tear down whatever it has already created
        before re-raising - core cannot, since no `handle` exists yet."""

    @abstractmethod
    async def start(self, handle: str, report: ProgressReporter) -> ProvisionResult:
        """Bring a stopped resource back and wait for the Remote Native worker
        on it, reporting progress the same way `provision()` does (`STAGE_STARTING`
        while the provider brings it up, `STAGE_WAITING_WORKER`, `STAGE_READY`).
        Raises `ComputeProvisionerError` on failure.

        Returns a fresh `ProvisionResult` with the same `handle`: `base_url`
        and `worker_token` are re-read because a provider may assign a
        different port to a restarted resource. Must be idempotent for a
        resource that is already running - skip the provider's start call and
        go straight to waiting for the worker, never raise.

        Runs as a background task and may be cancelled (an operator terminating
        the row mid-start); the resource already exists, so `terminate()` is
        what cleans up afterwards - nothing to tear down here."""

    @abstractmethod
    async def status(self, handle: str) -> ComputeStatus:
        """Reconcile the resource identified by `handle` against the provider."""

    @abstractmethod
    async def stop(self, handle: str) -> None:
        """Stop the resource without destroying it - `start()` brings it back.
        A resource that no longer exists on the provider is not an error."""

    @abstractmethod
    async def terminate(self, handle: str) -> None:
        """Tear the resource down. Whether this also destroys persistent
        storage (a volume, a disk) is the provisioner's own policy - core
        only ever calls this once, when an operator asks to delete the
        `ProvisionedCompute` row entirely. Idempotent: a resource already
        gone on the provider counts as terminated, never as a failure -
        raising here would strand the row with no way to clean it up."""
