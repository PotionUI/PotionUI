"""Plan / provision / reconcile / start / deprovision for one RunPod
provisioning profile.

Provisions infrastructure only; returns connection details
`{base_url, worker_token}` for the backend that wires up the worker. RunPod
is a hosting provider, not an engine - core owns backend rows and the worker
protocol.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, Optional, Tuple

import httpx

from src.plugin_api.providers import client_ssl_context
from src.plugin_api.compute import (
    STAGE_CREATING,
    STAGE_PREPARING,
    STAGE_READY,
    STAGE_STARTING,
    STAGE_WAITING_WORKER,
    ProgressReporter,
    ProvisionProgress,
)

from .client import Pod, RunPodAPIError, RunPodClient, RunPodNotFoundError
from .resources import RunPodResourceManager
from .worker_token import generate_worker_token

PLUGIN_ID = "runpod-provider"

#: `base_url, worker_token -> did the handshake succeed`. Injectable so a
#: test never makes a real network call; the default only ever runs against
#: a real, operator-provisioned pod.
ReadinessProbe = Callable[[str, str], Awaitable[bool]]

STATUS_RUNNING = "running"
STATUS_STOPPED = "stopped"
STATUS_MISSING = "missing"
STATUS_UNREACHABLE = "unreachable"

#: `ProvisioningProfile.network_volume` sentinels; any other value is an
#: existing volume's RunPod id.
NETWORK_VOLUME_CREATE = "__create__"
NETWORK_VOLUME_NONE = "__none__"
GLOBAL_VOLUME_PREFIX = "global:"


async def worker_answers(client: httpx.AsyncClient, base_url: str, worker_token: str) -> bool:
    try:
        response = await client.get(
            f"{base_url}/v1/worker",
            headers={"Authorization": f"Bearer {worker_token}"},
        )
        return response.status_code == 200
    except httpx.HTTPError:
        return False


@dataclass(frozen=True)
class ProvisioningProfile:
    name: str
    gpu_type_id: str
    image_ref: str
    region: Optional[str] = None
    volume_size_gb: int = 100
    worker_port: int = 7690
    container_registry_auth_id: Optional[str] = None
    container_disk_gb: int = 20
    network_volume: str = NETWORK_VOLUME_CREATE
    allowed_cuda_versions: Tuple[str, ...] = ()
    min_ram_per_gpu_gb: Optional[int] = None
    min_vcpu_per_gpu: Optional[int] = None


@dataclass(frozen=True)
class ProvisionResult:
    pod_id: str
    volume_id: Optional[str]
    base_url: str
    worker_token: str
    ready: bool
    price_per_hour: Optional[float] = None
    stopped_price_per_hour: Optional[float] = None
    started_at: Optional[datetime] = None


@dataclass(frozen=True)
class DeprovisionResult:
    pod_stopped: bool
    pod_terminated: bool
    volume_deleted: bool


DISK_USD_PER_GB_MONTH = 0.20
NETWORK_VOLUME_USD_PER_GB_MONTH = 0.07
NETWORK_VOLUME_LARGE_USD_PER_GB_MONTH = 0.05
NETWORK_VOLUME_LARGE_GB = 1000
HOURS_PER_MONTH = 730.0


def _started_at(pod: Pod) -> Optional[datetime]:
    if not pod.last_started_at:
        return None
    try:
        moment = datetime.fromisoformat(pod.last_started_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def storage_cost_per_hour(pod: Pod, network_volume_gb: float) -> Optional[float]:
    monthly = (pod.container_disk_gb + pod.volume_gb) * DISK_USD_PER_GB_MONTH
    volume_rate = (
        NETWORK_VOLUME_LARGE_USD_PER_GB_MONTH
        if network_volume_gb >= NETWORK_VOLUME_LARGE_GB
        else NETWORK_VOLUME_USD_PER_GB_MONTH
    )
    monthly += network_volume_gb * volume_rate
    return round(monthly / HOURS_PER_MONTH, 6) if monthly > 0 else None


@dataclass(frozen=True)
class ReconcileOutcome:
    """`reconcile()`'s result: `state` is one of the `STATUS_*` constants;
    `detail` is the provider-facing reason behind it, shown verbatim to the
    admin (`RunpodComputeProvisioner.status()` passes it straight through as
    `ComputeStatus.detail`)."""
    state: str
    detail: str
    price_per_hour: Optional[float] = None
    started_at: Optional[datetime] = None


def _worker_token_key(profile_name: str) -> str:
    return f"worker_token:{profile_name}"


class RunPodProvisioningManager:
    def __init__(
        self,
        client: RunPodClient,
        resources: RunPodResourceManager,
        plugin_repository: Any,
        *,
        readiness_probe: Optional[ReadinessProbe] = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        pod_start_timeout_seconds: float = 300,
        poll_interval_seconds: float = 5,
        handshake_attempts: int = 90,
        handshake_interval_seconds: float = 10,
    ):
        self._client = client
        self._resources = resources
        self._repo = plugin_repository
        self._readiness_probe = readiness_probe
        self._sleep = sleep
        self._pod_start_timeout_seconds = pod_start_timeout_seconds
        self._poll_interval_seconds = poll_interval_seconds
        self._handshake_attempts = handshake_attempts
        self._handshake_interval_seconds = handshake_interval_seconds

    async def _create_or_reuse_volume(self, profile: ProvisioningProfile, report: ProgressReporter) -> str:
        """Reuses this profile's own recorded volume when there is one. A
        recorded volume can be deleted out-of-band (RunPod console); verify
        before reuse and recreate on 404."""
        existing = self._resources.get(profile.name, "network_volume")
        if existing is not None:
            try:
                volume = await self._client.get_network_volume(existing.runpod_id)
                await report(ProvisionProgress(STAGE_PREPARING, f"Reusing network volume {volume.id}", 10))
                return volume.id
            except RunPodNotFoundError:
                self._resources.delete(profile.name, "network_volume")

        await report(ProvisionProgress(
            STAGE_PREPARING,
            f"Creating network volume ({profile.volume_size_gb} GB) in {profile.region or 'the default data center'}",
            10,
        ))
        volume = await self._client.create_network_volume(
            name=f"potionui-{profile.name}",
            size_gb=profile.volume_size_gb,
            data_center_id=profile.region or "",
        )
        self._resources.record(
            profile.name, "network_volume", volume.id, meta={"data_center_id": volume.data_center_id}
        )
        return volume.id

    async def provision(self, profile: ProvisioningProfile, report: ProgressReporter) -> ProvisionResult:
        global_volume_id = None
        if profile.network_volume == NETWORK_VOLUME_NONE:
            await report(ProvisionProgress(STAGE_PREPARING, "No persistent volume", 10))
            volume_id = None
        elif profile.network_volume.startswith(GLOBAL_VOLUME_PREFIX):
            volume_id = None
            global_volume_id = profile.network_volume[len(GLOBAL_VOLUME_PREFIX):]
            await report(ProvisionProgress(STAGE_PREPARING, f"Using global volume {global_volume_id}", 10))
        elif profile.network_volume == NETWORK_VOLUME_CREATE:
            volume_id = await self._create_or_reuse_volume(profile, report)
        else:
            # An admin-selected existing volume - the caller already
            # verified it exists and resolved `profile.region` from it.
            volume_id = profile.network_volume
            self._resources.record(
                profile.name, "network_volume", volume_id, meta={"data_center_id": profile.region}
            )
            await report(ProvisionProgress(STAGE_PREPARING, f"Reusing network volume {volume_id}", 10))

        worker_token = generate_worker_token()
        dc_label = profile.region or "any data center"
        await report(ProvisionProgress(STAGE_CREATING, f"Requesting pod ({profile.gpu_type_id} in {dc_label})", 30))
        create_pod_kwargs: Dict[str, Any] = dict(
            name=f"potionui-{profile.name}",
            image_name=profile.image_ref,
            container_registry_auth_id=profile.container_registry_auth_id,
            gpu_type_ids=[profile.gpu_type_id],
            env={
                "POTIONUI_WORKER_TOKEN": worker_token,
                "POTIONUI_WORKER_HOST": "0.0.0.0",
                "POTIONUI_WORKER_PORT": str(profile.worker_port),
                "POTIONUI_WORKER_PROVIDER": "runpod",
            },
            ports=[f"{profile.worker_port}/http"],
            network_volume_id=volume_id,
            container_disk_in_gb=profile.container_disk_gb,
            data_center_ids=[profile.region] if profile.region else None,
            allowed_cuda_versions=list(profile.allowed_cuda_versions),
        )
        if profile.min_ram_per_gpu_gb:
            create_pod_kwargs["min_ram_per_gpu_gb"] = profile.min_ram_per_gpu_gb
        if profile.min_vcpu_per_gpu:
            create_pod_kwargs["min_vcpu_per_gpu"] = profile.min_vcpu_per_gpu
        if global_volume_id:
            create_pod_kwargs["global_volume_id"] = global_volume_id
        if volume_id or global_volume_id:
            create_pod_kwargs["volume_mount_path"] = "/models"
        pod = await self._client.create_pod(**create_pod_kwargs)
        self._resources.record(
            profile.name, "pod", pod.id, meta={"worker_port": profile.worker_port}
        )
        self._repo.set_plugin_setting(
            PLUGIN_ID, _worker_token_key(profile.name), worker_token, is_secret=True
        )
        await report(ProvisionProgress(STAGE_CREATING, f"Pod {pod.id} created", 30))

        pod = await self._wait_for_pod_running(pod, report)

        base_url = _proxy_url(pod.id, profile.worker_port)
        ready = await self._wait_for_worker(base_url, worker_token, report)

        return ProvisionResult(
            pod_id=pod.id,
            volume_id=volume_id,
            base_url=base_url,
            worker_token=worker_token,
            ready=ready,
            **await self._cost_fields(pod, volume_id),
        )

    async def _wait_for_pod_running(self, pod: Pod, report: ProgressReporter) -> Pod:
        """Polls `get_pod` until `desired_status == "RUNNING"`. The pod
        `create_pod` handed back is usually already RUNNING - in that case
        this reports once and returns immediately."""
        elapsed = 0.0
        while True:
            if pod.desired_status == "RUNNING":
                await report(ProvisionProgress(STAGE_STARTING, f"Pod {pod.id} is RUNNING", 50))
                return pod

            await report(ProvisionProgress(
                STAGE_STARTING,
                f"Waiting for pod {pod.id} to start ({int(elapsed)}s, status {pod.desired_status})",
                50,
            ))

            if elapsed >= self._pod_start_timeout_seconds:
                raise RunPodAPIError(
                    0,
                    f"Pod {pod.id} did not reach RUNNING within {int(self._pod_start_timeout_seconds)}s "
                    f"(last status: {pod.desired_status})",
                )

            await self._sleep(self._poll_interval_seconds)
            elapsed += self._poll_interval_seconds

            try:
                pod = await self._client.get_pod(pod.id)
            except RunPodNotFoundError as exc:
                raise RunPodAPIError(0, f"Pod {pod.id} disappeared while starting") from exc

    @asynccontextmanager
    async def _probing(self) -> AsyncIterator[ReadinessProbe]:
        if self._readiness_probe is not None:
            yield self._readiness_probe
            return
        async with httpx.AsyncClient(timeout=10.0, verify=client_ssl_context()) as client:
            yield partial(worker_answers, client)

    async def _wait_for_worker(self, base_url: str, worker_token: str, report: ProgressReporter) -> bool:
        """Probes the worker handshake up to `_handshake_attempts` times,
        `_handshake_interval_seconds` apart. Reports every failed attempt; a
        successful attempt reports `STAGE_READY` instead of one more
        `STAGE_WAITING_WORKER` report for that same attempt."""
        async with self._probing() as probe:
            for attempt in range(1, self._handshake_attempts + 1):
                if await probe(base_url, worker_token):
                    await report(ProvisionProgress(STAGE_READY, "Worker is up", 100))
                    return True

                elapsed = int(attempt * self._handshake_interval_seconds)
                percent = min(90, 70 + round(20 * attempt / self._handshake_attempts))
                await report(ProvisionProgress(
                    STAGE_WAITING_WORKER,
                    f"Waiting for the worker to answer (attempt {attempt}/{self._handshake_attempts}, {elapsed}s)",
                    percent,
                ))

                if attempt < self._handshake_attempts:
                    await self._sleep(self._handshake_interval_seconds)

        await report(ProvisionProgress(
            STAGE_WAITING_WORKER,
            f"The worker did not answer after {self._handshake_attempts} attempts",
            90,
        ))
        return False

    async def start(self, profile_name: str, report: ProgressReporter) -> ProvisionResult:
        """Resume this profile's recorded pod and wait for the worker, with
        the same polling/handshake reporting as `provision`. A pod already
        RUNNING skips the resume call and goes straight to the handshake -
        an operator can start an `unreachable` row to re-wait for the worker."""
        pod_record = self._resources.get(profile_name, "pod")
        if pod_record is None:
            raise RunPodAPIError(0, "No pod recorded for this profile - provision again")

        worker_token = self._read_worker_token(profile_name)
        if worker_token is None:
            raise RunPodAPIError(0, "Worker token missing - terminate and provision again")

        try:
            pod = await self._client.get_pod(pod_record.runpod_id)
        except RunPodNotFoundError as exc:
            raise RunPodAPIError(0, f"Pod {pod_record.runpod_id} no longer exists on RunPod") from exc

        if pod.desired_status == "TERMINATED":
            raise RunPodAPIError(0, f"Pod {pod.id} is TERMINATED - terminate this compute and provision again")

        if pod.desired_status not in ("RUNNING", "STARTING", "PROVISIONING"):
            await report(ProvisionProgress(STAGE_STARTING, f"Resuming pod {pod.id}", 30))
            pod = await self._client.start_pod(pod.id)

        pod = await self._wait_for_pod_running(pod, report)

        worker_port = pod_record.meta.get("worker_port", 7690)
        base_url = _proxy_url(pod.id, worker_port)
        ready = await self._wait_for_worker(base_url, worker_token, report)

        volume_record = self._resources.get(profile_name, "network_volume")
        volume_id = volume_record.runpod_id if volume_record is not None else None
        return ProvisionResult(
            pod_id=pod.id,
            volume_id=volume_id,
            base_url=base_url,
            worker_token=worker_token,
            ready=ready,
            **await self._cost_fields(pod, volume_id),
        )

    async def _cost_fields(self, pod: Pod, volume_id: Optional[str]) -> Dict[str, Any]:
        volume_gb = 0.0
        if volume_id:
            try:
                volume_gb = float((await self._client.get_network_volume(volume_id)).size_gb or 0)
            except RunPodAPIError:
                volume_gb = 0.0
        return {
            "price_per_hour": pod.cost_per_hr,
            "stopped_price_per_hour": storage_cost_per_hour(pod, volume_gb),
            "started_at": _started_at(pod),
        }

    async def reconcile(self, profile_name: str) -> ReconcileOutcome:
        pod_record = self._resources.get(profile_name, "pod")
        if pod_record is None:
            return ReconcileOutcome(STATUS_MISSING, "No pod recorded for this profile")

        try:
            pod = await self._client.get_pod(pod_record.runpod_id)
        except RunPodNotFoundError:
            return ReconcileOutcome(STATUS_MISSING, f"Pod {pod_record.runpod_id} no longer exists on RunPod")

        if pod.desired_status == "TERMINATED":
            return ReconcileOutcome(STATUS_MISSING, f"Pod {pod.id} is TERMINATED")
        if pod.desired_status == "EXITED":
            return ReconcileOutcome(STATUS_STOPPED, f"Pod {pod.id} is EXITED (stopped)")
        if pod.desired_status != "RUNNING":
            return ReconcileOutcome(STATUS_UNREACHABLE, f"Pod {pod.id} is {pod.desired_status}")

        token = self._read_worker_token(profile_name)
        if token is None:
            return ReconcileOutcome(STATUS_UNREACHABLE, "Worker token missing - re-provision")

        worker_port = pod_record.meta.get("worker_port", 7690)
        base_url = _proxy_url(pod.id, worker_port)
        async with self._probing() as probe:
            ready = await probe(base_url, token)
        if ready:
            return ReconcileOutcome(
                STATUS_RUNNING, f"Pod {pod.id} RUNNING, worker answered",
                price_per_hour=pod.cost_per_hr, started_at=_started_at(pod),
            )
        return ReconcileOutcome(
            STATUS_UNREACHABLE, f"Pod {pod.id} RUNNING but the worker handshake failed",
            price_per_hour=pod.cost_per_hr, started_at=_started_at(pod),
        )

    async def deprovision(
        self,
        profile_name: str,
        *,
        terminate_pod: bool = False,
        delete_volume: bool = False,
    ) -> DeprovisionResult:
        """`terminate_pod` and `delete_volume` are separate, explicit
        choices - both default to False, so a bare call only ever stops the
        pod and never touches the volume. Destroying the volume requires the
        caller to opt in twice: once by asking to terminate (rather than
        merely stop) the pod, and again by asking to delete the volume."""
        pod_record = self._resources.get(profile_name, "pod")
        pod_stopped = False
        pod_terminated = False

        if pod_record is not None:
            # A pod already gone on RunPod's side (console deletion, reclaim)
            # counts as torn down - the point is the cleanup, not the call.
            if terminate_pod:
                try:
                    await self._client.terminate_pod(pod_record.runpod_id)
                except RunPodNotFoundError:
                    pass
                self._resources.delete(profile_name, "pod")
                self._repo.delete_plugin_setting(PLUGIN_ID, _worker_token_key(profile_name))
                pod_terminated = True
            else:
                try:
                    await self._client.stop_pod(pod_record.runpod_id)
                except RunPodNotFoundError:
                    self._resources.delete(profile_name, "pod")
                pod_stopped = True

        volume_deleted = False
        if delete_volume:
            volume_record = self._resources.get(profile_name, "network_volume")
            if volume_record is not None:
                try:
                    await self._client.delete_network_volume(volume_record.runpod_id)
                except RunPodNotFoundError:
                    pass
                self._resources.delete(profile_name, "network_volume")
                volume_deleted = True

        return DeprovisionResult(
            pod_stopped=pod_stopped,
            pod_terminated=pod_terminated,
            volume_deleted=volume_deleted,
        )

    def _read_worker_token(self, profile_name: str) -> Optional[str]:
        setting = self._repo.get_plugin_setting(PLUGIN_ID, _worker_token_key(profile_name))
        return setting.setting_value if setting else None


def _proxy_url(pod_id: str, port: int) -> str:
    """RunPod's HTTP proxy URL format for an exposed port
    (docs.runpod.io/pods/configuration/expose-ports)."""
    return f"https://{pod_id}-{port}.proxy.runpod.net"
