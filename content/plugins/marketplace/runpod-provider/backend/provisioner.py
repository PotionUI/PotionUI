"""Adapts `RunPodProvisioningManager` to core's `ComputeProvisioner` contract
(registered via the `compute.register` hook in `hooks/compute_hooks.py`).

`handle` is this plugin's `profile_name` - resources are keyed by it, not by
RunPod's own pod id.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

from src.plugin_api import PluginRepository
from src.plugin_api.compute import (
    STAGE_PREPARING,
    ComputeCapacityError,
    ComputeFieldBadgeV1,
    ComputeFieldColumnV1,
    ComputeFieldDescriptorV1,
    ComputeFieldGroupV1,
    ComputeFieldOptionV1,
    ComputeProvisioner,
    ComputeProvisionerError,
    ComputeStatus,
    ConnectionTestResult,
    ProgressReporter,
    ProvisionProgress,
    ProvisionRequest,
    ProvisionResult,
)

from . import account, catalog_client
from .catalog_client import DataCenter as LiveDataCenter
from .catalog_client import GpuAvailability, GpuSpec, RunPodCatalogError, unplaced_gpus
from .client import GlobalVolume, NetworkVolume, RunPodAPIError, RunPodClient, RunPodPlacementError
from .provisioning import (
    GLOBAL_VOLUME_PREFIX,
    NETWORK_VOLUME_CREATE,
    NETWORK_VOLUME_NONE,
    ProvisioningProfile,
    RunPodProvisioningManager,
)
from .resources import RunPodResourceManager
from .settings import RunPodSettings, load_settings, parse_cuda_versions, positive_int

logger = logging.getLogger(__name__)

#: Fixed defaults with no admin-facing field. `container_disk_gb` is scratch
#: space, unrelated to the persistent network volume `volume_size_gb`.
_WORKER_PORT = 7690
_CONTAINER_DISK_GB = 20

#: `gpuAvailability.stockStatus` values that mean "don't offer this GPU" -
#: RunPod returns the GPU either way, distinguished only by this string.
_OUT_OF_STOCK = {"none", ""}

#: Ranks `stockStatus` for auto-picking a data center - unranked values (an
#: unrecognized string, missing entirely) sort last, not first.
_STOCK_RANK = {"high": 3, "medium": 2, "low": 1}

#: Substrings RunPod's own pod-create error text uses when a GPU/data-center
#: combo has no capacity right now - matched case-insensitively since the
#: exact wording isn't a documented contract.
_NO_CAPACITY_MARKERS = (
    "could not find any pods with required specifications",
    "no instances available",
)


def _is_no_capacity(message: str, placement_failed: bool = False) -> bool:
    lowered = message.lower()
    return placement_failed or any(marker in lowered for marker in _NO_CAPACITY_MARKERS)

def _with_capacity_hint(message: str, placement_failed: bool = False) -> str:
    """Appends an actionable hint to a no-capacity-shaped RunPod error,
    leaving every other error message untouched."""
    lowered = message.lower()
    if placement_failed or any(marker in lowered for marker in _NO_CAPACITY_MARKERS):
        return (
            f"{message} - the chosen GPU appears out of stock in that data "
            "center on Secure Cloud right now. Try another GPU or data center."
        )
    return message


NETWORK_VOLUME_USD_PER_GB_MONTH = 0.07

_GROUP_IN_STOCK = "in_stock"
_GROUP_OUT_OF_STOCK = "out_of_stock"
_CELL_STOCK_OUT = "out"

_GPU_COLUMNS = [
    ComputeFieldColumnV1("gpu", "GPU"),
    ComputeFieldColumnV1("vram_gb", "VRAM", "gb"),
    ComputeFieldColumnV1("price", "Price", "money_hr"),
    ComputeFieldColumnV1("stock", "Availability", "stock"),
    ComputeFieldColumnV1("data_centers", "Data centers", "chips"),
]

_STOCK_TONES = {"high": "success", "medium": "warning", "low": "danger"}


def _short_gpu_name(name: str) -> str:
    for prefix in ("NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _stock_cell(entries: List[GpuAvailability]) -> str:
    best = (_best_stock_status(entries) or "").strip().lower()
    return best if best in _STOCK_RANK else _CELL_STOCK_OUT


def _stock_badge(status: Optional[str]) -> Optional[ComputeFieldBadgeV1]:
    status = (status or "").strip()
    if not status:
        return None
    if status.lower() in _OUT_OF_STOCK:
        return ComputeFieldBadgeV1(label="Out of stock", tone="danger")
    return ComputeFieldBadgeV1(label=f"{status} stock", tone=_STOCK_TONES.get(status.lower(), "neutral"))


def _gpu_badges(
    memory_gb: Optional[int],
    status: Optional[str],
    spec: Optional[GpuSpec] = None,
    price_per_hr: Optional[float] = None,
) -> List[ComputeFieldBadgeV1]:
    badges = []
    if memory_gb:
        badges.append(ComputeFieldBadgeV1(label=f"{memory_gb} GB"))
    if spec is not None and spec.ram_gb:
        badges.append(ComputeFieldBadgeV1(label=f"\u2265 {spec.ram_gb} GB RAM"))
    if spec is not None and spec.vcpu:
        badges.append(ComputeFieldBadgeV1(label=f"\u2265 {spec.vcpu} vCPU"))
    if price_per_hr:
        badges.append(ComputeFieldBadgeV1(label=f"${price_per_hr:.2f}/hr"))
    stock = _stock_badge(status)
    if stock is not None:
        badges.append(stock)
    return badges


def _host_shortfall(spec: Optional[GpuSpec], min_ram: Optional[int], min_vcpu: Optional[int]) -> str:
    if spec is None:
        return ""
    parts = []
    if min_ram and spec.ram_gb and spec.ram_gb < min_ram:
        parts.append(f"{min_ram} GB RAM")
    if min_vcpu and spec.vcpu and spec.vcpu < min_vcpu:
        parts.append(f"{min_vcpu} vCPU")
    return " and ".join(parts)


def _gpu_union_detail(entries: List[GpuAvailability], data_center_id: Optional[str] = None) -> Optional[str]:
    if data_center_id:
        return f"In {data_center_id}"
    count = len(entries)
    if not count:
        return "Out of stock in every data center"
    return f"In {count} data center{'s' if count != 1 else ''}"


def _gpu_union_badges(entries: List[GpuAvailability], spec: Optional[GpuSpec] = None) -> List[ComputeFieldBadgeV1]:
    memory_gb = next((gpu.memory_gb for gpu in entries if gpu.memory_gb), None)
    prices = [gpu.price_per_hr for gpu in entries if gpu.price_per_hr]
    return _gpu_badges(memory_gb, _best_stock_status(entries), spec, min(prices) if prices else None)


def _best_stock_status(entries: List[GpuAvailability]) -> Optional[str]:
    ranked = [gpu for gpu in entries if (gpu.stock_status or "").strip().lower() in _STOCK_RANK]
    if not ranked:
        if entries and all((gpu.stock_status or "").strip().lower() in _OUT_OF_STOCK for gpu in entries):
            return "None"
        return None
    return max(ranked, key=lambda gpu: _STOCK_RANK[gpu.stock_status.strip().lower()]).stock_status


def _best_stocked_data_center(data_centers: List[LiveDataCenter], gpu_type_id: str) -> Optional[str]:
    """The data center to auto-pick for `gpu_type_id`: highest `stockStatus`
    first, then lowest data-center id for a deterministic tiebreak."""
    candidates = []
    for dc in data_centers:
        gpu = next((g for g in dc.gpus if g.gpu_type_id == gpu_type_id), None)
        if gpu is None:
            continue
        status = (gpu.stock_status or "").strip().lower()
        if status in _OUT_OF_STOCK:
            continue
        candidates.append((_STOCK_RANK.get(status, 0), dc.id))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: (-pair[0], pair[1]))
    return candidates[0][1]


def _first_data_center_offering(data_centers: List[LiveDataCenter], gpu_type_id: str) -> Optional[str]:
    offering = sorted(dc.id for dc in data_centers if any(g.gpu_type_id == gpu_type_id for g in dc.gpus))
    return offering[0] if offering else None


class RunpodComputeProvisioner(ComputeProvisioner):
    provider_id = "runpod"
    label = "RunPod"
    signup_url = "https://runpod.io/?ref=0y7tgfbp"
    signup_note = (
        "No RunPod account yet? Signing up through this link supports "
        "PotionUI's development at no extra cost to you."
    )

    def __init__(self) -> None:
        self._plugin_repository = PluginRepository()
        self._resources = RunPodResourceManager()

    supports_connection_test = True

    async def test_connection(self) -> ConnectionTestResult:
        return await account.connection_summary(load_settings(self._plugin_repository).api_key)

    async def setting_options(self, name: str) -> List[ComputeFieldOptionV1]:
        api_key = load_settings(self._plugin_repository).api_key
        if name == "gpu_type_id":
            return await account.gpu_options(api_key)
        if name == "region":
            return await account.data_center_options(api_key)
        return []

    def _manager(self, client: RunPodClient) -> RunPodProvisioningManager:
        return RunPodProvisioningManager(client, self._resources, self._plugin_repository)

    def _require_api_key(self):
        settings = load_settings(self._plugin_repository)
        if not settings.api_key:
            raise ComputeProvisionerError("RunPod API key is not configured")
        return settings

    async def describe_fields(
        self, values: Optional[Dict[str, Any]] = None
    ) -> List[ComputeFieldDescriptorV1]:
        settings = load_settings(self._plugin_repository)
        values = values or {}
        live_data_centers = await self._live_data_centers(settings.api_key)

        # No live catalog, no form.
        if live_data_centers is None:
            raise ComputeProvisionerError(
                "RunPod's catalog is unreachable, so GPU availability can't be shown "
                f"({getattr(self, '_catalog_error', None) or 'unknown error'}). "
                "Check the API key in the RunPod Provider plugin settings and retry."
            )

        volumes = await self._account_volumes(settings.api_key)
        global_volumes = await self._account_global_volumes(settings.api_key)

        specs = await self._gpu_specs(settings.api_key, live_data_centers)

        fields = [
            self._network_volume_field(volumes, global_volumes),
            self._data_center_field(values, live_data_centers, volumes),
            *self._host_minimum_fields(settings),
            self._gpu_type_field(settings, values, live_data_centers, volumes, specs),
            *self._filter_fields(settings),
        ]
        if values.get("network_volume", NETWORK_VOLUME_CREATE) == NETWORK_VOLUME_CREATE:
            fields.append(
                ComputeFieldDescriptorV1(
                    key="volume_size_gb",
                    label="Volume Size (GB)",
                    type="number",
                    required=True,
                    default=settings.volume_size_gb,
                    help_text="Size of the persistent network volume models are cached on.",
                    depends_on=["network_volume"],
                    min_value=1,
                    unit="GB",
                    group="storage",
                )
            )
        return fields

    async def _account_volumes(self, api_key: str) -> List[NetworkVolume]:
        """The account's existing network volumes, or `[]` if listing fails -
        a degraded form (create/none only) rather than a hard refusal, since
        `describe_fields` already refuses loudly when the catalog itself is
        unreachable."""
        client = RunPodClient(api_key=api_key)
        try:
            return await client.list_network_volumes()
        except RunPodAPIError as exc:
            logger.warning("RunPod network volume listing unavailable: %s", exc)
            return []
        finally:
            await client.aclose()

    async def _account_global_volumes(self, api_key: str) -> List[GlobalVolume]:
        client = RunPodClient(api_key=api_key)
        try:
            return await client.list_global_volumes()
        except RunPodAPIError as exc:
            logger.warning("RunPod global volume listing unavailable: %s", exc)
            return []
        finally:
            await client.aclose()

    def _network_volume_field(
        self, volumes: List[NetworkVolume], global_volumes: Optional[List[GlobalVolume]] = None
    ) -> ComputeFieldDescriptorV1:
        options = [
            ComputeFieldOptionV1(
                value=NETWORK_VOLUME_CREATE,
                label="Create new volume",
                detail="Keeps models between rentals.",
                cells={"storage_gb_month": NETWORK_VOLUME_USD_PER_GB_MONTH},
            ),
            ComputeFieldOptionV1(
                value=NETWORK_VOLUME_NONE,
                label="No persistent storage",
                detail="Models re-upload on every new pod.",
            ),
            *(
                ComputeFieldOptionV1(
                    value=volume.id,
                    label=volume.name,
                    detail=volume.id,
                    badges=[
                        ComputeFieldBadgeV1(label="Network"),
                        ComputeFieldBadgeV1(label=volume.data_center_id),
                        ComputeFieldBadgeV1(label=f"{volume.size_gb} GB"),
                    ],
                    cells={
                        "size_gb": volume.size_gb,
                        "data_center": volume.data_center_id,
                        "storage_gb_month": NETWORK_VOLUME_USD_PER_GB_MONTH,
                    },
                )
                for volume in volumes
            ),
            *(
                ComputeFieldOptionV1(
                    value=f"{GLOBAL_VOLUME_PREFIX}{volume.id}",
                    label=volume.name,
                    detail=volume.id,
                    badges=[
                        ComputeFieldBadgeV1(label="Global", tone="info"),
                        ComputeFieldBadgeV1(label="Any data center"),
                    ],
                )
                for volume in global_volumes or []
            ),
        ]
        return ComputeFieldDescriptorV1(
            key="network_volume",
            label="Network Volume",
            type="select",
            required=True,
            default=NETWORK_VOLUME_CREATE,
            help_text="Persistent storage for cached models across pods.",
            options=options,
            group="storage",
        )

    async def _live_data_centers(self, api_key: Optional[str]) -> Optional[List[LiveDataCenter]]:
        """The live catalog, or `None` with the reason on `self._catalog_error`."""
        self._catalog_error: Optional[str] = None
        if not api_key:
            self._catalog_error = "no RunPod API key configured"
            return None
        try:
            return await catalog_client.get_catalog(api_key)
        except RunPodCatalogError as exc:
            logger.warning("RunPod catalog unavailable, using the static catalog instead: %s", exc)
            self._catalog_error = str(exc)
            return None

    async def _resolve_data_center_id(
        self,
        *,
        requested: Optional[str],
        gpu_type_id: str,
        pinned: Optional[str],
        settings: RunPodSettings,
    ) -> str:
        """Resolution order: an explicit choice wins, but must agree with
        `pinned` if given (the network volume being used, and the models on
        it, live in one data center for its lifetime). Absent an explicit
        choice, `pinned` wins; failing that, the live catalog auto-picks the
        best-stocked data center for `gpu_type_id`; failing that, the
        `region` plugin setting; failing that, a clean error naming the
        field."""
        if requested:
            if pinned and requested != pinned:
                raise ComputeProvisionerError(
                    f"This backend's network volume already lives in '{pinned}' - its models are "
                    "stored there. Choose that data center, or delete the existing volume before "
                    "provisioning in a different one."
                )
            return requested

        if pinned:
            return pinned

        live_data_centers = await self._live_data_centers(settings.api_key)
        if live_data_centers is not None:
            best = _best_stocked_data_center(live_data_centers, gpu_type_id)
            if best is not None:
                return best
            offering = _first_data_center_offering(live_data_centers, gpu_type_id)
            if offering is not None:
                return offering

        if settings.region:
            return settings.region

        if live_data_centers is not None and any(
            gpu.gpu_type_id == gpu_type_id for gpu in unplaced_gpus(live_data_centers)
        ):
            raise ComputeCapacityError(
                "This GPU has no stock in any data center right now, so there is nowhere to "
                "place it. Wait for capacity, or choose another GPU."
            )

        raise ComputeProvisionerError(
            "'data_center_id' is required - RunPod's live catalog is unavailable, so a data "
            "center can't be picked automatically. Choose one explicitly, or set 'region' in "
            "the RunPod Provider plugin settings"
        )

    def _pinned_data_center(self, profile_name: str) -> Optional[str]:
        record = self._resources.get(profile_name, "network_volume")
        if record is None:
            return None
        return record.meta.get("data_center_id")

    @staticmethod
    def _pinned_volume(values: Dict[str, Any], volumes: List[NetworkVolume]) -> Optional[NetworkVolume]:
        chosen = values.get("network_volume")
        if not chosen or chosen in (NETWORK_VOLUME_CREATE, NETWORK_VOLUME_NONE):
            return None
        return next((v for v in volumes if v.id == chosen), None)

    async def _gpu_specs(
        self, api_key: str, live_data_centers: List[LiveDataCenter]
    ) -> Dict[Tuple[str, Optional[str]], GpuSpec]:
        try:
            return await catalog_client.get_gpu_specs(api_key, [dc.id for dc in live_data_centers])
        except RunPodCatalogError as exc:
            logger.warning("RunPod pod RAM/vCPU listing unavailable: %s", exc)
            return {}

    def _gpu_type_field(
        self,
        settings: RunPodSettings,
        values: Dict[str, Any],
        live_data_centers: List[LiveDataCenter],
        volumes: List[NetworkVolume],
        specs: Dict[Tuple[str, Optional[str]], GpuSpec],
    ) -> ComputeFieldDescriptorV1:
        pinned_volume = self._pinned_volume(values, volumes)
        scope_id = pinned_volume.data_center_id if pinned_volume is not None else (values.get("data_center_id") or None)
        min_ram = self._requested_minimum(values, "min_ram_per_gpu_gb", settings.min_ram_per_gpu_gb)
        min_vcpu = self._requested_minimum(values, "min_vcpu_per_gpu", settings.min_vcpu_per_gpu)

        scoped_data_centers = live_data_centers
        if scope_id:
            scoped_data_centers = [dc for dc in live_data_centers if dc.id == scope_id]

        by_gpu: Dict[str, List[GpuAvailability]] = {}
        centers_by_gpu: Dict[str, List[Tuple[str, bool]]] = {}
        for dc in scoped_data_centers:
            for gpu in dc.gpus:
                by_gpu.setdefault(gpu.gpu_type_id, []).append(gpu)
                stocked = (gpu.stock_status or "").strip().lower() not in _OUT_OF_STOCK
                centers_by_gpu.setdefault(gpu.gpu_type_id, []).append((dc.id, stocked))
        unplaced_ids = set()
        if not scope_id:
            for gpu in unplaced_gpus(live_data_centers):
                if gpu.gpu_type_id not in by_gpu:
                    by_gpu[gpu.gpu_type_id] = [gpu]
                    centers_by_gpu[gpu.gpu_type_id] = []
                    unplaced_ids.add(gpu.gpu_type_id)

        def _in_stock(entries: List[GpuAvailability]) -> bool:
            return any((g.stock_status or "").strip().lower() not in _OUT_OF_STOCK for g in entries)

        options = []
        in_stock_ids = set()
        ordered = sorted(by_gpu.items(), key=lambda kv: (not _in_stock(kv[1]), kv[1][0].gpu_type_display_name))
        for gpu_type_id, entries in ordered:
            if _in_stock(entries):
                in_stock_ids.add(gpu_type_id)
            spec = specs.get((gpu_type_id, scope_id)) or specs.get((gpu_type_id, None))
            badges = _gpu_union_badges(entries, spec)
            detail = _gpu_union_detail([] if gpu_type_id in unplaced_ids else entries, scope_id)
            shortfall = _host_shortfall(spec, min_ram, min_vcpu)
            if shortfall:
                badges.append(ComputeFieldBadgeV1(label="May lack hosts", tone="warning"))
                detail = f"{detail} - may not have hosts with {shortfall}"
            prices = [gpu.price_per_hr for gpu in entries if gpu.price_per_hr]
            centers = sorted(centers_by_gpu[gpu_type_id], key=lambda pair: (not pair[1], pair[0]))
            options.append(
                ComputeFieldOptionV1(
                    value=gpu_type_id,
                    label=entries[0].gpu_type_display_name,
                    detail=detail,
                    badges=badges,
                    cells={
                        "gpu": _short_gpu_name(entries[0].gpu_type_display_name),
                        "vram_gb": next((gpu.memory_gb for gpu in entries if gpu.memory_gb), None),
                        "price": min(prices) if prices else None,
                        "stock": _stock_cell(entries),
                        "data_centers": [center for center, _ in centers],
                    },
                    group=_GROUP_IN_STOCK if gpu_type_id in in_stock_ids else _GROUP_OUT_OF_STOCK,
                )
            )

        if settings.gpu_type_id in in_stock_ids:
            default_gpu = settings.gpu_type_id
        else:
            default_gpu = next((o.value for o in options if o.value in in_stock_ids), None)

        if scope_id and options:
            help_text = f"Every GPU offered in {scope_id}, in stock first. Out-of-stock ones can wait for capacity."
        elif scope_id:
            help_text = f"No GPUs are offered in {scope_id}."
        else:
            help_text = "The GPU RunPod starts the pod on."

        return ComputeFieldDescriptorV1(
            key="gpu_type_id",
            label="GPU Type",
            type="select",
            required=True,
            default=default_gpu,
            help_text=help_text,
            depends_on=["network_volume", "data_center_id", "min_ram_per_gpu_gb", "min_vcpu_per_gpu"],
            options=options,
            display="offers",
            columns=list(_GPU_COLUMNS),
            groups=[
                ComputeFieldGroupV1(_GROUP_IN_STOCK, "In stock"),
                ComputeFieldGroupV1(_GROUP_OUT_OF_STOCK, "Out of stock", "Can wait for capacity"),
            ],
        )

    def _data_center_field(
        self,
        values: Dict[str, Any],
        live_data_centers: List[LiveDataCenter],
        volumes: List[NetworkVolume],
    ) -> ComputeFieldDescriptorV1:
        pinned_volume = self._pinned_volume(values, volumes)
        if pinned_volume is not None:
            return ComputeFieldDescriptorV1(
                key="data_center_id",
                label="Data Center",
                type="select",
                required=True,
                default=pinned_volume.data_center_id,
                help_text="Pinned by the selected volume.",
                depends_on=["network_volume"],
                options=[ComputeFieldOptionV1(value=pinned_volume.data_center_id, label=pinned_volume.data_center_id)],
                group="filter",
            )

        scoped = []
        for dc in live_data_centers:
            in_stock = [
                g for g in dc.gpus if (g.stock_status or "").strip().lower() not in _OUT_OF_STOCK
            ]
            if in_stock:
                count = len(in_stock)
                badges = [ComputeFieldBadgeV1(label=f"{count} GPU type{'s' if count != 1 else ''}")]
            elif dc.gpus:
                badges = [ComputeFieldBadgeV1(label="No stock", tone="danger")]
            else:
                continue
            scoped.append(ComputeFieldOptionV1(value=dc.id, label=dc.id, badges=badges))

        return ComputeFieldDescriptorV1(
            key="data_center_id",
            label="Data Center",
            type="select",
            required=False,
            default=None,
            help_text=(
                "Automatic picks the best-stocked data center for the GPU you choose. The network "
                "volume (your models) is created there, and future pods for this backend stay there."
            ),
            depends_on=["network_volume"],
            group="filter",
            options=[
                ComputeFieldOptionV1(
                    value="", label="Automatic", detail="Picks the best-stocked data center for the GPU."
                ),
                *sorted(scoped, key=lambda option: (option.badges[0].label == "No stock", option.value)),
            ],
        )

    def _host_minimum_fields(self, settings: RunPodSettings) -> List[ComputeFieldDescriptorV1]:
        return [
            ComputeFieldDescriptorV1(
                key="min_ram_per_gpu_gb",
                label="Minimum Host RAM per GPU",
                type="number",
                required=False,
                default=settings.min_ram_per_gpu_gb,
                help_text="Only place the pod on hosts with at least this much RAM per GPU. Empty means no filter.",
                min_value=1,
                unit="GB",
                group="advanced",
            ),
            ComputeFieldDescriptorV1(
                key="min_vcpu_per_gpu",
                label="Minimum vCPUs per GPU",
                type="number",
                required=False,
                default=settings.min_vcpu_per_gpu,
                help_text="Only place the pod on hosts with at least this many vCPUs per GPU. Empty means no filter.",
                min_value=1,
                unit="vCPU",
                group="advanced",
            ),
        ]

    def _filter_fields(self, settings: RunPodSettings) -> List[ComputeFieldDescriptorV1]:
        return [
            ComputeFieldDescriptorV1(
                key="allowed_cuda_versions",
                label="Allowed CUDA Versions",
                type="text",
                required=False,
                default=", ".join(settings.allowed_cuda_versions),
                help_text=(
                    "Comma-separated host CUDA versions the pod may be placed on (13.0, 12.9 ... 11.8). "
                    "Leave empty to accept any."
                ),
                group="advanced",
            ),
            ComputeFieldDescriptorV1(
                key="worker_image",
                label="Worker Image",
                type="text",
                required=False,
                default=settings.worker_image or "",
                help_text="Container image the pod runs, including its tag.",
                group="advanced",
            ),
        ]

    @staticmethod
    def _requested_cuda_versions(values: Dict[str, Any], settings: RunPodSettings) -> Tuple[str, ...]:
        raw = values.get("allowed_cuda_versions")
        if raw is None:
            return settings.allowed_cuda_versions
        return parse_cuda_versions(str(raw))

    @staticmethod
    def _requested_minimum(values: Dict[str, Any], key: str, fallback: Optional[int]) -> Optional[int]:
        if key not in values:
            return fallback
        return positive_int(values[key])

    async def values_for_another(self, handle: str, values: Dict[str, Any]) -> Dict[str, Any]:
        if (values.get("network_volume") or NETWORK_VOLUME_CREATE) != NETWORK_VOLUME_CREATE:
            return values
        record = self._resources.get(handle, "network_volume")
        if record is None:
            raise ComputeProvisionerError(
                f"No network volume is recorded for '{handle}', so a second pod cannot share it. "
                "Rent from the form and choose the volume to attach."
            )
        cloned = {key: value for key, value in values.items() if key != "volume_size_gb"}
        cloned["network_volume"] = record.runpod_id
        data_center_id = record.meta.get("data_center_id")
        if data_center_id:
            cloned["data_center_id"] = data_center_id
        return cloned

    async def provision(self, request: ProvisionRequest, report: ProgressReporter) -> ProvisionResult:
        settings = self._require_api_key()

        image_ref = (request.values.get("worker_image") or "").strip() or settings.worker_image
        if not image_ref:
            raise ComputeProvisionerError(
                "No worker image configured - set 'worker_image' in the RunPod "
                "Provider plugin settings"
            )

        gpu_type_id = request.values.get("gpu_type_id") or settings.gpu_type_id
        if not gpu_type_id:
            raise ComputeProvisionerError("'gpu_type_id' is required - choose a GPU")

        network_volume = request.values.get("network_volume") or NETWORK_VOLUME_CREATE

        # A brand-new client only if an explicit existing volume needs
        # verifying up front - the create/none paths never touch RunPod
        # until data_center_id has resolved cleanly.
        client: Optional[RunPodClient] = None
        try:
            await report(ProvisionProgress(STAGE_PREPARING, "Resolving data center and network volume", 5))

            if network_volume == NETWORK_VOLUME_NONE or network_volume.startswith(GLOBAL_VOLUME_PREFIX):
                pinned = None
            elif network_volume == NETWORK_VOLUME_CREATE:
                pinned = self._pinned_data_center(request.profile_name)
            else:
                client = RunPodClient(api_key=settings.api_key)
                existing_volume = await client.get_network_volume(network_volume)
                pinned = existing_volume.data_center_id

            data_center_id = await self._resolve_data_center_id(
                requested=request.values.get("data_center_id") or None,
                gpu_type_id=gpu_type_id,
                pinned=pinned,
                settings=settings,
            )

            profile = ProvisioningProfile(
                name=request.profile_name,
                gpu_type_id=gpu_type_id,
                image_ref=image_ref,
                region=data_center_id,
                volume_size_gb=request.values.get("volume_size_gb") or settings.volume_size_gb,
                worker_port=_WORKER_PORT,
                container_disk_gb=_CONTAINER_DISK_GB,
                container_registry_auth_id=settings.container_registry_auth_id,
                allowed_cuda_versions=self._requested_cuda_versions(request.values, settings),
                min_ram_per_gpu_gb=self._requested_minimum(request.values, "min_ram_per_gpu_gb", settings.min_ram_per_gpu_gb),
                min_vcpu_per_gpu=self._requested_minimum(request.values, "min_vcpu_per_gpu", settings.min_vcpu_per_gpu),
                network_volume=network_volume,
            )

            if client is None:
                client = RunPodClient(api_key=settings.api_key)

            try:
                result = await self._manager(client).provision(profile, report)
            except asyncio.CancelledError:
                try:
                    await self._manager(client).deprovision(request.profile_name, terminate_pod=True)
                except RunPodAPIError as exc:
                    logger.warning(
                        "Cleanup after a cancelled provision failed for '%s': %s", request.profile_name, exc
                    )
                raise
        except RunPodAPIError as exc:
            placement_failed = isinstance(exc, RunPodPlacementError)
            error_type = ComputeCapacityError if _is_no_capacity(str(exc), placement_failed) else ComputeProvisionerError
            raise error_type(_with_capacity_hint(str(exc), placement_failed)) from exc
        finally:
            if client is not None:
                await client.aclose()

        return ProvisionResult(
            handle=request.profile_name,
            base_url=result.base_url,
            worker_token=result.worker_token,
            ready=result.ready,
            resource_ref=result.pod_id,
            price_per_hour=result.price_per_hour,
            stopped_price_per_hour=result.stopped_price_per_hour,
            started_at=result.started_at,
        )

    async def status(self, handle: str) -> ComputeStatus:
        settings = self._require_api_key()
        client = RunPodClient(api_key=settings.api_key)
        try:
            outcome = await self._manager(client).reconcile(handle)
        except RunPodAPIError as exc:
            raise ComputeProvisionerError(str(exc)) from exc
        finally:
            await client.aclose()
        return ComputeStatus(
            state=outcome.state,
            detail=outcome.detail,
            price_per_hour=outcome.price_per_hour,
            started_at=outcome.started_at,
        )

    async def start(self, handle: str, report: ProgressReporter) -> ProvisionResult:
        settings = self._require_api_key()
        client = RunPodClient(api_key=settings.api_key)
        try:
            result = await self._manager(client).start(handle, report)
        except RunPodAPIError as exc:
            raise ComputeProvisionerError(str(exc)) from exc
        finally:
            await client.aclose()
        return ProvisionResult(
            handle=handle,
            base_url=result.base_url,
            worker_token=result.worker_token,
            ready=result.ready,
            resource_ref=result.pod_id,
            price_per_hour=result.price_per_hour,
            stopped_price_per_hour=result.stopped_price_per_hour,
            started_at=result.started_at,
        )

    async def stop(self, handle: str) -> None:
        await self._deprovision(handle, terminate_pod=False)

    async def terminate(self, handle: str) -> None:
        await self._deprovision(handle, terminate_pod=True)

    async def _deprovision(self, handle: str, *, terminate_pod: bool) -> None:
        settings = self._require_api_key()
        client = RunPodClient(api_key=settings.api_key)
        try:
            await self._manager(client).deprovision(handle, terminate_pod=terminate_pod)
        except RunPodAPIError as exc:
            raise ComputeProvisionerError(str(exc)) from exc
        finally:
            await client.aclose()
