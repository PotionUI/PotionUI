from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx

from src.plugin_api.providers import client_ssl_context

from .client import DEFAULT_BASE_URL, _error_message

logger = logging.getLogger(__name__)

DEFAULT_CATALOG_URL = f"{DEFAULT_BASE_URL}/catalog/gpus"
DEFAULT_GRAPHQL_URL = "https://api.runpod.io/graphql"
DEFAULT_TIMEOUT_SECONDS = 30.0

#: Cloudflare 403s the default python-httpx User-Agent before auth runs.
USER_AGENT = "PotionUI (+https://github.com/PotionUI/PotionUI)"

CACHE_TTL_SECONDS = 60.0

MAX_CATALOG_PAGES = 20
CATALOG_PAGE_SIZE = 100

_PARAMS = {"include": "AVAILABILITY", "product": "POD", "cloud": "SECURE"}


class RunPodCatalogError(Exception):
    pass


@dataclass(frozen=True)
class GpuAvailability:
    gpu_type_id: str
    gpu_type_display_name: str
    stock_status: Optional[str]
    memory_gb: Optional[int]
    price_per_hr: Optional[float] = None


@dataclass(frozen=True)
class GpuSpec:
    ram_gb: Optional[int]
    vcpu: Optional[int]


@dataclass(frozen=True)
class DataCenter:
    id: str
    name: str
    location: Optional[str]
    gpus: List[GpuAvailability]


class DataCenterList(List[DataCenter]):
    def __init__(self, data_centers=(), unplaced: Optional[List[GpuAvailability]] = None) -> None:
        super().__init__(data_centers)
        self.unplaced: List[GpuAvailability] = list(unplaced or [])


def unplaced_gpus(data_centers: List[DataCenter]) -> List[GpuAvailability]:
    return list(getattr(data_centers, "unplaced", ()))


def _secure_price(gpu: Dict[str, Any]) -> Optional[float]:
    price = (gpu.get("price") or {}).get("secure")
    if isinstance(price, bool) or not isinstance(price, (int, float)) or price <= 0:
        return None
    return float(price)


async def fetch_catalog(
    api_key: str,
    *,
    url: str = DEFAULT_CATALOG_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    transport: Optional[httpx.BaseTransport] = None,
) -> DataCenterList:
    raw_gpus: List[Dict[str, Any]] = []
    cursor: Optional[str] = None
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport, verify=client_ssl_context()) as http:
            for _ in range(MAX_CATALOG_PAGES):
                params = {**_PARAMS, "limit": str(CATALOG_PAGE_SIZE)}
                if cursor:
                    params["cursor"] = cursor
                response = await http.get(
                    url,
                    params=params,
                    headers={"Authorization": f"Bearer {api_key}", "User-Agent": USER_AGENT},
                )
                if response.status_code >= 400:
                    raise RunPodCatalogError(
                        f"catalog HTTP error {response.status_code}: {_error_message(response)}"
                    )
                try:
                    body = response.json() or {}
                except ValueError as exc:
                    raise RunPodCatalogError("catalog returned a non-JSON body") from exc
                raw_gpus.extend(body.get("gpus") or [])
                pagination = body.get("pagination") or {}
                cursor = pagination.get("nextCursor")
                if not (pagination.get("hasNextPage") and cursor):
                    break
    except httpx.HTTPError as exc:
        raise RunPodCatalogError(f"connection error: {exc}") from exc

    by_data_center: Dict[str, Dict[str, Any]] = {}
    unplaced: List[GpuAvailability] = []
    for gpu in raw_gpus:
        gpu_id = gpu.get("id")
        if not gpu_id:
            continue
        placements = [dc for dc in gpu.get("dataCenters") or [] if dc.get("id")]
        if not placements:
            if gpu.get("secure") is False or (gpu.get("maxCount") or {}).get("secure") == 0:
                continue
            unplaced.append(
                GpuAvailability(
                    gpu_type_id=gpu_id,
                    gpu_type_display_name=gpu.get("name") or gpu_id,
                    stock_status="None",
                    memory_gb=gpu.get("memory"),
                    price_per_hr=_secure_price(gpu),
                )
            )
        for dc in placements:
            entry = by_data_center.setdefault(dc["id"], {"name": dc.get("name") or dc["id"], "gpus": []})
            entry["gpus"].append(
                GpuAvailability(
                    gpu_type_id=gpu_id,
                    gpu_type_display_name=gpu.get("name") or gpu_id,
                    stock_status=(dc.get("availability") or "").title() or None,
                    memory_gb=gpu.get("memory"),
                    price_per_hr=_secure_price(gpu),
                )
            )

    if not by_data_center and not unplaced:
        raise RunPodCatalogError(
            "the catalog listed no data centers with GPU availability - the API key was "
            "not accepted by the catalog endpoint or the account has no visibility"
        )

    return DataCenterList(
        [
            DataCenter(id=dc_id, name=entry["name"], location=None, gpus=entry["gpus"])
            for dc_id, entry in by_data_center.items()
        ],
        unplaced,
    )


@dataclass
class _CacheEntry:
    fetched_at: float
    data_centers: List[DataCenter]


#: Keyed by api_key so an admin rotating the key never serves a stale
#: catalog fetched under the old one. `_clock` is swappable so tests can
#: control expiry without sleeping.
_cache: Dict[str, _CacheEntry] = {}
_clock = time.monotonic


def reset_cache() -> None:
    """Test-only: drop every cached entry."""
    _cache.clear()
    _spec_cache.clear()


async def get_catalog(
    api_key: str,
    *,
    url: str = DEFAULT_CATALOG_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    transport: Optional[httpx.BaseTransport] = None,
) -> List[DataCenter]:
    """`fetch_catalog`, deduped across calls within `CACHE_TTL_SECONDS`."""
    entry = _cache.get(api_key)
    now = _clock()
    if entry is not None and (now - entry.fetched_at) < CACHE_TTL_SECONDS:
        return entry.data_centers

    data_centers = await fetch_catalog(api_key, url=url, timeout=timeout, transport=transport)
    _cache[api_key] = _CacheEntry(fetched_at=now, data_centers=data_centers)
    return data_centers


def _spec_query(data_center_ids: List[str]) -> str:
    aliases = ["all: lowestPrice(input: {gpuCount: 1, secureCloud: true}) { minMemory minVcpu }"]
    for index, dc_id in enumerate(data_center_ids):
        aliases.append(
            f"dc{index}: lowestPrice(input: {{gpuCount: 1, secureCloud: true, dataCenterId: {json.dumps(dc_id)}}}) "
            "{ minMemory minVcpu }"
        )
    return "query { gpuTypes { id " + " ".join(aliases) + " } }"


def _as_positive_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None
    return int(value)


async def fetch_gpu_specs(
    api_key: str,
    data_center_ids: List[str],
    *,
    url: str = DEFAULT_GRAPHQL_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    transport: Optional[httpx.BaseTransport] = None,
) -> Dict[Tuple[str, Optional[str]], GpuSpec]:
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport, verify=client_ssl_context()) as http:
            response = await http.post(
                url,
                json={"query": _spec_query(data_center_ids)},
                headers={"Authorization": f"Bearer {api_key}", "User-Agent": USER_AGENT},
            )
    except httpx.HTTPError as exc:
        raise RunPodCatalogError(f"connection error: {exc}") from exc

    if response.status_code >= 400:
        raise RunPodCatalogError(f"spec HTTP error {response.status_code}: {_error_message(response)}")

    try:
        body = response.json() or {}
    except ValueError as exc:
        raise RunPodCatalogError("spec query returned a non-JSON body") from exc

    gpu_types = (body.get("data") or {}).get("gpuTypes")
    if not isinstance(gpu_types, list):
        raise RunPodCatalogError("spec query returned no GPU types")

    keys: Dict[str, Optional[str]] = {"all": None}
    keys.update({f"dc{index}": dc_id for index, dc_id in enumerate(data_center_ids)})
    specs: Dict[Tuple[str, Optional[str]], GpuSpec] = {}
    for gpu in gpu_types:
        gpu_id = gpu.get("id") if isinstance(gpu, dict) else None
        if not gpu_id:
            continue
        for alias, dc_id in keys.items():
            entry = gpu.get(alias)
            if not isinstance(entry, dict):
                continue
            ram_gb = _as_positive_int(entry.get("minMemory"))
            vcpu = _as_positive_int(entry.get("minVcpu"))
            if ram_gb or vcpu:
                specs[(gpu_id, dc_id)] = GpuSpec(ram_gb=ram_gb, vcpu=vcpu)
    return specs


@dataclass
class _SpecCacheEntry:
    fetched_at: float
    specs: Dict[Tuple[str, Optional[str]], GpuSpec]


_spec_cache: Dict[str, _SpecCacheEntry] = {}


async def get_gpu_specs(
    api_key: str,
    data_center_ids: List[str],
    *,
    url: str = DEFAULT_GRAPHQL_URL,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    transport: Optional[httpx.BaseTransport] = None,
) -> Dict[Tuple[str, Optional[str]], GpuSpec]:
    entry = _spec_cache.get(api_key)
    now = _clock()
    if entry is not None and (now - entry.fetched_at) < CACHE_TTL_SECONDS:
        return entry.specs
    specs = await fetch_gpu_specs(api_key, data_center_ids, url=url, timeout=timeout, transport=transport)
    _spec_cache[api_key] = _SpecCacheEntry(fetched_at=now, specs=specs)
    return specs
