from __future__ import annotations

import logging
from typing import List, Optional

import httpx

from src.plugin_api.compute import (
    ComputeFieldBadgeV1,
    ComputeFieldOptionV1,
    ComputeProvisionerError,
    ConnectionTestResult,
)

from . import catalog_client
from .catalog_client import RunPodCatalogError, unplaced_gpus
from .client import RunPodAPIError, RunPodAuthError, RunPodClient, RunPodNotFoundError
from .gpu_catalog import STATIC_GPU_CATALOG

logger = logging.getLogger(__name__)


async def _balance_text(client: RunPodClient) -> Optional[str]:
    try:
        body = await client.get_balance()
    except (RunPodAuthError, RunPodNotFoundError):
        return None
    body = body if isinstance(body, dict) else {}
    if str(body.get("billingMode") or "").upper() == "POSTPAID":
        return "invoiced"
    amount = body.get("balanceAmount")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        return None
    return f"balance ${float(amount):,.2f}"


async def connection_summary(
    api_key: Optional[str],
    *,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> ConnectionTestResult:
    if not api_key:
        raise ComputeProvisionerError("RunPod API key is not configured")
    client = RunPodClient(api_key=api_key, transport=transport)
    try:
        pods = await client.list_pods()
        balance = await _balance_text(client)
    except RunPodAuthError as exc:
        raise ComputeProvisionerError(str(exc)) from exc
    except RunPodAPIError as exc:
        raise ComputeProvisionerError(f"RunPod could not be reached: {exc}") from exc
    finally:
        await client.aclose()

    running = [pod for pod in pods if pod.desired_status == "RUNNING"]
    parts = ["Connected"]
    if balance is not None:
        parts.append(balance)
    parts.append(f"{len(running)} running" if running else "nothing running")
    return ConnectionTestResult(ok=True, summary=" · ".join(parts))


def _gpu_label(gpu_id: str) -> str:
    return gpu_id.replace("NVIDIA ", "").replace("GeForce ", "")


async def gpu_options(api_key: Optional[str]) -> List[ComputeFieldOptionV1]:
    if api_key:
        try:
            data_centers = await catalog_client.get_catalog(api_key)
        except RunPodCatalogError as exc:
            logger.info("RunPod catalog unavailable for the GPU setting: %s", exc)
        else:
            return _live_gpu_options(data_centers)
    return [
        ComputeFieldOptionV1(
            value=gpu.id,
            label=_gpu_label(gpu.id),
            detail=f"{gpu.memory_gb} GB" if gpu.memory_gb else None,
        )
        for gpu in STATIC_GPU_CATALOG
    ]


def _live_gpu_options(data_centers) -> List[ComputeFieldOptionV1]:
    best = {}
    for gpu in unplaced_gpus(data_centers):
        best[gpu.gpu_type_id] = (gpu, False)
    for data_center in data_centers:
        for gpu in data_center.gpus:
            in_stock = (gpu.stock_status or "").lower() not in ("", "none")
            known = best.get(gpu.gpu_type_id)
            if known is None or (in_stock and not known[1]):
                best[gpu.gpu_type_id] = (gpu, in_stock)
    options = []
    for gpu, in_stock in sorted(best.values(), key=lambda item: (not item[1], item[0].gpu_type_display_name)):
        detail = f"{gpu.memory_gb} GB" if gpu.memory_gb else None
        options.append(ComputeFieldOptionV1(
            value=gpu.gpu_type_id,
            label=gpu.gpu_type_display_name,
            detail=detail,
            badges=[ComputeFieldBadgeV1("In stock", "success")] if in_stock else [],
        ))
    return options


async def data_center_options(api_key: Optional[str]) -> List[ComputeFieldOptionV1]:
    if not api_key:
        return []
    try:
        data_centers = await catalog_client.get_catalog(api_key)
    except RunPodCatalogError as exc:
        raise ComputeProvisionerError(f"RunPod's catalog is unreachable: {exc}") from exc
    options = []
    for data_center in sorted(data_centers, key=lambda item: item.id):
        stocked = sum(1 for gpu in data_center.gpus if (gpu.stock_status or "").lower() not in ("", "none"))
        options.append(ComputeFieldOptionV1(
            value=data_center.id,
            label=data_center.id,
            detail=f"{data_center.name} · {stocked} GPU types in stock",
        ))
    return options
