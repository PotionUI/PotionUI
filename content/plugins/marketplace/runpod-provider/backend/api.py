"""RunPod Provider plugin API: validate an API key before it's saved.

Mounted at `/api/plugins/runpod-provider` by `PluginRouterMounter` from the
`api:` section of `manifest.yml`. Admin-only.

Provisioning (GPU types, provision/status/stop/terminate) goes through
core's `/api/admin/provisioning` routes (`src.features.provisioning.routes`),
which dispatch to `RunpodComputeProvisioner` (`backend/provisioner.py`),
registered via the `compute.register` hook.
"""

from __future__ import annotations

from typing import AsyncIterator, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from src.plugin_api import get_current_admin_user

from .client import RunPodAPIError, RunPodClient
from .resources import RunPodResourceManager
from .settings import load_settings
from .volumes import RunPodVolumeManager, VolumeInUseError, VolumeNotFoundError

router = APIRouter(
    prefix="/api/plugins/runpod-provider",
    tags=["RunPod Provider"],
    dependencies=[Depends(get_current_admin_user)],
)


class ValidateKeyRequest(BaseModel):
    api_key: str


class ValidateKeyResponse(BaseModel):
    valid: bool


@router.post("/validate-key", response_model=ValidateKeyResponse)
async def validate_key(payload: ValidateKeyRequest) -> ValidateKeyResponse:
    client = RunPodClient(api_key=payload.api_key)
    try:
        valid = await client.validate_api_key()
    except RunPodAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        await client.aclose()
    return ValidateKeyResponse(valid=valid)


class VolumeUser(BaseModel):
    name: str
    kind: str


class VolumeRow(BaseModel):
    id: str
    name: str
    size_gb: int
    data_center_id: str
    monthly_cost: float
    in_use: bool
    used_by: List[VolumeUser]


class VolumesResponse(BaseModel):
    volumes: List[VolumeRow]
    total_monthly_cost: float
    unused_count: int


async def _volume_manager() -> AsyncIterator[RunPodVolumeManager]:
    api_key = load_settings().api_key
    if not api_key:
        raise HTTPException(status_code=400, detail="RunPod API key is not configured")
    client = RunPodClient(api_key=api_key)
    try:
        yield RunPodVolumeManager(client, RunPodResourceManager())
    finally:
        await client.aclose()


@router.get("/volumes", response_model=VolumesResponse)
async def list_volumes(manager: RunPodVolumeManager = Depends(_volume_manager)) -> Dict:
    try:
        return await manager.list_volumes()
    except RunPodAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.delete("/volumes/{volume_id}", status_code=204)
async def delete_volume(volume_id: str, manager: RunPodVolumeManager = Depends(_volume_manager)) -> Response:
    try:
        await manager.delete_volume(volume_id)
    except VolumeNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VolumeInUseError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunPodAPIError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(status_code=204)
