from __future__ import annotations

from typing import Any, Dict, List

from .client import NetworkVolume, RunPodClient
from .resources import RunPodResourceManager

NETWORK_VOLUME = "network_volume"
POD = "pod"
MONTHLY_PER_GB = 0.07
MONTHLY_PER_GB_LARGE = 0.05
LARGE_VOLUME_GB = 1000
POD_GONE = "TERMINATED"


class VolumeNotFoundError(Exception):
    pass


class VolumeInUseError(Exception):
    def __init__(self, name: str, used_by: List[Dict[str, str]]):
        users = ", ".join(entry["name"] for entry in used_by)
        super().__init__(f"Volume '{name}' is in use by {users}. Terminate it first.")
        self.used_by = used_by


def monthly_cost(size_gb: int) -> float:
    base = min(size_gb, LARGE_VOLUME_GB) * MONTHLY_PER_GB
    extra = max(size_gb - LARGE_VOLUME_GB, 0) * MONTHLY_PER_GB_LARGE
    return round(base + extra, 2)


class RunPodVolumeManager:
    def __init__(self, client: RunPodClient, resources: RunPodResourceManager) -> None:
        self._client = client
        self._resources = resources

    async def list_volumes(self) -> Dict[str, Any]:
        volumes = await self._client.list_network_volumes()
        users = await self._users()
        rows = [self._row(volume, users.get(volume.id, [])) for volume in volumes]
        return {
            "volumes": rows,
            "total_monthly_cost": round(sum(row["monthly_cost"] for row in rows), 2),
            "unused_count": sum(1 for row in rows if not row["in_use"]),
        }

    async def delete_volume(self, volume_id: str) -> None:
        volumes = await self._client.list_network_volumes()
        volume = next((candidate for candidate in volumes if candidate.id == volume_id), None)
        if volume is None:
            raise VolumeNotFoundError(f"No network volume with id '{volume_id}'")
        used_by = (await self._users()).get(volume_id, [])
        if used_by:
            raise VolumeInUseError(volume.name or volume.id, used_by)
        await self._client.delete_network_volume(volume_id)

    async def _users(self) -> Dict[str, List[Dict[str, str]]]:
        users: Dict[str, List[Dict[str, str]]] = {}
        recorded = set()
        live_profiles = {record.profile_name for record in self._resources.list_by_type(POD)}
        for record in self._resources.list_by_type(NETWORK_VOLUME):
            if record.profile_name not in live_profiles:
                continue
            users.setdefault(record.runpod_id, []).append({"name": record.profile_name, "kind": "backend"})
            recorded.add((record.runpod_id, record.profile_name))
        for pod in await self._client.list_pods():
            if not pod.network_volume_id or pod.desired_status == POD_GONE:
                continue
            if (pod.network_volume_id, pod.name) in recorded:
                continue
            users.setdefault(pod.network_volume_id, []).append({"name": pod.name or pod.id, "kind": "pod"})
        return users

    @staticmethod
    def _row(volume: NetworkVolume, used_by: List[Dict[str, str]]) -> Dict[str, Any]:
        return {
            "id": volume.id,
            "name": volume.name,
            "size_gb": volume.size_gb,
            "data_center_id": volume.data_center_id,
            "monthly_cost": monthly_cost(volume.size_gb),
            "in_use": bool(used_by),
            "used_by": used_by,
        }
