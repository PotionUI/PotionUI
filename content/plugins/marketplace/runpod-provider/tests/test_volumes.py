from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend.api as api
from backend.client import NetworkVolume, Pod, RunPodAPIError
from backend.resources import ResourceRecord
from backend.volumes import RunPodVolumeManager, VolumeInUseError, VolumeNotFoundError, monthly_cost
from src.plugin_api.identity import AccountType, User, get_current_admin_user


def _pod(pod_id, name, volume_id, status="RUNNING"):
    return Pod(
        id=pod_id, name=name, image="img", desired_status=status, public_ip=None, port_mappings={},
        ports=[], cost_per_hr=None, network_volume_id=volume_id,
    )


class FakeClient:
    def __init__(self, volumes, pods=(), fail=None):
        self.volumes = list(volumes)
        self.pods = list(pods)
        self.deleted = []
        self.closed = False
        self.fail = fail

    async def list_network_volumes(self):
        if self.fail:
            raise self.fail
        return list(self.volumes)

    async def list_pods(self):
        return list(self.pods)

    async def delete_network_volume(self, volume_id):
        self.deleted.append(volume_id)

    async def aclose(self):
        self.closed = True


class FakeResources:
    def __init__(self, records=()):
        self.records = list(records)

    def list_by_type(self, resource_type):
        return [r for r in self.records if r.resource_type == resource_type]


def _record(profile, volume_id):
    return ResourceRecord(id=f"r-{profile}", profile_name=profile, resource_type="network_volume", runpod_id=volume_id)


def _pod_record(profile):
    return ResourceRecord(id=f"p-{profile}", profile_name=profile, resource_type="pod", runpod_id=f"pod-{profile}")


EU = NetworkVolume(id="v-eu", name="models-eu", size_gb=200, data_center_id="EU-RO-1")
US = NetworkVolume(id="v-us", name="models-us", size_gb=100, data_center_id="US-TX-3")
OLD = NetworkVolume(id="v-old", name="old-test", size_gb=50, data_center_id="US-KS-2")


def test_monthly_cost_steps_down_past_a_terabyte():
    assert monthly_cost(200) == 14.0
    assert monthly_cost(1000) == 70.0
    assert monthly_cost(1200) == 80.0


@pytest.mark.asyncio
async def test_listing_marks_volumes_used_by_a_recorded_backend_or_a_mounted_pod():
    client = FakeClient([EU, US, OLD], pods=[_pod("p1", "runpod-4090-eu", "v-eu"), _pod("p2", "stray", "v-us")])
    manager = RunPodVolumeManager(client, FakeResources([_record("runpod-4090-eu", "v-eu"), _pod_record("runpod-4090-eu")]))

    result = await manager.list_volumes()

    by_id = {row["id"]: row for row in result["volumes"]}
    assert by_id["v-eu"]["used_by"] == [{"name": "runpod-4090-eu", "kind": "backend"}]
    assert by_id["v-us"]["used_by"] == [{"name": "stray", "kind": "pod"}]
    assert by_id["v-old"]["in_use"] is False
    assert result["unused_count"] == 1
    assert result["total_monthly_cost"] == 24.5


@pytest.mark.asyncio
async def test_a_volume_kept_after_its_pod_was_terminated_is_unused():
    client = FakeClient([EU])
    manager = RunPodVolumeManager(client, FakeResources([_record("runpod-4090-eu", "v-eu")]))

    result = await manager.list_volumes()

    assert result["volumes"][0]["in_use"] is False
    await manager.delete_volume("v-eu")
    assert client.deleted == ["v-eu"]


@pytest.mark.asyncio
async def test_a_terminated_pod_does_not_hold_its_volume():
    client = FakeClient([EU], pods=[_pod("p1", "gone", "v-eu", status="TERMINATED")])

    result = await RunPodVolumeManager(client, FakeResources()).list_volumes()

    assert result["volumes"][0]["in_use"] is False


@pytest.mark.asyncio
async def test_delete_removes_an_unused_volume():
    client = FakeClient([OLD])

    await RunPodVolumeManager(client, FakeResources()).delete_volume("v-old")

    assert client.deleted == ["v-old"]


@pytest.mark.asyncio
async def test_delete_refuses_a_volume_in_use_and_calls_nothing():
    client = FakeClient([EU], pods=[_pod("p1", "runpod-4090-eu", "v-eu")])
    manager = RunPodVolumeManager(client, FakeResources([_record("runpod-4090-eu", "v-eu"), _pod_record("runpod-4090-eu")]))

    with pytest.raises(VolumeInUseError):
        await manager.delete_volume("v-eu")

    assert client.deleted == []


@pytest.mark.asyncio
async def test_delete_of_an_unknown_volume_is_not_found():
    with pytest.raises(VolumeNotFoundError):
        await RunPodVolumeManager(FakeClient([EU]), FakeResources()).delete_volume("ghost")


@pytest.fixture
def make_client(monkeypatch):
    def build(client, resources=None, api_key="key"):
        monkeypatch.setattr(api, "RunPodClient", lambda api_key: client)
        monkeypatch.setattr(api, "RunPodResourceManager", lambda: resources or FakeResources())
        monkeypatch.setattr(api, "load_settings", lambda: SimpleNamespace(api_key=api_key))
        app = FastAPI()
        app.include_router(api.router)
        app.dependency_overrides[get_current_admin_user] = lambda: User(
            id="a", username="a", email="a@test.com", password_hash="h", account_type=AccountType.ADMIN,
        )
        return TestClient(app)

    return build


def test_volumes_route_lists_rows_with_cost_and_usage(make_client):
    client = FakeClient([EU, OLD])
    http = make_client(client, FakeResources([_record("runpod-4090-eu", "v-eu"), _pod_record("runpod-4090-eu")]))

    body = http.get("/api/plugins/runpod-provider/volumes").json()

    assert [row["id"] for row in body["volumes"]] == ["v-eu", "v-old"]
    assert body["volumes"][0]["monthly_cost"] == 14.0
    assert body["volumes"][0]["used_by"] == [{"name": "runpod-4090-eu", "kind": "backend"}]
    assert body["unused_count"] == 1
    assert client.closed is True


def test_volumes_route_without_a_key_is_a_400(make_client):
    http = make_client(FakeClient([]), api_key=None)

    assert http.get("/api/plugins/runpod-provider/volumes").status_code == 400


def test_volumes_route_maps_runpod_failures_to_502(make_client):
    http = make_client(FakeClient([], fail=RunPodAPIError(500, "down")))

    assert http.get("/api/plugins/runpod-provider/volumes").status_code == 502


def test_delete_route_removes_an_unused_volume(make_client):
    client = FakeClient([OLD])

    response = make_client(client).delete("/api/plugins/runpod-provider/volumes/v-old")

    assert response.status_code == 204
    assert client.deleted == ["v-old"]


def test_delete_route_refuses_a_volume_in_use(make_client):
    client = FakeClient([EU])
    http = make_client(client, FakeResources([_record("runpod-4090-eu", "v-eu"), _pod_record("runpod-4090-eu")]))

    response = http.delete("/api/plugins/runpod-provider/volumes/v-eu")

    assert response.status_code == 409
    assert "runpod-4090-eu" in response.json()["detail"]
    assert client.deleted == []


def test_delete_route_for_an_unknown_volume_is_404(make_client):
    assert make_client(FakeClient([EU])).delete("/api/plugins/runpod-provider/volumes/ghost").status_code == 404
