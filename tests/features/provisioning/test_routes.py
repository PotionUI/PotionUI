"""Router-level tests for the compute-provisioning admin API: every route is
admin-gated (`Depends(get_current_admin_user)` at the router level, mirroring
`src.features.backends.routes`), and the real router drives the real
`ProvisioningController` -> `operations` path against fake collaborators.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.features.provisioning.contracts import ComputeProvisionerError
from src.features.provisioning.routes import ProvisioningController, build_admin_router
from src.platform.security.current_user import get_current_active_user
from src.platform.security.user import AccountType, User

from src.features.provisioning.operations import ComputeProvisioningJobs

from tests.features.provisioning.test_operations import (
    FakeBackendRegistry,
    FakeHub,
    FakeProvisioner,
    FakeProvisionerRegistry,
    FakeRepository,
    _seed_remote_backend,
)


class _AuthFailingProvisioner(FakeProvisioner):
    """Simulates a provider rejecting credentials while describing its fields
    (e.g. the real RunPod plugin's 401 when its API key is wrong) - the shape
    of failure that used to reach the client as an unhandled 500. A failure
    inside provision() itself lands on the row instead (see test_operations)."""

    async def describe_fields(self, values=None):
        raise ComputeProvisionerError("RunPod API error 401: RunPod API key was rejected")


def _user(account_type):
    return User(
        id="u1", username="u", email="u@example.com",
        password_hash="h", account_type=account_type,
    )


def _make_client(*, provisioner=None, repository=None, backend_registry=None):
    provisioner = provisioner or FakeProvisioner()
    registry = FakeProvisionerRegistry([provisioner])
    repository = repository if repository is not None else FakeRepository()
    backend_registry = backend_registry or FakeBackendRegistry()

    hub = FakeHub()
    jobs = ComputeProvisioningJobs(registry, repository, backend_registry, hub)
    controller = ProvisioningController(registry, repository, backend_registry, jobs, hub)

    class _Container:
        provisioning_controller = controller

    app = FastAPI()
    app.include_router(build_admin_router(_Container()))
    return app, provisioner, repository, backend_registry


GATED = [
    ("get", "/api/admin/provisioning/providers", None),
    ("post", "/api/admin/provisioning/providers/fake/fields", {"values": {}}),
    ("get", "/api/admin/provisioning", None),
    ("get", "/api/admin/provisioning/by-backend/backend-1", None),
    (
        "post", "/api/admin/provisioning",
        {"provider_id": "fake", "backend_id": "remote-1", "values": {"gpu_type_id": "fake-gpu"}},
    ),
    ("get", "/api/admin/provisioning/row-1", None),
    ("post", "/api/admin/provisioning/row-1/stop", None),
    ("post", "/api/admin/provisioning/row-1/start", None),
    ("post", "/api/admin/provisioning/row-1/terminate", None),
    ("post", "/api/admin/provisioning/row-1/clone", None),
    ("post", "/api/admin/provisioning/row-1/bid", {"price": 0.5}),
    ("post", "/api/admin/provisioning/rent", {"provider_id": "fake", "values": {"gpu_type_id": "fake-gpu"}}),
    ("get", "/api/admin/provisioning/spend", None),
    ("put", "/api/admin/provisioning/row-1/idle-stop", {"idle_stop_minutes": 5}),
]


@pytest.mark.parametrize("method,path,body", GATED)
def test_every_route_is_denied_for_a_regular_user(method, path, body):
    app, *_ = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.USER)
    client = TestClient(app)

    response = getattr(client, method)(path, json=body) if body is not None else getattr(client, method)(path)

    assert response.status_code == 403


@pytest.mark.parametrize("method,path,body", GATED)
def test_every_route_passes_the_admin_gate(method, path, body):
    """An admin clears the gate - the request may still 200/404 downstream on
    the fakes, but it must never be a 403."""
    app, *_ = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    client = TestClient(app)

    response = getattr(client, method)(path, json=body) if body is not None else getattr(client, method)(path)

    assert response.status_code != 403


def test_provision_returns_a_provisioning_row_at_once_then_the_job_fills_the_backend():
    app, provisioner, repository, backend_registry = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    _seed_remote_backend_sync(backend_registry, backend_id="remote-1", name="RunPod A100")

    # `with` so the app's event loop outlives the request and the background
    # job started inside it can run to completion.
    with TestClient(app) as client:
        response = client.post(
            "/api/admin/provisioning",
            json={"provider_id": "fake", "backend_id": "remote-1", "values": {"gpu_type_id": "fake-gpu"}},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        row_id = body["data"]["id"]
        backend_id = body["data"]["backend_id"]
        assert backend_id == "remote-1"
        assert body["data"]["status"] == "provisioning"
        assert body["data"]["progress"] == []

        deadline = 50
        while backend_registry.backend_config_store.get_backend(backend_id).enabled is False and deadline:
            import time
            time.sleep(0.02)
            deadline -= 1
        assert backend_registry.backend_config_store.get_backend(backend_id).enabled is True

        by_backend_response = client.get(f"/api/admin/provisioning/by-backend/{backend_id}")
        assert by_backend_response.status_code == 200
        assert by_backend_response.json()["data"]["id"] == row_id
        assert by_backend_response.json()["data"]["status"] == "running"
        assert [e["stage"] for e in by_backend_response.json()["data"]["progress"]] == ["preparing", "creating", "ready"]

        refreshed = client.get(f"/api/admin/provisioning/{row_id}")
        assert refreshed.status_code == 200
        assert refreshed.json()["data"]["status_checked_at"] is not None

        stop_response = client.post(f"/api/admin/provisioning/{row_id}/stop")
        assert stop_response.status_code == 200
        assert stop_response.json()["data"]["status"] == "stopped"
        assert backend_registry.backend_config_store.get_backend(backend_id).enabled is False

        terminate_response = client.post(f"/api/admin/provisioning/{row_id}/terminate")
        assert terminate_response.status_code == 200
        surviving_backend = backend_registry.backend_config_store.get_backend(backend_id)
        assert surviving_backend is not None  # the backend row survives termination
        assert surviving_backend.enabled is False
        assert surviving_backend.base_url == ""
        assert repository.get_by_id(row_id) is None


def _wait_until_enabled(backend_registry, backend_id, enabled=True):
    import time

    for _ in range(50):
        if backend_registry.backend_config_store.get_backend(backend_id).enabled is enabled:
            return
        time.sleep(0.02)
    raise AssertionError(f"backend {backend_id} never became enabled={enabled}")


def test_start_a_stopped_row_returns_starting_then_the_job_enables_the_backend():
    app, provisioner, repository, backend_registry = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    _seed_remote_backend_sync(backend_registry, backend_id="remote-1")

    with TestClient(app) as client:
        row_id = client.post(
            "/api/admin/provisioning",
            json={"provider_id": "fake", "backend_id": "remote-1", "values": {"gpu_type_id": "fake-gpu"}},
        ).json()["data"]["id"]
        _wait_until_enabled(backend_registry, "remote-1")
        assert client.post(f"/api/admin/provisioning/{row_id}/stop").json()["data"]["status"] == "stopped"
        assert backend_registry.backend_config_store.get_backend("remote-1").enabled is False

        response = client.post(f"/api/admin/provisioning/{row_id}/start")

        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        assert body["data"]["status"] == "starting"
        assert body["data"]["progress"] == []

        _wait_until_enabled(backend_registry, "remote-1")
        backend = backend_registry.backend_config_store.get_backend("remote-1")
        assert backend.base_url == "https://fake-worker-restarted:8100"
        assert provisioner.started == ["RunPod A100"]

        fresh = client.get(f"/api/admin/provisioning/by-backend/remote-1").json()["data"]
        assert fresh["status"] == "running"
        assert [e["stage"] for e in fresh["progress"]] == ["starting", "waiting_worker", "ready"]


def test_start_a_running_row_is_a_409():
    app, provisioner, repository, backend_registry = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    _seed_remote_backend_sync(backend_registry, backend_id="remote-1")

    with TestClient(app) as client:
        row_id = client.post(
            "/api/admin/provisioning",
            json={"provider_id": "fake", "backend_id": "remote-1", "values": {"gpu_type_id": "fake-gpu"}},
        ).json()["data"]["id"]
        _wait_until_enabled(backend_registry, "remote-1")

        response = client.post(f"/api/admin/provisioning/{row_id}/start")

        assert response.status_code == 409
        assert provisioner.started == []
        assert repository.get_by_id(row_id).status == "running"


def test_start_unknown_row_is_a_clean_error_not_a_500():
    app, *_ = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    client = TestClient(app)

    response = client.post("/api/admin/provisioning/missing/start")

    assert response.status_code == 200
    assert response.json()["success"] is False
    assert response.json()["error"] == "not_found"


def test_provision_unknown_backend_is_a_clean_error_not_a_500():
    app, *_ = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    client = TestClient(app)

    response = client.post(
        "/api/admin/provisioning",
        json={"provider_id": "fake", "backend_id": "does-not-exist", "values": {"gpu_type_id": "fake-gpu"}},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is False
    assert body["error"] == "backend_not_found"


def test_provision_with_illegal_values_is_a_clean_error_not_a_500():
    app, provisioner, repository, backend_registry = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    _seed_remote_backend_sync(backend_registry, backend_id="remote-1")
    client = TestClient(app)

    response = client.post(
        "/api/admin/provisioning",
        json={"provider_id": "fake", "backend_id": "remote-1", "values": {}},
    )

    assert response.status_code == 200
    assert response.json()["success"] is False


def test_provision_provisioner_error_is_a_clean_error_not_a_500():
    app, provisioner, repository, backend_registry = _make_client(provisioner=_AuthFailingProvisioner())
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    _seed_remote_backend_sync(backend_registry, backend_id="remote-1")
    client = TestClient(app)

    response = client.post(
        "/api/admin/provisioning",
        json={"provider_id": "fake", "backend_id": "remote-1", "values": {"gpu_type_id": "fake-gpu"}},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is False
    assert body["error"] == "provision_failed"
    assert "RunPod API key was rejected" in body["message"]


def test_fields_route_delegates_to_the_provisioner():
    app, *_ = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    client = TestClient(app)

    response = client.post("/api/admin/provisioning/providers/fake/fields", json={"values": {}})

    assert response.status_code == 200
    fields = response.json()["data"]["fields"]
    assert fields[0]["key"] == "gpu_type_id"
    assert fields[0]["options"] == [{"value": "fake-gpu", "label": "Fake GPU", "detail": "24 GB VRAM", "badges": []}]
    assert fields[0]["depends_on"] == []


def test_fields_route_passes_values_through_for_dependent_fields():
    app, *_ = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    client = TestClient(app)

    response = client.post(
        "/api/admin/provisioning/providers/fake/fields",
        json={"values": {"gpu_type_id": "fake-gpu"}},
    )

    assert response.status_code == 200
    fields = response.json()["data"]["fields"]
    volume_field = next(f for f in fields if f["key"] == "network_volume_id")
    assert volume_field["depends_on"] == ["gpu_type_id"]
    assert volume_field["options"] == [{"value": "vol-fake-gpu-1", "label": "1x NVMe (fake-gpu)", "detail": None, "badges": []}]


def test_fields_route_unknown_provider_is_a_clean_error_not_a_500():
    app, *_ = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    client = TestClient(app)

    response = client.post("/api/admin/provisioning/providers/missing/fields", json={"values": {}})

    assert response.status_code == 200  # error_api_response, not a raised HTTPException
    assert response.json()["success"] is False


def test_by_backend_route_returns_404_when_no_row_is_linked():
    app, *_ = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    client = TestClient(app)

    response = client.get("/api/admin/provisioning/by-backend/missing-backend")

    assert response.status_code == 404


def _seed_remote_backend_sync(backend_registry, **kwargs):
    """`TestClient` calls are synchronous but `_seed_remote_backend` is async
    (it awaits `BackendRegistry.add_backend`) - run it to completion up front,
    before the client ever makes a request."""
    import asyncio

    asyncio.run(_seed_remote_backend(backend_registry, **kwargs))


def _running_source_client(provisioner=None):
    app, provisioner, repository, backend_registry = _make_client(provisioner=provisioner)
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    _seed_remote_backend_sync(backend_registry, backend_id="remote-1", name="RunPod A100")
    return app, provisioner, repository, backend_registry


def _provision_source(client, backend_registry):
    row_id = client.post(
        "/api/admin/provisioning",
        json={"provider_id": "fake", "backend_id": "remote-1", "values": {"gpu_type_id": "fake-gpu"}},
    ).json()["data"]["id"]
    _wait_until_enabled(backend_registry, "remote-1")
    return row_id


def test_clone_without_a_body_rents_a_new_backend_with_a_derived_name():
    app, provisioner, repository, backend_registry = _running_source_client()

    with TestClient(app) as client:
        source_id = _provision_source(client, backend_registry)

        response = client.post(f"/api/admin/provisioning/{source_id}/clone")

        assert response.status_code == 200
        body = response.json()
        assert body["success"] is True
        data = body["data"]
        assert data["id"] != source_id
        assert data["status"] == "provisioning"
        assert data["backend_id"] != "remote-1"
        assert data["profile_name"] == "RunPod A100 2"
        clone_backend = backend_registry.backend_config_store.get_backend(data["backend_id"])
        assert clone_backend.name == "RunPod A100 2"
        _wait_until_enabled(backend_registry, data["backend_id"])
        assert provisioner.provisioned[-1].values == {"gpu_type_id": "fake-gpu"}


def test_clone_with_a_name_uses_it():
    app, _, _, backend_registry = _running_source_client()

    with TestClient(app) as client:
        source_id = _provision_source(client, backend_registry)

        data = client.post(f"/api/admin/provisioning/{source_id}/clone", json={"name": "Second pod"}).json()["data"]

        assert data["profile_name"] == "Second pod"
        _wait_until_enabled(backend_registry, data["backend_id"])


def test_clone_unknown_row_reports_not_found():
    app, *_ = _running_source_client()

    with TestClient(app) as client:
        body = client.post("/api/admin/provisioning/nope/clone").json()

    assert body["success"] is False
    assert body["error"] == "not_found"


def test_clone_with_a_name_already_in_use_is_reported_and_leaves_no_backend():
    app, _, _, backend_registry = _running_source_client()

    with TestClient(app) as client:
        source_id = _provision_source(client, backend_registry)
        before = len(backend_registry.backend_config_store.get_backends())

        body = client.post(f"/api/admin/provisioning/{source_id}/clone", json={"name": "RunPod A100"}).json()

        assert body["success"] is False
        assert body["error"] == "compute_name_in_use"
        assert len(backend_registry.backend_config_store.get_backends()) == before


def test_clone_of_compute_that_does_not_exist_is_a_409():
    app, _, repository, backend_registry = _running_source_client()

    with TestClient(app) as client:
        source_id = _provision_source(client, backend_registry)
        repository.get_by_id(source_id).status = "missing"

        response = client.post(f"/api/admin/provisioning/{source_id}/clone")

        assert response.status_code == 409
        assert response.json()["detail"]["error"] == "not_cloneable"


def test_clone_provider_failure_is_reported_and_leaves_no_backend():
    class _RejectsCloneProvisioner(FakeProvisioner):
        async def describe_fields(self, values=None):
            if values and values.get("rent_again"):
                raise ComputeProvisionerError("RunPod API error 401: RunPod API key was rejected")
            return await super().describe_fields(values)

    app, _, repository, backend_registry = _running_source_client(_RejectsCloneProvisioner())

    with TestClient(app) as client:
        source_id = _provision_source(client, backend_registry)
        repository.get_by_id(source_id).submitted_values = {"gpu_type_id": "fake-gpu", "rent_again": True}
        before = len(backend_registry.backend_config_store.get_backends())

        body = client.post(f"/api/admin/provisioning/{source_id}/clone").json()

        assert body["success"] is False
        assert body["error"] == "provision_failed"
        assert "rejected" in body["message"]
        assert len(backend_registry.backend_config_store.get_backends()) == before


def _admin_client(provisioner=None):
    app, provisioner, repository, backend_registry = _make_client(provisioner=provisioner)
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    return app, repository, backend_registry


def test_rent_creates_a_backend_and_returns_its_provisioning_row():
    app, repository, backend_registry = _admin_client()

    with TestClient(app) as client:
        response = client.post(
            "/api/admin/provisioning/rent",
            json={"provider_id": "fake", "values": {"gpu_type_id": "fake-gpu"}},
        )

        body = response.json()
        assert response.status_code == 200
        assert body["success"] is True
        data = body["data"]
        assert data["status"] == "provisioning"
        assert data["profile_name"] == "Fake Provider"
        backend = backend_registry.backend_config_store.get_backend(data["backend_id"])
        assert backend is not None
        assert backend.name == "Fake Provider"
        _wait_until_enabled(backend_registry, data["backend_id"])
        assert repository.get_by_id(data["id"]).backend_id == data["backend_id"]


def test_rent_with_a_name_uses_it():
    app, _, backend_registry = _admin_client()

    with TestClient(app) as client:
        data = client.post(
            "/api/admin/provisioning/rent",
            json={"provider_id": "fake", "name": "My pod", "values": {"gpu_type_id": "fake-gpu"}},
        ).json()["data"]

        assert backend_registry.backend_config_store.get_backend(data["backend_id"]).name == "My pod"
        _wait_until_enabled(backend_registry, data["backend_id"])


def test_rent_with_a_taken_name_is_reported_and_creates_no_backend():
    app, _, backend_registry = _admin_client()
    _seed_remote_backend_sync(backend_registry, backend_id="remote-1", name="My pod")

    with TestClient(app) as client:
        body = client.post(
            "/api/admin/provisioning/rent",
            json={"provider_id": "fake", "name": "My pod", "values": {"gpu_type_id": "fake-gpu"}},
        ).json()

        assert body["success"] is False
        assert body["error"] == "compute_name_in_use"
        assert len(backend_registry.backend_config_store.get_backends()) == 1


def test_rent_unknown_provider_is_a_clean_error_not_a_500():
    app, _, backend_registry = _admin_client()

    with TestClient(app) as client:
        response = client.post("/api/admin/provisioning/rent", json={"provider_id": "nope", "values": {}})

        assert response.status_code == 200
        assert response.json()["error"] == "unknown_provider"
        assert backend_registry.backend_config_store.get_backends() == []


def test_rent_illegal_values_are_reported_and_leave_no_backend():
    app, _, backend_registry = _admin_client()

    with TestClient(app) as client:
        body = client.post(
            "/api/admin/provisioning/rent",
            json={"provider_id": "fake", "values": {"gpu_type_id": "not-a-gpu"}},
        ).json()

        assert body["success"] is False
        assert body["error"] == "invalid_values"
        assert backend_registry.backend_config_store.get_backends() == []


def test_rent_provider_failure_is_reported_and_leaves_no_backend():
    app, repository, backend_registry = _admin_client(_AuthFailingProvisioner())

    with TestClient(app) as client:
        body = client.post(
            "/api/admin/provisioning/rent",
            json={"provider_id": "fake", "values": {"gpu_type_id": "fake-gpu"}},
        ).json()

        assert body["success"] is False
        assert body["error"] == "provision_failed"
        assert "rejected" in body["message"]
        assert backend_registry.backend_config_store.get_backends() == []
        assert repository.list_all() == []


def test_rent_path_is_not_swallowed_by_the_row_routes():
    app, _, _ = _admin_client()
    paths = [route.path for route in app.routes if hasattr(route, "methods") and "POST" in route.methods]

    assert paths.index("/api/admin/provisioning/rent") >= 0
    assert "/api/admin/provisioning/{row_id}" not in paths


def test_spend_route_reports_today_and_this_month_and_is_not_swallowed_by_the_row_route():
    app, _, backend_registry = _admin_client()

    with TestClient(app) as client:
        response = client.get("/api/admin/provisioning/spend")

    assert response.status_code == 200
    assert response.json()["data"] == {"today": 1.25, "month": 12.5, "currency": "USD"}


def test_rent_stores_the_idle_stop_override_and_the_row_reports_it():
    app, repository, backend_registry = _admin_client()

    with TestClient(app) as client:
        response = client.post(
            "/api/admin/provisioning/rent",
            json={"provider_id": "fake", "values": {"gpu_type_id": "fake-gpu"}, "idle_stop_minutes": 20},
        )

        data = response.json()["data"]
        assert data["idle_stop_minutes"] == 20
        _wait_until_enabled(backend_registry, data["backend_id"])


def test_rent_rejects_a_negative_idle_stop_override():
    app, _, _ = _admin_client()

    with TestClient(app) as client:
        response = client.post(
            "/api/admin/provisioning/rent",
            json={"provider_id": "fake", "values": {"gpu_type_id": "fake-gpu"}, "idle_stop_minutes": -1},
        )

    assert response.status_code == 422


def test_idle_stop_route_sets_and_clears_the_override():
    app, repository, backend_registry = _admin_client()

    with TestClient(app) as client:
        rented = client.post(
            "/api/admin/provisioning/rent", json={"provider_id": "fake", "values": {"gpu_type_id": "fake-gpu"}},
        ).json()["data"]
        _wait_until_enabled(backend_registry, rented["backend_id"])

        set_response = client.put(
            f"/api/admin/provisioning/{rented['id']}/idle-stop", json={"idle_stop_minutes": 45}
        )
        cleared = client.put(f"/api/admin/provisioning/{rented['id']}/idle-stop", json={"idle_stop_minutes": None})

    assert set_response.json()["data"]["idle_stop_minutes"] == 45
    assert cleared.json()["data"]["idle_stop_minutes"] is None


def test_idle_stop_route_for_an_unknown_row_is_not_found():
    app, _, _ = _admin_client()

    with TestClient(app) as client:
        response = client.put("/api/admin/provisioning/nope/idle-stop", json={"idle_stop_minutes": 5})

    assert response.json()["success"] is False
    assert response.json()["error"] == "not_found"
