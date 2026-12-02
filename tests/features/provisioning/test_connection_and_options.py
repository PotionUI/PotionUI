import pytest
from fastapi.testclient import TestClient

from src.features.provisioning.contracts import (
    ComputeFieldBadgeV1,
    ComputeFieldOptionV1,
    ComputeProvisionerError,
    ConnectionTestResult,
)
from src.platform.security.current_user import get_current_active_user
from src.platform.security.user import AccountType

from tests.features.provisioning.test_operations import FakeProvisioner
from tests.features.provisioning.test_routes import _make_client, _user


class _TestableProvisioner(FakeProvisioner):
    supports_connection_test = True

    def __init__(self, result=None, error=None):
        super().__init__()
        self._result = result
        self._error = error

    async def test_connection(self):
        if self._error:
            raise self._error
        return self._result

    async def setting_options(self, name):
        if self._error:
            raise self._error
        if name == "gpu_type_id":
            return [ComputeFieldOptionV1(
                value="gpu-a", label="GPU A", detail="24 GB",
                badges=[ComputeFieldBadgeV1(label="In stock", tone="success")],
            )]
        return []


def _admin(app):
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    return TestClient(app)


def test_connection_test_returns_the_providers_result():
    app, *_ = _make_client(provisioner=_TestableProvisioner(
        result=ConnectionTestResult(ok=True, summary="Balance $12.50, 2 running")
    ))

    response = _admin(app).post("/api/admin/provisioning/providers/fake/test-connection")

    assert response.status_code == 200
    assert response.json()["data"] == {"ok": True, "summary": "Balance $12.50, 2 running"}


def test_connection_test_failure_message_is_returned_not_raised():
    app, *_ = _make_client(provisioner=_TestableProvisioner(
        error=ComputeProvisionerError("RunPod API key was rejected")
    ))

    response = _admin(app).post("/api/admin/provisioning/providers/fake/test-connection")

    assert response.status_code == 200
    assert response.json()["data"] == {"ok": False, "summary": "RunPod API key was rejected"}


def test_connection_test_on_a_provider_without_support_is_a_conflict():
    app, *_ = _make_client()

    response = _admin(app).post("/api/admin/provisioning/providers/fake/test-connection")

    assert response.status_code == 409
    assert "does not support testing" in response.text


def test_connection_test_on_an_unknown_provider_is_an_error():
    app, *_ = _make_client()

    response = _admin(app).post("/api/admin/provisioning/providers/nope/test-connection")

    assert response.json()["success"] is False
    assert response.json()["error"] == "unknown_provider"


def test_setting_options_are_serialised():
    app, *_ = _make_client(provisioner=_TestableProvisioner())

    response = _admin(app).get("/api/admin/provisioning/providers/fake/settings/gpu_type_id/options")

    assert response.status_code == 200
    assert response.json()["data"]["options"] == [{
        "value": "gpu-a", "label": "GPU A", "detail": "24 GB",
        "badges": [{"label": "In stock", "tone": "success"}],
    }]


def test_setting_options_default_to_empty_for_a_provider_that_offers_none():
    app, *_ = _make_client()

    response = _admin(app).get("/api/admin/provisioning/providers/fake/settings/gpu_type_id/options")

    assert response.json()["data"]["options"] == []


def test_setting_options_report_a_provider_failure():
    app, *_ = _make_client(provisioner=_TestableProvisioner(error=ComputeProvisionerError("catalog down")))

    response = _admin(app).get("/api/admin/provisioning/providers/fake/settings/gpu_type_id/options")

    assert response.json()["success"] is False
    assert response.json()["error"] == "provider_unavailable"


@pytest.mark.parametrize("method,path", [
    ("post", "/api/admin/provisioning/providers/fake/test-connection"),
    ("get", "/api/admin/provisioning/providers/fake/settings/gpu_type_id/options"),
])
def test_routes_are_denied_for_a_regular_user(method, path):
    app, *_ = _make_client()
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.USER)

    assert getattr(TestClient(app), method)(path).status_code == 403
