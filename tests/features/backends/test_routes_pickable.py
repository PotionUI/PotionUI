from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.features.backends.routes import build_router
from src.features.generation.backend_pin import PIN_ALLOWED_IDS_SETTING, PIN_USERS_SETTING, BackendPinPolicy
from src.platform.security.current_user import get_current_active_user
from src.platform.security.user import AccountType, User

CONFIGS = [
    SimpleNamespace(id="b1", name="Main GPU", engine="native", enabled=True, host="10.0.0.9", url="http://10.0.0.9:8188"),
    SimpleNamespace(id="b2", name="Spare GPU", engine="native", enabled=True, host="10.0.0.10", url="http://10.0.0.10"),
    SimpleNamespace(id="b3", name="Retired", engine="native", enabled=False, host="10.0.0.11", url="http://10.0.0.11"),
]


class _Settings:
    def __init__(self, users, allowed):
        self.values = {PIN_USERS_SETTING: users, PIN_ALLOWED_IDS_SETTING: allowed}

    def get_setting(self, key, default=None, user_id=None):
        return self.values.get(key, default)


def _client(account_type, users=False, allowed=None):
    store = Mock()
    store.get_backends.return_value = list(CONFIGS)
    store.get_default_backend_ids.return_value = {}
    store.get_backend.return_value = None
    registry = Mock()
    registry.backend_config_store = store
    registry.refresh_backends = AsyncMock()
    policy = BackendPinPolicy(_Settings(users, allowed or []), registry)
    container = SimpleNamespace(
        settings=Mock(),
        backend_registry=registry,
        model_lifecycle=Mock(),
        model_index_manager=Mock(),
        backend_pins=policy,
    )
    app = FastAPI()
    app.include_router(build_router(container))
    user = User(id="u1", username="u", email="u@example.com", password_hash="h", account_type=account_type)

    async def _fake_user():
        return user

    app.dependency_overrides[get_current_active_user] = _fake_user
    return TestClient(app)


def _data(response):
    assert response.status_code == 200
    return response.json()["data"]


def test_the_route_is_not_swallowed_by_the_backend_id_route():
    response = _client(AccountType.ADMIN).get("/api/backends/pickable")

    assert response.status_code == 200
    assert set(_data(response)) == {"allowed", "backends"}


def test_an_admin_sees_every_enabled_backend():
    data = _data(_client(AccountType.ADMIN).get("/api/backends/pickable"))

    assert data["allowed"] is True
    assert [b["id"] for b in data["backends"]] == ["b1", "b2"]


def test_a_regular_user_is_not_allowed_by_default_and_sees_nothing():
    data = _data(_client(AccountType.USER).get("/api/backends/pickable"))

    assert data == {"allowed": False, "backends": []}


def test_a_regular_user_sees_every_enabled_backend_once_granted():
    data = _data(_client(AccountType.USER, users=True).get("/api/backends/pickable"))

    assert data["allowed"] is True
    assert [b["id"] for b in data["backends"]] == ["b1", "b2"]


def test_a_regular_user_sees_only_the_allow_listed_backends():
    data = _data(_client(AccountType.USER, users=True, allowed=["b2"]).get("/api/backends/pickable"))

    assert [b["id"] for b in data["backends"]] == ["b2"]


def test_the_listing_exposes_only_id_name_and_engine():
    response = _client(AccountType.USER, users=True).get("/api/backends/pickable")

    assert all(set(b) == {"id", "name", "engine"} for b in _data(response)["backends"])
    assert "10.0.0" not in response.text
    assert "http://" not in response.text
