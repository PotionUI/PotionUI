from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi import HTTPException

from src.features.generation.backend_pin import PIN_USERS_SETTING, BackendPinPolicy
from src.features.settings.routes import SettingsController
from src.platform.settings.records import SettingType
from src.platform.security.user import AccountType, User
from src.platform.settings.repository import SettingRepository
from src.platform.settings.settings import Settings

import tests.conftest as ct

_MIGRATIONS = Path("src/platform/database/migrations")


def _load(stem: str, name: str):
    spec = importlib.util.spec_from_file_location(name, _MIGRATIONS / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def seeded_db():
    test_database = ct.TestDatabase()
    with patch("src.platform.database.database.db", test_database):
        _load("001_baseline", f"m001_{id(test_database)}").up()
        _load("113_generation_pinned_backend", f"m113_{id(test_database)}").up()
        yield test_database
    test_database.close()


def _user(account_type):
    return User(id="u1", username="u", email="u@x.com", password_hash="h", account_type=account_type)


def _policy(settings):
    config = SimpleNamespace(id="b1", name="One", engine="native", enabled=True)
    registry = SimpleNamespace(backend_config_store=SimpleNamespace(get_backends=lambda: [config]))
    return BackendPinPolicy(settings, registry)


@pytest.mark.asyncio
async def test_admin_put_updates_system_value_and_policy_sees_it(seeded_db):
    repo = SettingRepository()
    settings = Settings(repo)
    controller = SettingsController(settings, repo, Mock(), Mock())
    admin = _user(AccountType.ADMIN)
    policy = _policy(settings)

    assert policy.pickable(False).allowed is False

    response = await controller.update_settings({PIN_USERS_SETTING: True}, admin)

    assert response.success is True
    row = repo.get_setting_by_key(PIN_USERS_SETTING)
    assert row.type == SettingType.SYSTEM
    assert row.get_typed_value() is True
    assert policy.pickable(False).allowed is True
    assert [b["id"] for b in policy.pickable(False).backends] == ["b1"]

    await controller.update_settings({PIN_USERS_SETTING: False}, admin)
    assert policy.pickable(False).allowed is False


@pytest.mark.asyncio
async def test_non_admin_cannot_flip_it(seeded_db):
    repo = SettingRepository()
    controller = SettingsController(Settings(repo), repo, Mock(), Mock())

    with pytest.raises(HTTPException) as caught:
        await controller.update_settings({PIN_USERS_SETTING: True}, _user(AccountType.USER))

    assert caught.value.status_code == 400
    assert repo.get_setting_by_key(PIN_USERS_SETTING).get_typed_value() is False
