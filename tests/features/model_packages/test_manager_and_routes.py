from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.features.model_packages.manager import ModelPackageManager
from src.features.model_packages.records import ModelPackage
from src.features.model_packages.repository import ModelPackageNameTaken
from src.features.model_packages.routes import ModelPackageController, build_admin_router
from src.platform.security.current_user import get_current_active_user
from src.platform.security.user import AccountType, User


class FakeRepository:
    def __init__(self):
        self.rows = {}
        self.counter = 0

    def _taken(self, name, except_id=None):
        return any(p.name.lower() == name.lower() and p.id != except_id for p in self.rows.values())

    def create(self, name, description, items):
        if self._taken(name):
            raise ModelPackageNameTaken(name)
        self.counter += 1
        package = ModelPackage(id=f"pkg-{self.counter}", name=name, description=description, items=items)
        self.rows[package.id] = package
        return package

    def update(self, package_id, name, description, items):
        if package_id not in self.rows:
            return None
        if self._taken(name, package_id):
            raise ModelPackageNameTaken(name)
        self.rows[package_id] = ModelPackage(id=package_id, name=name, description=description, items=items)
        return self.rows[package_id]

    def get_by_id(self, package_id):
        return self.rows.get(package_id)

    def list_all(self):
        return sorted(self.rows.values(), key=lambda p: p.name.lower())

    def delete(self, package_id):
        return self.rows.pop(package_id, None) is not None


class FakePlanner:
    def __init__(self, presets):
        self.presets = presets

    def slot_plan(self, preset_id, modes=None):
        if preset_id not in self.presets:
            return None
        return SimpleNamespace(modes={mode: object() for mode in self.presets[preset_id]})


class FakeModels:
    def __init__(self, ids):
        self.ids = set(ids)

    def get_by_id(self, model_id, include_providers=True, include_tags=True):
        return object() if model_id in self.ids else None


def _client():
    manager = ModelPackageManager(
        FakeRepository(), FakePlanner({"flux/dev": ["txt2img", "img2img"]}), FakeModels({"m-1"})
    )

    class _Container:
        model_package_controller = ModelPackageController(manager)

    app = FastAPI()
    app.include_router(build_admin_router(_Container()))
    return app


def _as(account_type):
    return lambda: User(id="u1", username="u", email="u@example.com", password_hash="h", account_type=account_type)


def _admin_client():
    app = _client()
    app.dependency_overrides[get_current_active_user] = _as(AccountType.ADMIN)
    return TestClient(app)


GOOD = {
    "name": "Flux starter",
    "description": "basics",
    "items": [
        {"kind": "mode", "preset_id": "flux/dev", "modes": ["txt2img"]},
        {"kind": "model", "model_id": "m-1"},
    ],
}


@pytest.mark.parametrize("method,path,body", [
    ("get", "/api/admin/model-packages", None),
    ("post", "/api/admin/model-packages", GOOD),
    ("put", "/api/admin/model-packages/x", GOOD),
    ("delete", "/api/admin/model-packages/x", None),
])
def test_every_route_is_denied_for_a_regular_user(method, path, body):
    app = _client()
    app.dependency_overrides[get_current_active_user] = _as(AccountType.USER)
    client = TestClient(app)

    response = getattr(client, method)(path, json=body) if body is not None else getattr(client, method)(path)

    assert response.status_code == 403


def test_create_list_update_delete_round_trip():
    client = _admin_client()

    created = client.post("/api/admin/model-packages", json=GOOD)
    assert created.status_code == 200
    package = created.json()["data"]
    assert set(package) == {"id", "name", "description", "items", "created_at", "updated_at"}
    assert package["items"] == GOOD["items"]

    listed = client.get("/api/admin/model-packages").json()["data"]
    assert [p["id"] for p in listed["packages"]] == [package["id"]]

    renamed = client.put(f"/api/admin/model-packages/{package['id']}", json={**GOOD, "name": "Renamed", "items": []})
    assert renamed.status_code == 200
    assert renamed.json()["data"]["name"] == "Renamed"
    assert renamed.json()["data"]["items"] == []

    deleted = client.delete(f"/api/admin/model-packages/{package['id']}")
    assert deleted.status_code == 204
    assert client.get("/api/admin/model-packages").json()["data"]["packages"] == []


@pytest.mark.parametrize("item,fragment", [
    ({"kind": "mode", "preset_id": "ghost", "modes": ["txt2img"]}, "Preset 'ghost' does not exist"),
    ({"kind": "mode", "preset_id": "flux/dev", "modes": ["txt2img", "inpaint"]}, "has no mode 'inpaint'"),
    ({"kind": "model", "model_id": "m-9"}, "Model 'm-9' does not exist"),
])
def test_items_that_point_at_nothing_are_rejected_with_a_clear_422(item, fragment):
    client = _admin_client()

    response = client.post("/api/admin/model-packages", json={**GOOD, "items": [item]})

    assert response.status_code == 422
    assert fragment in response.json()["detail"]["message"]


def test_a_malformed_item_is_rejected_by_the_schema():
    client = _admin_client()

    response = client.post("/api/admin/model-packages", json={**GOOD, "items": [{"kind": "mode", "preset_id": "flux/dev"}]})

    assert response.status_code == 422


def test_a_blank_name_and_a_duplicate_name_are_rejected():
    client = _admin_client()
    assert client.post("/api/admin/model-packages", json={**GOOD, "name": "   "}).status_code == 422
    assert client.post("/api/admin/model-packages", json=GOOD).status_code == 200

    duplicate = client.post("/api/admin/model-packages", json=GOOD)

    assert duplicate.status_code == 422
    assert "already exists" in duplicate.json()["detail"]["message"]


def test_missing_packages_are_404_and_repeated_items_are_stored_once():
    client = _admin_client()
    assert client.put("/api/admin/model-packages/nope", json=GOOD).status_code == 404
    assert client.delete("/api/admin/model-packages/nope").status_code == 404

    twice = {**GOOD, "items": [GOOD["items"][0], GOOD["items"][0]]}
    created = client.post("/api/admin/model-packages", json=twice).json()["data"]

    assert created["items"] == [GOOD["items"][0]]


def test_a_legacy_single_mode_item_is_accepted_and_stored_as_modes():
    client = _admin_client()
    legacy = {**GOOD, "items": [{"kind": "mode", "preset_id": "flux/dev", "mode": "txt2img"}]}

    created = client.post("/api/admin/model-packages", json=legacy).json()["data"]

    assert created["items"] == [{"kind": "mode", "preset_id": "flux/dev", "modes": ["txt2img"]}]


def test_two_items_for_one_preset_merge_their_modes_and_repeats_collapse():
    client = _admin_client()
    items = [
        {"kind": "mode", "preset_id": "flux/dev", "modes": ["txt2img", "txt2img"]},
        {"kind": "model", "model_id": "m-1"},
        {"kind": "mode", "preset_id": "flux/dev", "mode": "img2img"},
        {"kind": "mode", "preset_id": "flux/dev", "modes": ["txt2img", "img2img"]},
    ]

    created = client.post("/api/admin/model-packages", json={**GOOD, "items": items}).json()["data"]

    assert created["items"] == [
        {"kind": "mode", "preset_id": "flux/dev", "modes": ["txt2img", "img2img"]},
        {"kind": "model", "model_id": "m-1"},
    ]


def test_a_mode_item_without_any_mode_is_rejected():
    client = _admin_client()

    for item in ({"kind": "mode", "preset_id": "flux/dev", "modes": []}, {"kind": "mode", "preset_id": "flux/dev", "modes": [""]}):
        assert client.post("/api/admin/model-packages", json={**GOOD, "items": [item]}).status_code == 422
