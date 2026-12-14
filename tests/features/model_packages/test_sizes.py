from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.features.model_packages.manager import ModelPackageManager
from src.features.model_packages.records import ModelPackage
from src.features.model_packages.routes import ModelPackageController, build_admin_router
from src.features.model_packages.sizes import PackageSizeManager
from src.features.recipes.mode_slots import DerivedMode, DerivedSlot, ModeSlotPlan
from src.features.recipes.schema import RecipeArtifact, RecipeArtifactVariant, RecipeVariantRule
from src.platform.security.current_user import get_current_active_user
from src.platform.security.user import AccountType, User

GB = 1_000_000_000


def _artifact(filename="big.safetensors"):
    return RecipeArtifact(
        id="unet",
        kind="model",
        model_type="checkpoint",
        filename=filename,
        variants=(
            RecipeArtifactVariant(
                id="full", label="Full", precision="bf16", filename="big.safetensors", size_bytes=24 * GB,
                recommended_for=(RecipeVariantRule(min_vram_gb=40),), default=True,
            ),
            RecipeArtifactVariant(
                id="lite", label="Lite", precision="fp8", filename="lite.safetensors", size_bytes=12 * GB,
                recommended_for=(RecipeVariantRule(min_vram_gb=16),),
            ),
        ),
    )


def _slot(slot_id, artifact, manual=False):
    return DerivedSlot(
        id=slot_id, label=slot_id, model_type="checkpoint", fields={}, required_in=("txt2img",),
        extra_in=(), used_by=("txt2img",), artifact=None if manual else artifact,
    )


class FakePlanner:
    def __init__(self):
        vae = RecipeArtifact(
            id="vae", kind="model", model_type="vae", filename="vae.safetensors", size_bytes=GB,
            variants=(RecipeArtifactVariant(id="v", label="", precision="", filename="vae.safetensors", size_bytes=GB, default=True),),
        )
        slots = {"unet": _slot("unet", _artifact()), "vae": _slot("vae", vae), "own": _slot("own", None, manual=True)}
        modes = {
            "txt2img": DerivedMode("txt2img", "Text", None, ("unet", "vae", "own"), ()),
            "img2img": DerivedMode("img2img", "Image", None, ("unet",), ()),
        }
        self.plans = {"flux/dev": ModeSlotPlan("flux/dev", "Flux", "native", modes, slots)}

    def slot_plan(self, preset_id, modes=None):
        return self.plans.get(preset_id)


class FakeModels:
    def __init__(self, **sizes):
        self.sizes = sizes

    def get_by_id(self, model_id, include_providers=True, include_tags=True):
        if model_id not in self.sizes:
            return None
        return SimpleNamespace(id=model_id, filename=f"{model_id}.safetensors", model_type="lora", file_size=self.sizes[model_id])


class FakeHead:
    def __init__(self, headers, status=200):
        self.headers = headers
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeSession:
    def __init__(self, responses, calls):
        self.responses = responses
        self.calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def head(self, url, allow_redirects=True):
        self.calls.append(url)
        outcome = self.responses[url]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _manager(responses=None, used_by=None, clock=None, **model_sizes):
    calls = []
    manager = PackageSizeManager(
        FakePlanner(),
        FakeModels(**model_sizes),
        used_by or (lambda package_id: []),
        session_factory=lambda: FakeSession(responses or {}, calls),
        **({"clock": clock} if clock else {}),
    )
    return manager, calls


def _package(*items, package_id="pkg-1"):
    return ModelPackage(id=package_id, name="Starter", items=list(items))


async def _sizes(manager, package):
    return (await manager.sizes([package]))[package.id]


@pytest.mark.asyncio
async def test_library_model_uses_its_known_size():
    manager, _ = _manager(lora=2 * GB)

    result = await _sizes(manager, _package({"kind": "model", "model_id": "lora"}))

    assert result["item_sizes"][0]["size_bytes"] == 2 * GB
    assert result["size_bytes"] == 2 * GB
    assert result["complete"] is True


@pytest.mark.asyncio
async def test_library_model_without_a_size_is_incomplete():
    manager, _ = _manager(lora=None)

    result = await _sizes(manager, _package({"kind": "model", "model_id": "lora"}))

    assert result["item_sizes"][0]["size_bytes"] is None
    assert result["complete"] is False


@pytest.mark.asyncio
async def test_mode_files_follow_the_gpu_class_and_skip_manual_slots():
    manager, _ = _manager()

    result = await _sizes(manager, _package({"kind": "mode", "preset_id": "flux/dev", "modes": ["txt2img", "img2img"]}))

    assert result["by_gpu"]["24"]["size_bytes"] == 12 * GB + GB
    assert result["by_gpu"]["48"]["size_bytes"] == 24 * GB + GB
    assert result["size_bytes"] == 25 * GB
    assert result["item_sizes"][0]["by_gpu"] == {"24": 13 * GB, "48": 25 * GB}
    assert result["files"] == 2


@pytest.mark.asyncio
async def test_unknown_preset_contributes_nothing():
    manager, _ = _manager()

    result = await _sizes(manager, _package({"kind": "mode", "preset_id": "ghost", "modes": ["txt2img"]}))

    assert result["size_bytes"] is None
    assert result["item_sizes"][0]["files"] == 0


@pytest.mark.asyncio
async def test_link_size_comes_from_a_head_and_is_cached():
    url = "https://files.example/a/vae.safetensors"
    manager, calls = _manager({url: FakeHead({"Content-Length": str(335_000_000)})})
    package = _package({"kind": "link", "url": url, "model_type": "vae"})

    first = await _sizes(manager, package)
    second = await _sizes(manager, package)

    assert first["item_sizes"][0]["size_bytes"] == 335_000_000
    assert second["item_sizes"][0]["size_bytes"] == 335_000_000
    assert calls == [url]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [
    RuntimeError("boom"),
    FakeHead({}, status=404),
    FakeHead({}),
])
async def test_link_that_cannot_be_sized_is_unknown(outcome):
    url = "https://files.example/a/vae.safetensors"
    manager, _ = _manager({url: outcome})

    result = await _sizes(manager, _package({"kind": "link", "url": url, "model_type": "vae"}))

    assert result["item_sizes"][0]["size_bytes"] is None
    assert result["complete"] is False


@pytest.mark.asyncio
async def test_failed_link_lookup_is_retried_after_its_short_expiry():
    url = "https://files.example/a/vae.safetensors"
    now = [0.0]
    responses = {url: FakeHead({}, status=500)}
    manager, calls = _manager(responses, clock=lambda: now[0])
    package = _package({"kind": "link", "url": url, "model_type": "vae"})

    await _sizes(manager, package)
    await _sizes(manager, package)
    now[0] = 120.0
    responses[url] = FakeHead({"Content-Length": "5"})
    recovered = await _sizes(manager, package)

    assert calls == [url, url]
    assert recovered["item_sizes"][0]["size_bytes"] == 5


@pytest.mark.asyncio
async def test_the_same_file_in_two_items_is_counted_once():
    manager, _ = _manager()
    package = _package(
        {"kind": "mode", "preset_id": "flux/dev", "modes": ["txt2img"]},
        {"kind": "mode", "preset_id": "flux/dev", "modes": ["img2img"]},
    )

    result = await _sizes(manager, package)

    assert result["by_gpu"]["48"]["size_bytes"] == 25 * GB


def _client(manager):
    packages = {"pkg-1": _package({"kind": "model", "model_id": "lora"})}

    class Repository:
        def list_all(self):
            return list(packages.values())

        def get_by_id(self, package_id):
            return packages.get(package_id)

    package_manager = ModelPackageManager(Repository(), FakePlanner(), FakeModels(lora=GB))

    class _Container:
        model_package_controller = ModelPackageController(package_manager, manager)

    app = FastAPI()
    app.include_router(build_admin_router(_Container()))
    app.dependency_overrides[get_current_active_user] = lambda: User(
        id="u1", username="u", email="u@example.com", password_hash="h", account_type=AccountType.ADMIN,
    )
    return TestClient(app)


def test_list_route_adds_sizes_next_to_each_package():
    manager, _ = _manager(lora=GB)

    body = _client(manager).get("/api/admin/model-packages").json()["data"]["packages"][0]

    assert body["name"] == "Starter"
    assert body["size_bytes"] == GB
    assert body["items"] == [{"kind": "model", "model_id": "lora"}]
    assert body["item_sizes"][0]["size_bytes"] == GB


def test_summary_route_returns_sizes_and_the_rentals_using_the_package():
    rentals = [{"id": "r1", "backend_id": "b1", "profile_name": "pod", "status": "running"}]
    manager, _ = _manager(used_by=lambda package_id: rentals if package_id == "pkg-1" else [], lora=GB)

    response = _client(manager).get("/api/admin/model-packages/pkg-1/summary")

    data = response.json()["data"]
    assert response.status_code == 200
    assert data["size_bytes"] == GB
    assert data["used_by"] == rentals
    assert data["item_sizes"][0]["size_bytes"] == GB


def test_summary_route_is_404_for_an_unknown_package():
    manager, _ = _manager()

    assert _client(manager).get("/api/admin/model-packages/ghost/summary").status_code == 404


def test_summary_route_is_denied_for_a_regular_user():
    manager, _ = _manager()
    client = _client(manager)
    client.app.dependency_overrides[get_current_active_user] = lambda: User(
        id="u2", username="u", email="u@example.com", password_hash="h", account_type=AccountType.USER,
    )

    assert client.get("/api/admin/model-packages/pkg-1/summary").status_code == 403
