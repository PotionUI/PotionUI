import httpx
import pytest

from backend import account, catalog_client
from backend.catalog_client import DataCenter, GpuAvailability, RunPodCatalogError
from backend.provisioner import RunpodComputeProvisioner
from src.plugin_api.compute import ComputeProvisionerError

class _Setting:
    def __init__(self, key, value):
        self.setting_key = key
        self.setting_value = value


class _Repo:
    def __init__(self, values):
        self._values = values

    def get_plugin_setting(self, plugin_id, key):
        return _Setting(key, self._values[key]) if key in self._values else None

    def get_plugin_settings(self, plugin_id):
        return [_Setting(k, v) for k, v in self._values.items()]


PODS = [
    {"id": "a", "name": "one", "status": "RUNNING", "image": "x"},
    {"id": "b", "name": "two", "status": "EXITED", "image": "x"},
]


def _transport(balance=None, balance_status=200, pods=PODS, pods_status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/billing/balance"):
            return httpx.Response(balance_status, json=balance if balance is not None else {"error": "no"})
        if pods_status != 200:
            return httpx.Response(pods_status, json={"error": "bad key"})
        return httpx.Response(200, json=pods)

    return httpx.MockTransport(handler)


async def test_connection_summary_reports_prepaid_balance_and_running_count():
    transport = _transport(balance={"balanceAmount": 12.5, "billingMode": "PREPAID"})

    result = await account.connection_summary("key", transport=transport)

    assert result.ok is True
    assert result.summary == "Connected · balance $12.50 · 1 running"


async def test_connection_summary_shows_invoiced_for_a_postpaid_account():
    transport = _transport(balance={"balanceAmount": 0, "billingMode": "POSTPAID"}, pods=[])

    result = await account.connection_summary("key", transport=transport)

    assert result.summary == "Connected · invoiced · nothing running"


@pytest.mark.parametrize("status", [403, 404])
async def test_connection_summary_treats_a_missing_balance_as_unavailable_not_failed(status):
    result = await account.connection_summary("key", transport=_transport(balance_status=status, pods=[]))

    assert result.ok is True
    assert result.summary == "Connected · nothing running"


async def test_connection_summary_rejects_a_bad_key_with_the_providers_message():
    with pytest.raises(ComputeProvisionerError, match="rejected"):
        await account.connection_summary("key", transport=_transport(pods_status=401))


async def test_connection_summary_needs_a_key():
    with pytest.raises(ComputeProvisionerError, match="not configured"):
        await account.connection_summary(None)


def _catalog():
    return [
        DataCenter(id="US-TX-3", name="US Texas 3", location=None, gpus=[
            GpuAvailability("NVIDIA GeForce RTX 4090", "RTX 4090", "High", 24),
            GpuAvailability("NVIDIA H100 80GB HBM3", "H100 80GB", "None", 80),
        ]),
        DataCenter(id="EU-RO-1", name="EU Romania 1", location=None, gpus=[
            GpuAvailability("NVIDIA H100 80GB HBM3", "H100 80GB", "None", 80),
        ]),
    ]


async def test_gpu_options_list_in_stock_first_with_a_badge(monkeypatch):
    async def fake_catalog(api_key):
        return _catalog()

    monkeypatch.setattr(catalog_client, "get_catalog", fake_catalog)

    options = await account.gpu_options("key")

    assert [o.value for o in options] == ["NVIDIA GeForce RTX 4090", "NVIDIA H100 80GB HBM3"]
    assert [bool(o.badges) for o in options] == [True, False]


async def test_gpu_options_list_a_gpu_with_no_data_centers_last_without_a_badge(monkeypatch):
    async def fake_catalog(api_key):
        return catalog_client.DataCenterList(
            _catalog(), [GpuAvailability("NVIDIA RTX A4500", "RTX A4500", "None", 20)]
        )

    monkeypatch.setattr(catalog_client, "get_catalog", fake_catalog)

    options = await account.gpu_options("key")

    assert [o.value for o in options] == [
        "NVIDIA GeForce RTX 4090",
        "NVIDIA H100 80GB HBM3",
        "NVIDIA RTX A4500",
    ]
    assert [bool(o.badges) for o in options] == [True, False, False]
    assert options[2].detail == "20 GB"


async def test_gpu_options_fall_back_to_the_static_catalog(monkeypatch):
    async def failing(api_key):
        raise RunPodCatalogError("down")

    monkeypatch.setattr(catalog_client, "get_catalog", failing)

    options = await account.gpu_options("key")

    assert "NVIDIA GeForce RTX 4090" in [o.value for o in options]


async def test_data_center_options_describe_stock(monkeypatch):
    async def fake_catalog(api_key):
        return _catalog()

    monkeypatch.setattr(catalog_client, "get_catalog", fake_catalog)

    options = await account.data_center_options("key")

    assert [o.value for o in options] == ["EU-RO-1", "US-TX-3"]
    assert options[1].detail == "US Texas 3 · 1 GPU types in stock"


async def test_data_center_options_surface_a_catalog_failure(monkeypatch):
    async def failing(api_key):
        raise RunPodCatalogError("down")

    monkeypatch.setattr(catalog_client, "get_catalog", failing)

    with pytest.raises(ComputeProvisionerError, match="unreachable"):
        await account.data_center_options("key")


async def test_provisioner_opts_in_and_routes_setting_options(monkeypatch):
    provisioner = RunpodComputeProvisioner()
    provisioner._plugin_repository = _Repo({"api_key": "key"})
    seen = []

    async def fake_gpu(api_key):
        seen.append(("gpu", api_key))
        return []

    async def fake_dc(api_key):
        seen.append(("dc", api_key))
        return []

    monkeypatch.setattr(account, "gpu_options", fake_gpu)
    monkeypatch.setattr(account, "data_center_options", fake_dc)

    assert provisioner.supports_connection_test is True
    await provisioner.setting_options("gpu_type_id")
    await provisioner.setting_options("region")
    assert await provisioner.setting_options("other") == []
    assert seen == [("gpu", "key"), ("dc", "key")]


def _settings():
    from pathlib import Path

    import yaml

    manifest = Path(__file__).resolve().parents[1] / "manifest.yml"
    parsed = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    return {spec["name"]: spec for spec in parsed["settings"]}


def test_manifest_keeps_every_stored_setting_name():
    assert set(_settings()) == {
        "api_key", "region", "gpu_type_id", "volume_size_gb", "worker_image",
        "container_registry_auth_id", "allowed_cuda_versions", "min_ram_per_gpu_gb", "min_vcpu_per_gpu",
    }


def test_manifest_groups_and_widgets():
    settings = _settings()

    assert settings["api_key"]["group"] == "Connection"
    assert settings["api_key"]["test_connection"] == "runpod"
    assert settings["gpu_type_id"]["widget"] == "live_select"
    assert settings["gpu_type_id"]["live_options"] == "runpod"
    assert settings["allowed_cuda_versions"]["widget"] == "chips"
    assert settings["allowed_cuda_versions"]["type"] == "string"
    assert all(spec.get("group") for spec in settings.values())
