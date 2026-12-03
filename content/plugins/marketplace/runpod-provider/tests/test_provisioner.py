"""`backend.provisioner.RunpodComputeProvisioner`: the adapter core's
`ComputeProvisionerRegistry` dispatches to (`compute.register` hook). Proves
the translation between `src.plugin_api.compute`'s typed contract and
`RunPodProvisioningManager` - the manager itself is exercised directly in
`test_provisioning.py`, so these tests fake at the `RunPodClient` boundary
only.
"""

import asyncio

import pytest

import backend.provisioner as provisioner_module
from backend.catalog_client import DataCenter as LiveDataCenter
from backend.catalog_client import GpuAvailability, GpuSpec, RunPodCatalogError
from backend.client import GlobalVolume, NetworkVolume, Pod, RunPodAPIError, RunPodNotFoundError, RunPodPlacementError
from backend.provisioner import ComputeProvisionerError, RunpodComputeProvisioner
from backend.provisioning import GLOBAL_VOLUME_PREFIX, NETWORK_VOLUME_CREATE, NETWORK_VOLUME_NONE
from backend.resources import RunPodResourceManager
from src.plugin_api.compute import ComputeCapacityError, ComputeProvisionerError, ProvisionRequest

PLUGIN_ID = "runpod-provider"


class FakeSetting:
    def __init__(self, value, key=None):
        self.setting_value = value
        self.setting_key = key


class FakePluginRepository:
    def __init__(self, initial=None):
        self._store = dict(initial or {})

    def set_plugin_setting(self, plugin_id, key, value, is_secret=False):
        self._store[(plugin_id, key)] = value

    def get_plugin_setting(self, plugin_id, key):
        value = self._store.get((plugin_id, key))
        return FakeSetting(value) if value is not None else None

    def get_plugin_settings(self, plugin_id):
        return [
            FakeSetting(value, key)
            for (owner, key), value in self._store.items()
            if owner == plugin_id
        ]

    def delete_plugin_setting(self, plugin_id, key):
        return self._store.pop((plugin_id, key), None) is not None


class FakeRunPodClient:
    """Swapped in for `backend.provisioner.RunPodClient` - constructed the
    same way (`RunPodClient(api_key=...)`), never touches the network."""

    #: Every instance constructed, in order - `provision()` builds its own
    #: `RunPodClient(api_key=...)` internally, so a test recovers the instance
    #: it actually used from here rather than injecting one.
    instances = []

    #: Class-level so `_account_volumes()` (a fresh instance per call) sees
    #: whatever a test seeded, without needing to inject an instance.
    network_volumes = []
    global_volumes = []

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.create_network_volume_calls = []
        self.create_pod_calls = []
        self.started = []
        self.terminated = []
        FakeRunPodClient.instances.append(self)

    async def aclose(self):
        pass

    async def get_network_volume(self, volume_id):
        return NetworkVolume(id=volume_id, name="existing", size_gb=100, data_center_id="EU-NL-1")

    async def list_network_volumes(self):
        return list(FakeRunPodClient.network_volumes)

    async def list_global_volumes(self):
        return list(FakeRunPodClient.global_volumes)

    async def create_network_volume(self, *, name, size_gb, data_center_id):
        self.create_network_volume_calls.append(
            {"name": name, "size_gb": size_gb, "data_center_id": data_center_id}
        )
        return NetworkVolume(id="vol-1", name=name, size_gb=size_gb, data_center_id=data_center_id)

    async def create_pod(self, *, name, image_name, gpu_type_ids, env, ports, **kwargs):
        self.create_pod_calls.append({"name": name, "image_name": image_name, **kwargs})
        return Pod(
            id="pod-1", name=name, image=image_name, desired_status="RUNNING",
            public_ip=None, port_mappings={}, ports=ports, cost_per_hr=None,
            network_volume_id=kwargs.get("network_volume_id"),
        )

    async def get_pod(self, pod_id):
        return Pod(
            id=pod_id, name="", image="", desired_status="RUNNING", public_ip="1.2.3.4",
            port_mappings={}, ports=[], cost_per_hr=None, network_volume_id=None,
        )

    async def stop_pod(self, pod_id):
        return Pod(
            id=pod_id, name="", image="", desired_status="EXITED", public_ip=None,
            port_mappings={}, ports=[], cost_per_hr=None, network_volume_id=None,
        )

    async def start_pod(self, pod_id):
        self.started.append(pod_id)
        return Pod(
            id=pod_id, name="", image="", desired_status="RUNNING", public_ip=None,
            port_mappings={}, ports=[], cost_per_hr=None, network_volume_id=None,
        )

    async def terminate_pod(self, pod_id):
        self.terminated.append(pod_id)

    async def delete_network_volume(self, volume_id):
        return None


async def _always_answers(client, base_url, token):
    return True


async def _noop_report(progress):
    pass


@pytest.fixture
def resources(scratch_db):
    manager = RunPodResourceManager()
    manager.create_table()
    return manager


@pytest.fixture
def repo():
    return FakePluginRepository(initial={
        (PLUGIN_ID, "api_key"): "configured-key",
        (PLUGIN_ID, "gpu_type_id"): "NVIDIA GeForce RTX 4090",
        (PLUGIN_ID, "region"): "US-TX-3",
        (PLUGIN_ID, "volume_size_gb"): "100",
        (PLUGIN_ID, "worker_image"): "example/worker:latest",
    })


@pytest.fixture(autouse=True)
def catalog_offline(monkeypatch):
    """Every test gets an unreachable live catalog by default and never
    touches the network - `describe_fields` tests that want the live catalog
    instead monkeypatch `catalog_client.get_catalog` again inside the test
    body."""

    async def _raise(api_key, **kwargs):
        raise RunPodCatalogError("catalog unavailable in tests")

    async def _no_specs(api_key, data_center_ids, **kwargs):
        return {}

    monkeypatch.setattr(provisioner_module.catalog_client, "get_catalog", _raise)
    monkeypatch.setattr(provisioner_module.catalog_client, "get_gpu_specs", _no_specs)


@pytest.fixture
def provisioner(resources, repo, monkeypatch):
    FakeRunPodClient.instances = []
    FakeRunPodClient.network_volumes = []
    FakeRunPodClient.global_volumes = []
    monkeypatch.setattr(provisioner_module, "RunPodClient", FakeRunPodClient)
    import backend.provisioning as provisioning_module
    monkeypatch.setattr(provisioning_module, "worker_answers", _always_answers)

    instance = RunpodComputeProvisioner()
    instance._plugin_repository = repo
    instance._resources = resources
    return instance


async def test_describe_fields_reports_gpu_type_and_volume_size(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)
    fields = await provisioner.describe_fields()

    by_key = {f.key: f for f in fields}
    assert by_key["gpu_type_id"].type == "select"
    assert by_key["gpu_type_id"].default == "NVIDIA GeForce RTX 4090"
    assert any(o.value == "NVIDIA GeForce RTX 4090" for o in by_key["gpu_type_id"].options)
    assert by_key["volume_size_gb"].type == "number"
    assert by_key["volume_size_gb"].default == 100


async def test_describe_fields_gpu_default_is_the_setting_when_it_is_in_stock(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    fields = await provisioner.describe_fields()

    assert {f.key: f for f in fields}["gpu_type_id"].default == "NVIDIA GeForce RTX 4090"


async def test_describe_fields_gpu_default_is_the_first_option_when_the_setting_is_out_of_stock(
    provisioner, repo, monkeypatch
):
    _fake_live_catalog(monkeypatch)
    repo.set_plugin_setting(PLUGIN_ID, "gpu_type_id", "NVIDIA H100 80GB HBM3")

    fields = await provisioner.describe_fields()

    gpu = {f.key: f for f in fields}["gpu_type_id"]
    assert gpu.default == gpu.options[0].value == "NVIDIA GeForce RTX 4090"


async def test_describe_fields_refuses_when_catalog_unavailable(provisioner):
    # `catalog_offline` (autouse) means no live catalog. A static GPU list x
    # a static data-center list with no stock data is a guessing game over
    # combinations that mostly don't exist - the form must refuse loudly
    # (naming the reason) instead of rendering guesswork.
    with pytest.raises(ComputeProvisionerError) as excinfo:
        await provisioner.describe_fields()

    message = str(excinfo.value)
    assert "unreachable" in message
    assert "catalog unavailable in tests" in message


async def test_describe_fields_data_center_is_optional_without_region_setting(provisioner, repo, monkeypatch):
    repo._store.pop((PLUGIN_ID, "region"))
    _fake_live_catalog(monkeypatch)

    fields = await provisioner.describe_fields()

    by_key = {f.key: f for f in fields}
    assert by_key["data_center_id"].required is False


async def test_describe_fields_follow_the_dependency_order(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    fields = await provisioner.describe_fields()

    assert [f.key for f in fields] == [
        "network_volume",
        "data_center_id",
        "min_ram_per_gpu_gb",
        "min_vcpu_per_gpu",
        "gpu_type_id",
        "allowed_cuda_versions",
        "worker_image",
        "volume_size_gb",
    ]


async def test_describe_fields_wire_the_refresh_dependencies(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    by_key = {f.key: f for f in await provisioner.describe_fields()}

    assert by_key["network_volume"].depends_on == []
    assert by_key["data_center_id"].depends_on == ["network_volume"]
    assert by_key["data_center_id"].required is False
    assert by_key["gpu_type_id"].depends_on == [
        "network_volume",
        "data_center_id",
        "min_ram_per_gpu_gb",
        "min_vcpu_per_gpu",
    ]


async def test_describe_fields_error_points_at_plugin_settings(provisioner):
    # The refusal must tell the admin where to act, not just that it failed.
    with pytest.raises(ComputeProvisionerError) as excinfo:
        await provisioner.describe_fields()

    assert "plugin settings" in str(excinfo.value)


def _fake_live_catalog(monkeypatch):
    data_centers = [
        LiveDataCenter(
            id="EU-NL-1",
            name="Amsterdam",
            location="Netherlands",
            gpus=[
                GpuAvailability(
                    gpu_type_id="NVIDIA GeForce RTX 4090",
                    gpu_type_display_name="RTX 4090",
                    stock_status="High",
                    memory_gb=24,
                ),
                GpuAvailability(
                    gpu_type_id="NVIDIA H100 80GB HBM3",
                    gpu_type_display_name="H100 80GB",
                    stock_status="None",
                    memory_gb=80,
                ),
            ],
        ),
        LiveDataCenter(
            id="US-TX-3",
            name="Texas",
            location="United States",
            gpus=[
                GpuAvailability(
                    gpu_type_id="NVIDIA GeForce RTX 4090",
                    gpu_type_display_name="RTX 4090",
                    stock_status="Medium",
                    memory_gb=24,
                ),
            ],
        ),
    ]

    async def _get_catalog(api_key, **kwargs):
        return data_centers

    monkeypatch.setattr(provisioner_module.catalog_client, "get_catalog", _get_catalog)
    return data_centers


async def test_describe_fields_gpu_type_options_are_unioned_across_data_centers(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    fields = await provisioner.describe_fields()

    by_key = {f.key: f for f in fields}
    options = by_key["gpu_type_id"].options
    rtx = next(o for o in options if o.value == "NVIDIA GeForce RTX 4090")
    assert rtx.detail == "In 2 data centers"
    assert [(b.label, b.tone) for b in rtx.badges] == [("24 GB", "neutral"), ("High stock", "success")]


async def test_describe_fields_gpu_type_lists_a_gpu_with_no_stock_anywhere_last_with_an_out_of_stock_badge(
    provisioner, monkeypatch
):
    _fake_live_catalog(monkeypatch)

    fields = await provisioner.describe_fields()

    options = {f.key: f for f in fields}["gpu_type_id"].options
    assert [o.value for o in options] == ["NVIDIA GeForce RTX 4090", "NVIDIA H100 80GB HBM3"]
    h100 = options[1]
    assert [(b.label, b.tone) for b in h100.badges] == [("80 GB", "neutral"), ("Out of stock", "danger")]


def _fake_catalog_with_unplaced_gpu(monkeypatch):
    data_centers = _fake_live_catalog(monkeypatch)
    catalog = provisioner_module.catalog_client.DataCenterList(
        data_centers,
        [GpuAvailability("NVIDIA RTX A4500", "RTX A4500", "None", 20, 0.19)],
    )

    async def _get_catalog(api_key, **kwargs):
        return catalog

    monkeypatch.setattr(provisioner_module.catalog_client, "get_catalog", _get_catalog)
    return catalog


async def test_describe_fields_lists_a_gpu_with_no_data_centers_as_out_of_stock_in_the_unscoped_view(
    provisioner, monkeypatch
):
    _fake_catalog_with_unplaced_gpu(monkeypatch)

    gpu_field = {f.key: f for f in await provisioner.describe_fields()}["gpu_type_id"]

    a4500 = next(o for o in gpu_field.options if o.value == "NVIDIA RTX A4500")
    assert a4500.group == "out_of_stock"
    assert a4500.cells == {
        "gpu": "RTX A4500",
        "vram_gb": 20,
        "price": 0.19,
        "stock": "out",
        "data_centers": [],
    }
    assert a4500.detail == "Out of stock in every data center"
    assert gpu_field.default == "NVIDIA GeForce RTX 4090"


async def test_describe_fields_omits_a_gpu_with_no_data_centers_from_a_scoped_view(provisioner, monkeypatch):
    _fake_catalog_with_unplaced_gpu(monkeypatch)

    texas = await provisioner.describe_fields({"data_center_id": "US-TX-3"})

    assert "NVIDIA RTX A4500" not in _gpu_values(texas)


async def test_provision_of_a_gpu_with_no_data_centers_waits_for_capacity(provisioner, repo, monkeypatch):
    repo._store.pop((PLUGIN_ID, "region"))
    _fake_catalog_with_unplaced_gpu(monkeypatch)

    with pytest.raises(ComputeCapacityError, match="no stock in any data center"):
        await provisioner.provision(
            ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA RTX A4500"}), _noop_report
        )

    assert FakeRunPodClient.instances == []


async def test_describe_fields_gpu_type_is_an_offer_table_with_columns_and_groups(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    gpu_field = {f.key: f for f in await provisioner.describe_fields()}["gpu_type_id"]

    assert gpu_field.display == "offers"
    assert [(c.key, c.kind) for c in gpu_field.columns] == [
        ("gpu", "text"),
        ("vram_gb", "gb"),
        ("price", "money_hr"),
        ("stock", "stock"),
        ("data_centers", "chips"),
    ]
    assert [(g.key, g.label) for g in gpu_field.groups] == [
        ("in_stock", "In stock"),
        ("out_of_stock", "Out of stock"),
    ]


async def test_describe_fields_gpu_offers_carry_cells_in_stock_first(provisioner, monkeypatch):
    data_centers = _fake_live_catalog(monkeypatch)
    data_centers[0] = LiveDataCenter(
        id="EU-NL-1",
        name="Amsterdam",
        location=None,
        gpus=[
            GpuAvailability("NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 4090", "High", 24, 0.69),
            GpuAvailability("NVIDIA H100 80GB HBM3", "H100 80GB", "None", 80, 2.99),
        ],
    )
    data_centers[1] = LiveDataCenter(
        id="US-TX-3",
        name="Texas",
        location=None,
        gpus=[GpuAvailability("NVIDIA GeForce RTX 4090", "NVIDIA GeForce RTX 4090", "Low", 24, 0.34)],
    )

    gpu_field = {f.key: f for f in await provisioner.describe_fields()}["gpu_type_id"]

    assert [o.value for o in gpu_field.options] == ["NVIDIA GeForce RTX 4090", "NVIDIA H100 80GB HBM3"]
    rtx, h100 = gpu_field.options
    assert rtx.group == "in_stock"
    assert rtx.cells == {
        "gpu": "RTX 4090",
        "vram_gb": 24,
        "price": 0.34,
        "stock": "high",
        "data_centers": ["EU-NL-1", "US-TX-3"],
    }
    assert h100.group == "out_of_stock"
    assert h100.cells["stock"] == "out"
    assert h100.cells["data_centers"] == ["EU-NL-1"]
    assert h100.cells["price"] == 2.99


async def test_describe_fields_sections_the_form_for_the_offer_dialog(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    by_key = {f.key: f for f in await provisioner.describe_fields()}

    assert by_key["gpu_type_id"].group is None
    assert by_key["data_center_id"].group == "filter"
    assert by_key["network_volume"].group == "storage"
    assert by_key["volume_size_gb"].group == "storage"
    assert by_key["volume_size_gb"].unit == "GB"
    for key in ("min_ram_per_gpu_gb", "min_vcpu_per_gpu", "allowed_cuda_versions", "worker_image"):
        assert by_key[key].group == "advanced"


async def test_describe_fields_storage_options_price_the_volume_for_the_summary(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)
    FakeRunPodClient.network_volumes = [
        NetworkVolume(id="vol-1", name="my-models", size_gb=200, data_center_id="EU-NL-1")
    ]

    options = {o.value: o for o in {f.key: f for f in await provisioner.describe_fields()}["network_volume"].options}

    assert options["__create__"].cells == {"storage_gb_month": 0.07}
    assert options["__none__"].cells is None
    assert options["vol-1"].cells == {"size_gb": 200, "data_center": "EU-NL-1", "storage_gb_month": 0.07}


async def test_describe_fields_data_center_options_list_every_data_center_with_stock(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    by_key = {f.key: f for f in await provisioner.describe_fields()}

    options = by_key["data_center_id"].options
    assert options[0].value == ""
    assert options[0].label == "Automatic"
    assert options[0].badges == []
    assert [o.value for o in options[1:]] == ["EU-NL-1", "US-TX-3"]
    assert [b.label for b in options[1].badges] == ["1 GPU type"]


async def test_describe_fields_data_center_options_list_data_centers_without_stock_last_with_a_badge(
    provisioner, monkeypatch
):
    data_centers = [
        LiveDataCenter(id="AA-1", name="A", location=None, gpus=[GpuAvailability("g", "G", "None", 24)]),
        LiveDataCenter(id="ZZ-1", name="Z", location=None, gpus=[GpuAvailability("g", "G", "High", 24)]),
        LiveDataCenter(id="MM-1", name="M", location=None, gpus=[]),
    ]

    async def _get_catalog(api_key, **kwargs):
        return data_centers

    monkeypatch.setattr(provisioner_module.catalog_client, "get_catalog", _get_catalog)

    by_key = {f.key: f for f in await provisioner.describe_fields()}

    options = by_key["data_center_id"].options[1:]
    assert [o.value for o in options] == ["ZZ-1", "AA-1"]
    assert [b.label for b in options[0].badges] == ["1 GPU type"]
    assert [(b.label, b.tone) for b in options[1].badges] == [("No stock", "danger")]


async def test_describe_fields_gpu_options_are_limited_to_the_chosen_data_center(provisioner, monkeypatch):
    _fake_two_dc_catalog(monkeypatch)

    everywhere = await provisioner.describe_fields()
    texas = await provisioner.describe_fields({"data_center_id": "US-TX-3"})

    assert _gpu_values(everywhere) == {"NVIDIA GeForce RTX 4090", "NVIDIA A100 80GB"}
    assert _gpu_values(texas) == {"NVIDIA A100 80GB"}
    gpu_field = next(f for f in texas if f.key == "gpu_type_id")
    assert "US-TX-3" in gpu_field.help_text
    assert gpu_field.options[0].detail == "In US-TX-3"


async def test_describe_fields_gpu_options_carry_vram_ram_vcpu_price_and_stock(provisioner, monkeypatch):
    data_centers = _fake_live_catalog(monkeypatch)
    priced = [
        GpuAvailability(
            gpu_type_id=gpu.gpu_type_id,
            gpu_type_display_name=gpu.gpu_type_display_name,
            stock_status=gpu.stock_status,
            memory_gb=gpu.memory_gb,
            price_per_hr=0.44,
        )
        for gpu in data_centers[0].gpus
    ]
    data_centers[0] = LiveDataCenter(id="EU-NL-1", name="Amsterdam", location=None, gpus=priced)

    async def _specs(api_key, data_center_ids, **kwargs):
        return {
            ("NVIDIA GeForce RTX 4090", None): GpuSpec(ram_gb=31, vcpu=8),
            ("NVIDIA GeForce RTX 4090", "EU-NL-1"): GpuSpec(ram_gb=62, vcpu=16),
        }

    monkeypatch.setattr(provisioner_module.catalog_client, "get_gpu_specs", _specs)

    anywhere = {f.key: f for f in await provisioner.describe_fields()}["gpu_type_id"].options[0]
    in_dc = {f.key: f for f in await provisioner.describe_fields({"data_center_id": "EU-NL-1"})}["gpu_type_id"].options[0]

    assert [b.label for b in anywhere.badges] == ["24 GB", "\u2265 31 GB RAM", "\u2265 8 vCPU", "$0.44/hr", "High stock"]
    assert [b.label for b in in_dc.badges] == ["24 GB", "\u2265 62 GB RAM", "\u2265 16 vCPU", "$0.44/hr", "High stock"]


async def test_describe_fields_marks_gpus_whose_hosts_may_not_meet_the_minimums(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    async def _specs(api_key, data_center_ids, **kwargs):
        return {("NVIDIA GeForce RTX 4090", None): GpuSpec(ram_gb=60, vcpu=16)}

    monkeypatch.setattr(provisioner_module.catalog_client, "get_gpu_specs", _specs)

    def option(fields):
        return {f.key: f for f in fields}["gpu_type_id"].options[0]

    unfiltered = option(await provisioner.describe_fields())
    filtered = option(await provisioner.describe_fields({"min_ram_per_gpu_gb": 120, "min_vcpu_per_gpu": 8}))
    both = option(await provisioner.describe_fields({"min_ram_per_gpu_gb": 120, "min_vcpu_per_gpu": 32}))
    satisfied = option(await provisioner.describe_fields({"min_ram_per_gpu_gb": 32}))

    assert "May lack hosts" not in [b.label for b in unfiltered.badges]
    assert "May lack hosts" not in [b.label for b in satisfied.badges]
    assert "May lack hosts" in [b.label for b in filtered.badges]
    assert "may not have hosts with 120 GB RAM" in filtered.detail
    assert "120 GB RAM and 32 vCPU" in both.detail


async def test_describe_fields_gpu_options_still_render_when_the_spec_listing_fails(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    async def _raise(api_key, data_center_ids, **kwargs):
        raise RunPodCatalogError("graphql down")

    monkeypatch.setattr(provisioner_module.catalog_client, "get_gpu_specs", _raise)

    gpu_field = {f.key: f for f in await provisioner.describe_fields()}["gpu_type_id"]

    assert [b.label for b in gpu_field.options[0].badges] == ["24 GB", "High stock"]


async def test_describe_fields_filters_default_to_the_plugin_settings(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    by_key = {f.key: f for f in await provisioner.describe_fields()}

    assert by_key["allowed_cuda_versions"].type == "text"
    assert by_key["allowed_cuda_versions"].default == "13.0"
    assert by_key["worker_image"].default == "example/worker:latest"


async def test_describe_fields_network_volume_options_include_account_volumes(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)
    FakeRunPodClient.network_volumes = [
        NetworkVolume(id="vol-1", name="my-models", size_gb=200, data_center_id="EU-NL-1")
    ]

    fields = await provisioner.describe_fields()

    by_key = {f.key: f for f in fields}
    options = by_key["network_volume"].options
    assert {o.value for o in options} == {"__create__", "__none__", "vol-1"}
    assert by_key["network_volume"].default == "__create__"
    account_option = next(o for o in options if o.value == "vol-1")
    assert account_option.label == "my-models"
    assert account_option.detail == "vol-1"
    assert [(b.label, b.tone) for b in account_option.badges] == [
        ("Network", "neutral"),
        ("EU-NL-1", "neutral"),
        ("200 GB", "neutral"),
    ]
    create = next(o for o in options if o.value == "__create__")
    assert create.badges == []


async def test_describe_fields_lists_global_volumes_alongside_network_volumes(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)
    FakeRunPodClient.network_volumes = [
        NetworkVolume(id="vol-1", name="my-models", size_gb=200, data_center_id="EU-NL-1")
    ]
    FakeRunPodClient.global_volumes = [GlobalVolume(id="gsb_abc", name="shared")]

    fields = await provisioner.describe_fields()

    options = {f.key: f for f in fields}["network_volume"].options
    assert {o.value for o in options} == {"__create__", "__none__", "vol-1", "global:gsb_abc"}
    option = next(o for o in options if o.value == "global:gsb_abc")
    assert option.label == "shared"
    assert option.detail == "gsb_abc"
    assert option.badges[0].label == "Global"
    assert option.badges[0].tone == "info"


async def test_describe_fields_global_listing_failure_keeps_network_volumes(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)
    FakeRunPodClient.network_volumes = [
        NetworkVolume(id="vol-1", name="my-models", size_gb=200, data_center_id="EU-NL-1")
    ]

    async def _raise(self):
        raise RunPodAPIError(404, "no global volumes")

    monkeypatch.setattr(FakeRunPodClient, "list_global_volumes", _raise)

    fields = await provisioner.describe_fields()

    options = {f.key: f for f in fields}["network_volume"].options
    assert {o.value for o in options} == {"__create__", "__none__", "vol-1"}


async def test_provision_global_volume_attaches_without_pinning_data_center(provisioner, monkeypatch):
    _fake_multi_stock_catalog(monkeypatch, [("US-TX-3", "High"), ("EU-NL-1", "Low")])

    await provisioner.provision(
        ProvisionRequest(
            profile_name="prof-1",
            values={"gpu_type_id": "NVIDIA GeForce RTX 4090", "network_volume": "global:gsb_abc"},
        ),
        _noop_report,
    )

    client = FakeRunPodClient.instances[-1]
    call = client.create_pod_calls[-1]
    assert call["global_volume_id"] == "gsb_abc"
    assert call["network_volume_id"] is None
    assert call["data_center_ids"] == ["US-TX-3"]
    assert client.create_network_volume_calls == []


async def test_describe_fields_volume_listing_failure_offers_only_create_and_none(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    async def _raise(self):
        raise RunPodAPIError(500, "listing unavailable")

    monkeypatch.setattr(FakeRunPodClient, "list_network_volumes", _raise)

    fields = await provisioner.describe_fields()

    by_key = {f.key: f for f in fields}
    assert {o.value for o in by_key["network_volume"].options} == {"__create__", "__none__"}


def _gpu_values(fields):
    return {o.value for o in next(f for f in fields if f.key == "gpu_type_id").options}


def _fake_two_dc_catalog(monkeypatch, texas_stock="Medium"):
    data_centers = [
        LiveDataCenter(
            id="EU-NL-1",
            name="Amsterdam",
            location=None,
            gpus=[
                GpuAvailability(
                    gpu_type_id="NVIDIA GeForce RTX 4090",
                    gpu_type_display_name="RTX 4090",
                    stock_status="High",
                    memory_gb=24,
                ),
            ],
        ),
        LiveDataCenter(
            id="US-TX-3",
            name="Texas",
            location=None,
            gpus=[
                GpuAvailability(
                    gpu_type_id="NVIDIA A100 80GB",
                    gpu_type_display_name="A100 80GB",
                    stock_status=texas_stock,
                    memory_gb=80,
                ),
            ],
        ),
    ]

    async def _get_catalog(api_key, **kwargs):
        return data_centers

    monkeypatch.setattr(provisioner_module.catalog_client, "get_catalog", _get_catalog)


async def test_describe_fields_gpu_options_follow_the_classic_volumes_data_center(provisioner, monkeypatch):
    _fake_two_dc_catalog(monkeypatch)
    FakeRunPodClient.network_volumes = [
        NetworkVolume(id="vol-1", name="my-models", size_gb=200, data_center_id="EU-NL-1")
    ]

    fields = await provisioner.describe_fields({"network_volume": "vol-1"})

    gpu_field = next(f for f in fields if f.key == "gpu_type_id")
    assert _gpu_values(fields) == {"NVIDIA GeForce RTX 4090"}
    assert gpu_field.depends_on == ["network_volume", "data_center_id", "min_ram_per_gpu_gb", "min_vcpu_per_gpu"]
    assert "EU-NL-1" in gpu_field.help_text
    assert gpu_field.default == "NVIDIA GeForce RTX 4090"


async def test_describe_fields_gpu_options_are_all_out_of_stock_when_the_volumes_data_center_has_no_stock(
    provisioner, monkeypatch
):
    _fake_two_dc_catalog(monkeypatch, texas_stock="None")
    FakeRunPodClient.network_volumes = [
        NetworkVolume(id="vol-tx", name="tx-models", size_gb=200, data_center_id="US-TX-3")
    ]

    fields = await provisioner.describe_fields({"network_volume": "vol-tx"})

    gpu_field = next(f for f in fields if f.key == "gpu_type_id")
    assert [o.value for o in gpu_field.options] == ["NVIDIA A100 80GB"]
    assert gpu_field.options[0].badges[-1].label == "Out of stock"
    assert gpu_field.default is None
    assert "US-TX-3" in gpu_field.help_text


async def test_describe_fields_gpu_options_keep_every_data_center_for_a_global_volume(provisioner, monkeypatch):
    _fake_two_dc_catalog(monkeypatch)
    FakeRunPodClient.network_volumes = [
        NetworkVolume(id="vol-1", name="my-models", size_gb=200, data_center_id="EU-NL-1")
    ]
    FakeRunPodClient.global_volumes = [GlobalVolume(id="gv-1", name="shared")]

    fields = await provisioner.describe_fields({"network_volume": f"{GLOBAL_VOLUME_PREFIX}gv-1"})

    assert _gpu_values(fields) == {"NVIDIA GeForce RTX 4090", "NVIDIA A100 80GB"}


async def test_describe_fields_gpu_options_keep_every_data_center_without_a_volume_pin(provisioner, monkeypatch):
    _fake_two_dc_catalog(monkeypatch)
    FakeRunPodClient.network_volumes = [
        NetworkVolume(id="vol-1", name="my-models", size_gb=200, data_center_id="EU-NL-1")
    ]
    everything = {"NVIDIA GeForce RTX 4090", "NVIDIA A100 80GB"}

    for chosen in (NETWORK_VOLUME_NONE, NETWORK_VOLUME_CREATE):
        assert _gpu_values(await provisioner.describe_fields({"network_volume": chosen})) == everything
    assert _gpu_values(await provisioner.describe_fields()) == everything


async def test_describe_fields_volume_size_present_only_when_creating(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)

    default_fields = await provisioner.describe_fields()
    assert "volume_size_gb" in {f.key for f in default_fields}

    none_fields = await provisioner.describe_fields({"network_volume": NETWORK_VOLUME_NONE})
    assert "volume_size_gb" not in {f.key for f in none_fields}

    existing_fields = await provisioner.describe_fields({"network_volume": "vol-1"})
    assert "volume_size_gb" not in {f.key for f in existing_fields}


async def test_describe_fields_data_center_pinned_by_selected_existing_volume(provisioner, monkeypatch):
    _fake_live_catalog(monkeypatch)
    FakeRunPodClient.network_volumes = [
        NetworkVolume(id="vol-1", name="my-models", size_gb=200, data_center_id="EU-NL-1")
    ]

    fields = await provisioner.describe_fields(
        {"gpu_type_id": "NVIDIA GeForce RTX 4090", "network_volume": "vol-1"}
    )

    by_key = {f.key: f for f in fields}
    dc_field = by_key["data_center_id"]
    assert dc_field.required is True
    assert dc_field.default == "EU-NL-1"
    assert [o.value for o in dc_field.options] == ["EU-NL-1"]
    assert "pinned" in dc_field.help_text.lower()


async def test_provision_returns_connection_details_with_handle_as_profile_name(provisioner):
    result = await provisioner.provision(
        ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
    )

    assert result.handle == "prof-1"
    assert result.resource_ref == "pod-1"
    assert result.base_url.startswith("https://pod-1-7690.proxy.runpod.net")
    assert result.worker_token
    assert result.ready is True


async def test_provision_sends_the_chosen_data_center_to_both_volume_and_pod(provisioner):
    await provisioner.provision(
        ProvisionRequest(
            profile_name="prof-1",
            values={"gpu_type_id": "NVIDIA GeForce RTX 4090", "data_center_id": "EU-NL-1"},
        ), _noop_report
    )

    client = FakeRunPodClient.instances[-1]
    assert client.create_network_volume_calls[-1]["data_center_id"] == "EU-NL-1"
    assert client.create_pod_calls[-1]["data_center_ids"] == ["EU-NL-1"]


def _fake_multi_stock_catalog(monkeypatch, entries, gpu_type_id="NVIDIA GeForce RTX 4090"):
    """`entries` is `[(data_center_id, stock_status), ...]`, all for the same
    `gpu_type_id` - lets a test control exactly which data center should win
    an auto-pick."""
    data_centers = [
        LiveDataCenter(
            id=dc_id,
            name=dc_id,
            location=None,
            gpus=[
                GpuAvailability(
                    gpu_type_id=gpu_type_id, gpu_type_display_name="RTX 4090", stock_status=stock, memory_gb=24
                )
            ],
        )
        for dc_id, stock in entries
    ]

    async def _get_catalog(api_key, **kwargs):
        return data_centers

    monkeypatch.setattr(provisioner_module.catalog_client, "get_catalog", _get_catalog)
    return data_centers


async def test_provision_auto_picks_the_best_stocked_data_center(provisioner, monkeypatch):
    _fake_multi_stock_catalog(monkeypatch, [("CA-MTL-1", "Medium"), ("US-TX-3", "High"), ("EU-NL-1", "Low")])

    await provisioner.provision(
        ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
    )

    client = FakeRunPodClient.instances[-1]
    assert client.create_network_volume_calls[-1]["data_center_id"] == "US-TX-3"
    assert client.create_pod_calls[-1]["data_center_ids"] == ["US-TX-3"]


async def test_provision_auto_pick_tiebreaks_deterministically_on_equal_stock(provisioner, monkeypatch):
    _fake_multi_stock_catalog(monkeypatch, [("US-TX-3", "High"), ("CA-MTL-1", "High")])

    await provisioner.provision(
        ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
    )

    client = FakeRunPodClient.instances[-1]
    assert client.create_network_volume_calls[-1]["data_center_id"] == "CA-MTL-1"  # alphabetically first


async def test_provision_auto_pick_respects_an_existing_volumes_data_center(provisioner, resources, monkeypatch):
    """The volume (and the models on it) already lives in EU-NL-1 - the
    auto-pick must reuse that, even though US-TX-3 is the better-stocked
    choice for a brand-new volume."""
    resources.record("prof-1", "network_volume", "vol-existing", meta={"data_center_id": "EU-NL-1"})
    _fake_multi_stock_catalog(monkeypatch, [("US-TX-3", "High"), ("EU-NL-1", "Low")])

    await provisioner.provision(
        ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
    )

    client = FakeRunPodClient.instances[-1]
    assert client.create_network_volume_calls == []  # reused, not recreated
    assert client.create_pod_calls[-1]["network_volume_id"] == "vol-existing"
    assert client.create_pod_calls[-1]["data_center_ids"] == ["EU-NL-1"]


async def test_provision_explicit_data_center_mismatching_the_existing_volume_raises(
    provisioner, resources, monkeypatch
):
    resources.record("prof-1", "network_volume", "vol-existing", meta={"data_center_id": "EU-NL-1"})
    _fake_multi_stock_catalog(monkeypatch, [("US-TX-3", "High"), ("EU-NL-1", "Low")])

    with pytest.raises(ComputeProvisionerError, match="EU-NL-1"):
        await provisioner.provision(
            ProvisionRequest(
                profile_name="prof-1",
                values={"gpu_type_id": "NVIDIA GeForce RTX 4090", "data_center_id": "US-TX-3"},
            ), _noop_report
        )

    assert FakeRunPodClient.instances == []


async def test_provision_explicit_data_center_matching_the_existing_volume_succeeds(
    provisioner, resources, monkeypatch
):
    resources.record("prof-1", "network_volume", "vol-existing", meta={"data_center_id": "EU-NL-1"})
    _fake_multi_stock_catalog(monkeypatch, [("US-TX-3", "High"), ("EU-NL-1", "Low")])

    result = await provisioner.provision(
        ProvisionRequest(
            profile_name="prof-1",
            values={"gpu_type_id": "NVIDIA GeForce RTX 4090", "data_center_id": "EU-NL-1"},
        ), _noop_report
    )

    assert result.handle == "prof-1"
    client = FakeRunPodClient.instances[-1]
    assert client.create_network_volume_calls == []


async def test_provision_none_mode_skips_the_volume_entirely(provisioner, resources):
    result = await provisioner.provision(
        ProvisionRequest(
            profile_name="prof-1",
            values={"gpu_type_id": "NVIDIA GeForce RTX 4090", "network_volume": NETWORK_VOLUME_NONE},
        ), _noop_report
    )

    client = FakeRunPodClient.instances[-1]
    assert client.create_network_volume_calls == []
    assert client.create_pod_calls[-1]["network_volume_id"] is None
    assert resources.get("prof-1", "network_volume") is None
    assert result.handle == "prof-1"


async def test_provision_with_existing_volume_id_pins_dc_and_records_it(provisioner, resources, monkeypatch):
    # The catalog's best-stocked auto-pick is US-TX-3 - the volume's own DC
    # (EU-NL-1, per the fake's `get_network_volume`) must win anyway.
    _fake_multi_stock_catalog(monkeypatch, [("US-TX-3", "High"), ("EU-NL-1", "Low")])

    result = await provisioner.provision(
        ProvisionRequest(
            profile_name="prof-1",
            values={"gpu_type_id": "NVIDIA GeForce RTX 4090", "network_volume": "vol-account-1"},
        ), _noop_report
    )

    client = FakeRunPodClient.instances[-1]
    assert client.create_network_volume_calls == []
    assert client.create_pod_calls[-1]["network_volume_id"] == "vol-account-1"
    assert client.create_pod_calls[-1]["data_center_ids"] == ["EU-NL-1"]  # from the fake's get_network_volume
    recorded = resources.get("prof-1", "network_volume")
    assert recorded.runpod_id == "vol-account-1"
    assert recorded.meta["data_center_id"] == "EU-NL-1"
    assert result.handle == "prof-1"


async def test_provision_with_stale_explicit_volume_id_raises_clean_error_naming_it(provisioner, monkeypatch):
    async def _raise_not_found(self, volume_id):
        raise RunPodNotFoundError(404, f"/networkvolumes/{volume_id} not found")

    monkeypatch.setattr(FakeRunPodClient, "get_network_volume", _raise_not_found)

    with pytest.raises(ComputeProvisionerError, match="vol-gone"):
        await provisioner.provision(
            ProvisionRequest(
                profile_name="prof-1",
                values={"gpu_type_id": "NVIDIA GeForce RTX 4090", "network_volume": "vol-gone"},
            ), _noop_report
        )


async def test_provision_with_existing_volume_id_and_conflicting_data_center_raises(provisioner):
    # The fake's `get_network_volume` always reports "EU-NL-1".
    with pytest.raises(ComputeProvisionerError, match="EU-NL-1"):
        await provisioner.provision(
            ProvisionRequest(
                profile_name="prof-1",
                values={
                    "gpu_type_id": "NVIDIA GeForce RTX 4090",
                    "network_volume": "vol-account-1",
                    "data_center_id": "US-TX-3",
                },
            ), _noop_report
        )

    assert FakeRunPodClient.instances[-1].create_pod_calls == []


async def test_provision_falls_back_to_the_region_setting_when_data_center_is_omitted(provisioner):
    # `repo` fixture seeds region="US-TX-3" - a caller that never mentions
    # data_center_id at all (not the admin form, which always sends it).
    await provisioner.provision(
        ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
    )

    client = FakeRunPodClient.instances[-1]
    assert client.create_network_volume_calls[-1]["data_center_id"] == "US-TX-3"
    assert client.create_pod_calls[-1]["data_center_ids"] == ["US-TX-3"]


async def test_provision_without_data_center_or_region_setting_raises_clean_error_naming_it(provisioner, repo):
    repo._store.pop((PLUGIN_ID, "region"))

    with pytest.raises(ComputeProvisionerError, match="data_center_id"):
        await provisioner.provision(
            ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
        )

    # Never reaches RunPod at all - not a call made with an empty/invalid value.
    assert FakeRunPodClient.instances == []


async def test_provision_rejects_an_empty_string_data_center_with_no_region_fallback(provisioner, repo):
    """Core's own required-field validation only checks a value isn't `None` -
    an empty string satisfies "present". This is the provisioner's own
    belt-and-braces check against exactly the bug that shipped: `values` with
    `data_center_id: ""` and no `region` setting used to reach RunPod as
    `dataCenterId: ""`, which RunPod rejects as "not provided"."""
    repo._store.pop((PLUGIN_ID, "region"))

    with pytest.raises(ComputeProvisionerError, match="data_center_id"):
        await provisioner.provision(
            ProvisionRequest(
                profile_name="prof-1",
                values={"gpu_type_id": "NVIDIA GeForce RTX 4090", "data_center_id": ""},
            ), _noop_report
        )

    assert FakeRunPodClient.instances == []


@pytest.mark.parametrize("stored", [None, ""])
async def test_provision_without_a_worker_image_setting_uses_the_manifest_default(provisioner, repo, stored):
    repo._store.pop((PLUGIN_ID, "worker_image"))
    if stored is not None:
        repo._store[(PLUGIN_ID, "worker_image")] = stored

    await provisioner.provision(ProvisionRequest(profile_name="prof-1", values={}), _noop_report)

    assert FakeRunPodClient.instances[-1].create_pod_calls[-1]["image_name"] == (
        "ghcr.io/potionui/potionui-worker:latest"
    )


async def test_provision_constrains_host_cuda_to_the_worker_images_floor_by_default(provisioner):
    """With the setting untouched, every pod created must be constrained to a
    host advertising CUDA 13.0 - the worker image's torch is a cu130 build,
    and an older host driver drops it to CPU without failing the generation."""
    await provisioner.provision(
        ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
    )

    client = FakeRunPodClient.instances[-1]
    assert client.create_pod_calls[-1]["allowed_cuda_versions"] == ["13.0"]


async def test_provision_with_the_setting_cleared_constrains_nothing(provisioner, repo):
    """An admin running a worker image built against an older torch clears the
    setting to opt out; RunPod reads the absent field as "any CUDA version"."""
    repo._store[(PLUGIN_ID, "allowed_cuda_versions")] = ""

    await provisioner.provision(
        ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
    )

    client = FakeRunPodClient.instances[-1]
    assert client.create_pod_calls[-1]["allowed_cuda_versions"] == []


async def test_provision_accepts_several_allowed_cuda_versions(provisioner, repo):
    repo._store[(PLUGIN_ID, "allowed_cuda_versions")] = "13.0, 12.9"

    await provisioner.provision(
        ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
    )

    client = FakeRunPodClient.instances[-1]
    assert client.create_pod_calls[-1]["allowed_cuda_versions"] == ["13.0", "12.9"]


async def test_provision_uses_the_cuda_versions_and_image_chosen_in_the_dialog(provisioner):
    await provisioner.provision(
        ProvisionRequest(
            profile_name="prof-1",
            values={
                "gpu_type_id": "NVIDIA GeForce RTX 4090",
                "allowed_cuda_versions": "12.9, 12.8",
                "worker_image": "example/worker:v2",
            },
        ),
        _noop_report,
    )

    call = FakeRunPodClient.instances[-1].create_pod_calls[-1]
    assert call["allowed_cuda_versions"] == ["12.9", "12.8"]
    assert call["image_name"] == "example/worker:v2"


async def test_provision_with_the_cuda_filter_cleared_in_the_dialog_constrains_nothing(provisioner):
    await provisioner.provision(
        ProvisionRequest(
            profile_name="prof-1",
            values={"gpu_type_id": "NVIDIA GeForce RTX 4090", "allowed_cuda_versions": "", "worker_image": ""},
        ),
        _noop_report,
    )

    call = FakeRunPodClient.instances[-1].create_pod_calls[-1]
    assert call["allowed_cuda_versions"] == []
    assert call["image_name"] == "example/worker:latest"


async def test_the_clone_repeats_the_filters_of_the_source_rental(provisioner, resources):
    resources.record("prof-1", "network_volume", "vol-source", meta={"data_center_id": "EU-NL-1"})
    submitted = {
        "gpu_type_id": "NVIDIA GeForce RTX 4090",
        "network_volume": NETWORK_VOLUME_CREATE,
        "allowed_cuda_versions": "12.9",
        "worker_image": "example/worker:v2",
    }

    values = await provisioner.values_for_another("prof-1", submitted)
    await provisioner.provision(ProvisionRequest(profile_name="prof-2", values=values), _noop_report)

    call = FakeRunPodClient.instances[-1].create_pod_calls[-1]
    assert call["allowed_cuda_versions"] == ["12.9"]
    assert call["image_name"] == "example/worker:v2"


async def test_provision_sends_the_host_minimums_chosen_in_the_dialog(provisioner):
    await provisioner.provision(
        ProvisionRequest(
            profile_name="prof-1",
            values={"gpu_type_id": "NVIDIA GeForce RTX 4090", "min_ram_per_gpu_gb": 64, "min_vcpu_per_gpu": 12},
        ),
        _noop_report,
    )

    call = FakeRunPodClient.instances[-1].create_pod_calls[-1]
    assert call["min_ram_per_gpu_gb"] == 64
    assert call["min_vcpu_per_gpu"] == 12


@pytest.mark.parametrize("empty", [{}, {"min_ram_per_gpu_gb": "", "min_vcpu_per_gpu": None}])
async def test_provision_omits_the_host_minimums_when_empty(provisioner, empty):
    await provisioner.provision(
        ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090", **empty}),
        _noop_report,
    )

    call = FakeRunPodClient.instances[-1].create_pod_calls[-1]
    assert "min_ram_per_gpu_gb" not in call
    assert "min_vcpu_per_gpu" not in call


async def test_host_minimum_settings_are_the_dialog_defaults_and_the_fallback(provisioner, repo, monkeypatch):
    _fake_live_catalog(monkeypatch)
    repo._store[(PLUGIN_ID, "min_ram_per_gpu_gb")] = "48"

    by_key = {f.key: f for f in await provisioner.describe_fields()}
    await provisioner.provision(
        ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}),
        _noop_report,
    )

    assert by_key["min_ram_per_gpu_gb"].default == 48
    assert by_key["min_vcpu_per_gpu"].default is None
    assert FakeRunPodClient.instances[-1].create_pod_calls[-1]["min_ram_per_gpu_gb"] == 48


async def test_the_clone_repeats_the_host_minimums(provisioner, resources):
    resources.record("prof-1", "network_volume", "vol-source", meta={"data_center_id": "EU-NL-1"})
    submitted = {
        "gpu_type_id": "NVIDIA GeForce RTX 4090",
        "network_volume": NETWORK_VOLUME_CREATE,
        "min_ram_per_gpu_gb": 64,
        "min_vcpu_per_gpu": 12,
    }

    values = await provisioner.values_for_another("prof-1", submitted)
    await provisioner.provision(ProvisionRequest(profile_name="prof-2", values=values), _noop_report)

    call = FakeRunPodClient.instances[-1].create_pod_calls[-1]
    assert (call["min_ram_per_gpu_gb"], call["min_vcpu_per_gpu"]) == (64, 12)


async def test_provision_without_api_key_raises(provisioner, repo):
    repo._store.pop((PLUGIN_ID, "api_key"))

    with pytest.raises(ComputeProvisionerError):
        await provisioner.provision(ProvisionRequest(profile_name="prof-1", values={}), _noop_report)


async def test_provision_no_capacity_error_gets_an_actionable_suffix(provisioner, monkeypatch):
    """RunPod's own pod-create error ("could not find any pods with required
    specifications") gives no hint that it means "out of stock" - the
    wrapped `ComputeProvisionerError` must say so, on top of the original
    message."""

    async def _raise(self, **kwargs):
        raise RunPodAPIError(500, "create pod: could not find any pods with required specifications")

    monkeypatch.setattr(FakeRunPodClient, "create_pod", _raise)

    with pytest.raises(ComputeProvisionerError) as excinfo:
        await provisioner.provision(
            ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
        )

    message = str(excinfo.value)
    assert "could not find any pods with required specifications" in message
    assert "out of stock" in message.lower()


async def test_provision_v2_placement_error_gets_the_out_of_stock_suffix(provisioner, monkeypatch):
    async def _raise(self, **kwargs):
        raise RunPodPlacementError(400, "There are no longer any instances available with the requested specifications.")

    monkeypatch.setattr(FakeRunPodClient, "create_pod", _raise)

    with pytest.raises(ComputeProvisionerError) as excinfo:
        await provisioner.provision(
            ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
        )

    assert "out of stock" in str(excinfo.value).lower()
    assert isinstance(excinfo.value, ComputeCapacityError)


async def test_provision_marker_error_is_a_capacity_error(provisioner, monkeypatch):
    async def _raise(self, **kwargs):
        raise RunPodAPIError(500, "create pod: could not find any pods with required specifications")

    monkeypatch.setattr(FakeRunPodClient, "create_pod", _raise)

    with pytest.raises(ComputeCapacityError):
        await provisioner.provision(
            ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
        )


async def test_provision_unrelated_error_is_not_a_capacity_error(provisioner, monkeypatch):
    async def _raise(self, **kwargs):
        raise RunPodAPIError(401, "RunPod API key was rejected")

    monkeypatch.setattr(FakeRunPodClient, "create_pod", _raise)

    with pytest.raises(ComputeProvisionerError) as excinfo:
        await provisioner.provision(
            ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
        )

    assert not isinstance(excinfo.value, ComputeCapacityError)


async def test_provision_unrelated_error_is_not_rewritten(provisioner, monkeypatch):
    async def _raise(self, **kwargs):
        raise RunPodAPIError(401, "RunPod API key was rejected")

    monkeypatch.setattr(FakeRunPodClient, "create_pod", _raise)

    with pytest.raises(ComputeProvisionerError) as excinfo:
        await provisioner.provision(
            ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
        )

    message = str(excinfo.value)
    assert "out of stock" not in message.lower()


async def test_status_reconciles_through_the_real_manager(provisioner, resources, repo):
    resources.record("prof-1", "pod", "pod-1", meta={"worker_port": 8100})
    repo.set_plugin_setting(PLUGIN_ID, "worker_token:prof-1", "tok", is_secret=True)

    status = await provisioner.status("prof-1")

    assert status.state == "running"
    assert status.detail == "Pod pod-1 RUNNING, worker answered"


async def test_status_detail_for_exited_pod_names_it(provisioner, resources, monkeypatch):
    resources.record("prof-1", "pod", "pod-1", meta={"worker_port": 8100})

    class ExitedClient(FakeRunPodClient):
        async def get_pod(self, pod_id):
            return Pod(
                id=pod_id, name="", image="", desired_status="EXITED", public_ip=None,
                port_mappings={}, ports=[], cost_per_hr=None, network_volume_id=None,
            )

    monkeypatch.setattr(provisioner_module, "RunPodClient", ExitedClient)

    status = await provisioner.status("prof-1")

    assert status.state == "stopped"
    assert "EXITED" in status.detail


async def test_provision_cancelled_mid_bringup_terminates_the_pod_and_reraises(provisioner, resources, monkeypatch):
    """An operator terminating the row mid-bring-up cancels the task -
    `CancelledError` can surface from any await, here from the worker
    handshake wait. The provisioner must best-effort tear down the pod it
    already created before letting the cancellation propagate."""
    import backend.provisioning as provisioning_module

    hang = asyncio.Event()

    async def hanging_probe(client, base_url, token):
        await hang.wait()
        return True

    monkeypatch.setattr(provisioning_module, "worker_answers", hanging_probe)

    task = asyncio.create_task(
        provisioner.provision(
            ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}),
            _noop_report,
        )
    )
    for _ in range(1000):
        if resources.get("prof-1", "pod") is not None:
            break
        await asyncio.sleep(0)
    else:
        raise AssertionError("provision() never reached the pod-created point")

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert FakeRunPodClient.instances[-1].terminated == ["pod-1"]
    assert resources.get("prof-1", "pod") is None


async def test_start_returns_connection_details_for_the_recorded_pod(provisioner, resources, repo):
    resources.record("prof-1", "pod", "pod-1", meta={"worker_port": 8100})
    repo.set_plugin_setting(PLUGIN_ID, "worker_token:prof-1", "tok", is_secret=True)

    result = await provisioner.start("prof-1", _noop_report)

    assert result.handle == "prof-1"
    assert result.resource_ref == "pod-1"
    assert result.base_url == "https://pod-1-8100.proxy.runpod.net"
    assert result.worker_token == "tok"
    assert result.ready is True
    # The fake's get_pod says RUNNING already - idempotent, no resume call.
    assert FakeRunPodClient.instances[-1].started == []


async def test_start_resumes_an_exited_pod(provisioner, resources, repo, monkeypatch):
    resources.record("prof-1", "pod", "pod-1", meta={"worker_port": 8100})
    repo.set_plugin_setting(PLUGIN_ID, "worker_token:prof-1", "tok", is_secret=True)

    class ExitedUntilStartedClient(FakeRunPodClient):
        async def get_pod(self, pod_id):
            status = "RUNNING" if pod_id in self.started else "EXITED"
            return Pod(
                id=pod_id, name="", image="", desired_status=status, public_ip=None,
                port_mappings={}, ports=[], cost_per_hr=None, network_volume_id=None,
            )

    monkeypatch.setattr(provisioner_module, "RunPodClient", ExitedUntilStartedClient)

    result = await provisioner.start("prof-1", _noop_report)

    assert FakeRunPodClient.instances[-1].started == ["pod-1"]
    assert result.ready is True


async def test_start_without_a_recorded_pod_is_a_provisioner_error(provisioner):
    with pytest.raises(ComputeProvisionerError, match="No pod recorded"):
        await provisioner.start("prof-1", _noop_report)


async def test_start_without_api_key_raises(provisioner, repo):
    repo._store.pop((PLUGIN_ID, "api_key"))

    with pytest.raises(ComputeProvisionerError):
        await provisioner.start("prof-1", _noop_report)


async def test_stop_stops_without_terminating(provisioner, resources):
    resources.record("prof-1", "pod", "pod-1")

    await provisioner.stop("prof-1")

    assert resources.get("prof-1", "pod") is not None  # stopped, not removed


async def test_terminate_removes_the_pod_record(provisioner, resources, repo):
    resources.record("prof-1", "pod", "pod-1")
    repo.set_plugin_setting(PLUGIN_ID, "worker_token:prof-1", "tok", is_secret=True)

    await provisioner.terminate("prof-1")

    assert resources.get("prof-1", "pod") is None


async def test_values_for_another_attaches_the_volume_recorded_for_the_source(provisioner, resources):
    resources.record("prof-1", "network_volume", "vol-source", meta={"data_center_id": "EU-NL-1"})

    values = await provisioner.values_for_another(
        "prof-1",
        {
            "gpu_type_id": "NVIDIA GeForce RTX 4090",
            "network_volume": NETWORK_VOLUME_CREATE,
            "volume_size_gb": 100,
            "data_center_id": "",
        },
    )

    assert values == {
        "gpu_type_id": "NVIDIA GeForce RTX 4090",
        "network_volume": "vol-source",
        "data_center_id": "EU-NL-1",
    }


async def test_values_for_another_treats_a_missing_volume_choice_as_create_new(provisioner, resources):
    resources.record("prof-1", "network_volume", "vol-source", meta={"data_center_id": "EU-NL-1"})

    values = await provisioner.values_for_another("prof-1", {"gpu_type_id": "NVIDIA GeForce RTX 4090"})

    assert values["network_volume"] == "vol-source"


async def test_values_for_another_keeps_an_explicit_volume_id(provisioner, resources):
    resources.record("prof-1", "network_volume", "vol-recorded", meta={"data_center_id": "EU-NL-1"})
    submitted = {"gpu_type_id": "NVIDIA GeForce RTX 4090", "network_volume": "vol-chosen", "data_center_id": "US-TX-3"}

    assert await provisioner.values_for_another("prof-1", submitted) == submitted


async def test_values_for_another_keeps_no_persistent_storage(provisioner, resources):
    resources.record("prof-1", "network_volume", "vol-recorded", meta={"data_center_id": "EU-NL-1"})
    submitted = {"gpu_type_id": "NVIDIA GeForce RTX 4090", "network_volume": NETWORK_VOLUME_NONE}

    assert await provisioner.values_for_another("prof-1", submitted) == submitted


async def test_values_for_another_refuses_when_no_volume_was_recorded(provisioner):
    with pytest.raises(ComputeProvisionerError, match="prof-1"):
        await provisioner.values_for_another(
            "prof-1", {"gpu_type_id": "NVIDIA GeForce RTX 4090", "network_volume": NETWORK_VOLUME_CREATE}
        )


async def test_the_clone_provisions_onto_the_source_volume_under_its_own_name(provisioner, resources, monkeypatch):
    _fake_live_catalog(monkeypatch)
    FakeRunPodClient.network_volumes = [
        NetworkVolume(id="vol-source", name="models", size_gb=100, data_center_id="EU-NL-1")
    ]
    resources.record("prof-1", "network_volume", "vol-source", meta={"data_center_id": "EU-NL-1"})
    values = await provisioner.values_for_another(
        "prof-1", {"gpu_type_id": "NVIDIA GeForce RTX 4090", "network_volume": NETWORK_VOLUME_CREATE}
    )

    descriptors = await provisioner.describe_fields(values)
    assert {d.key for d in descriptors} == {
        "gpu_type_id",
        "network_volume",
        "data_center_id",
        "allowed_cuda_versions",
        "min_ram_per_gpu_gb",
        "min_vcpu_per_gpu",
        "worker_image",
    }
    await provisioner.provision(ProvisionRequest(profile_name="prof-2", values=values), _noop_report)

    client = FakeRunPodClient.instances[-1]
    assert client.create_network_volume_calls == []
    assert client.create_pod_calls[-1]["network_volume_id"] == "vol-source"
    assert client.create_pod_calls[-1]["data_center_ids"] == ["EU-NL-1"]
    assert resources.get("prof-2", "network_volume").runpod_id == "vol-source"


async def test_describe_fields_gpu_options_put_in_stock_gpus_before_out_of_stock_ones(provisioner, monkeypatch):
    data_centers = [
        LiveDataCenter(
            id="EU-NL-1",
            name="Amsterdam",
            location="Netherlands",
            gpus=[
                GpuAvailability("A-out", "AAA out", "None", 24),
                GpuAvailability("B-low", "BBB low", "Low", 24),
                GpuAvailability("C-high", "CCC high", "High", 24),
                GpuAvailability("D-out", "DDD out", None, 24),
            ],
        )
    ]

    async def _get_catalog(api_key, **kwargs):
        return data_centers

    monkeypatch.setattr(provisioner_module.catalog_client, "get_catalog", _get_catalog)

    fields = await provisioner.describe_fields({"data_center_id": "EU-NL-1"})

    gpu_field = next(f for f in fields if f.key == "gpu_type_id")
    assert [o.value for o in gpu_field.options] == ["B-low", "C-high", "A-out", "D-out"]
    labels = {o.value: [(b.label, b.tone) for b in o.badges][-1] for o in gpu_field.options}
    assert labels["A-out"] == labels["D-out"] == ("Out of stock", "danger")
    assert labels["B-low"] == ("Low stock", "danger")
    assert gpu_field.default == "B-low"


async def test_provision_of_an_out_of_stock_gpu_with_automatic_data_center_raises_a_capacity_error(
    provisioner, monkeypatch
):
    _fake_multi_stock_catalog(monkeypatch, [("US-TX-3", "None"), ("EU-NL-1", "None")])

    async def _raise(self, **kwargs):
        raise RunPodPlacementError(400, "There are no longer any instances available with the requested specifications.")

    monkeypatch.setattr(FakeRunPodClient, "create_pod", _raise)

    with pytest.raises(ComputeCapacityError):
        await provisioner.provision(
            ProvisionRequest(profile_name="prof-1", values={"gpu_type_id": "NVIDIA GeForce RTX 4090"}), _noop_report
        )

    client = FakeRunPodClient.instances[-1]
    assert client.create_network_volume_calls[-1]["data_center_id"] == "EU-NL-1"


async def test_status_passes_the_pods_rate_and_start_time_through(provisioner, resources, repo, monkeypatch):
    resources.record("prof-1", "pod", "pod-1", meta={"worker_port": 8100})
    repo.set_plugin_setting(PLUGIN_ID, "worker_token:prof-1", "tok", is_secret=True)

    class PricedClient(FakeRunPodClient):
        async def get_pod(self, pod_id):
            return Pod(
                id=pod_id, name="", image="", desired_status="RUNNING", public_ip="1.2.3.4",
                port_mappings={}, ports=[], cost_per_hr=0.69, network_volume_id=None,
                last_started_at="2026-06-01T12:02:00Z",
            )

    monkeypatch.setattr(provisioner_module, "RunPodClient", PricedClient)

    status = await provisioner.status("prof-1")

    assert status.price_per_hour == 0.69
    assert status.started_at.isoformat() == "2026-06-01T12:02:00+00:00"
