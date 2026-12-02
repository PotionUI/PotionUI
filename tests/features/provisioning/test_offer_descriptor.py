from fastapi.testclient import TestClient

from src.features.provisioning.retry import RETRY_KEYS
from src.features.provisioning.contracts import (
    ComputeFieldBadgeV1,
    ComputeFieldColumnV1,
    ComputeFieldDescriptorV1,
    ComputeFieldGroupV1,
    ComputeFieldOptionV1,
)
from src.platform.security.current_user import get_current_active_user
from src.platform.security.user import AccountType
from tests.features.provisioning.test_operations import FakeProvisioner
from tests.features.provisioning.test_routes import _make_client, _user


class _OffersProvisioner(FakeProvisioner):
    async def describe_fields(self, values=None):
        return [
            ComputeFieldDescriptorV1(
                key="gpu_type_id",
                label="GPU",
                type="select",
                required=True,
                display="offers",
                columns=[
                    ComputeFieldColumnV1("gpu", "GPU"),
                    ComputeFieldColumnV1("vram_gb", "VRAM", "gb"),
                    ComputeFieldColumnV1("price", "Price", "money_hr"),
                    ComputeFieldColumnV1("stock", "Availability", "bogus"),
                ],
                groups=[
                    ComputeFieldGroupV1("in_stock", "In stock"),
                    ComputeFieldGroupV1("out_of_stock", "Out of stock", "Can wait for capacity"),
                ],
                options=[
                    ComputeFieldOptionV1(
                        value="rtx-4090",
                        label="RTX 4090",
                        badges=[ComputeFieldBadgeV1("24 GB")],
                        cells={"gpu": "RTX 4090", "vram_gb": 24, "price": 0.34, "stock": "high"},
                        group="in_stock",
                    ),
                    ComputeFieldOptionV1(value="plain", label="Plain"),
                ],
            ),
            ComputeFieldDescriptorV1(key="min_ram", label="RAM", type="number", group="advanced"),
        ]


def _fields(provisioner):
    app, *_ = _make_client(provisioner=provisioner)
    app.dependency_overrides[get_current_active_user] = lambda: _user(AccountType.ADMIN)
    response = TestClient(app).post("/api/admin/provisioning/providers/fake/fields", json={"values": {}})
    assert response.status_code == 200
    return response.json()["data"]["fields"]


def test_offers_descriptor_reaches_the_client_with_columns_groups_and_cells():
    fields = {f["key"]: f for f in _fields(_OffersProvisioner())}
    gpu, ram = fields["gpu_type_id"], fields["min_ram"]

    assert gpu["display"] == "offers"
    assert gpu["columns"] == [
        {"key": "gpu", "label": "GPU", "kind": "text"},
        {"key": "vram_gb", "label": "VRAM", "kind": "gb"},
        {"key": "price", "label": "Price", "kind": "money_hr"},
        {"key": "stock", "label": "Availability", "kind": "text"},
    ]
    assert gpu["groups"] == [
        {"key": "in_stock", "label": "In stock", "detail": None},
        {"key": "out_of_stock", "label": "Out of stock", "detail": "Can wait for capacity"},
    ]
    assert gpu["options"][0]["cells"] == {"gpu": "RTX 4090", "vram_gb": 24, "price": 0.34, "stock": "high"}
    assert gpu["options"][0]["group"] == "in_stock"
    assert ram["group"] == "advanced"


def test_a_descriptor_without_offer_metadata_serialises_exactly_as_before():
    gpu = next(f for f in _fields(_OffersProvisioner()) if f["key"] == "gpu_type_id")
    plain = gpu["options"][1]
    assert plain == {"value": "plain", "label": "Plain", "detail": None, "badges": []}

    fields = _fields(FakeProvisioner())
    for data in (f for f in fields if f["key"] not in RETRY_KEYS):
        assert not {"display", "columns", "groups", "group"} & data.keys()
        for option in data["options"] or []:
            assert not {"cells", "group"} & option.keys()


def test_retry_fields_are_grouped_as_advanced():
    fields = _fields(FakeProvisioner())
    retry = [f for f in fields if f["key"] in RETRY_KEYS]
    assert len(retry) == 3
    assert {f["group"] for f in retry} == {"advanced"}
