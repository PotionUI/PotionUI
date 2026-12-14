import json

import httpx
import pytest

from backend import catalog_client
from backend.catalog_client import (
    DEFAULT_CATALOG_URL,
    RunPodCatalogError,
    fetch_catalog,
    get_catalog,
)

CATALOG_PAYLOAD = {
    "gpus": [
        {
            "id": "NVIDIA GeForce RTX 4090",
            "name": "RTX 4090",
            "pool": "ADA_24",
            "manufacturer": "NVIDIA",
            "memory": 24,
            "secure": True,
            "community": True,
            "price": {"secure": 0.44, "community": 0.31},
            "maxCount": {"secure": 8, "community": 4},
            "availability": "HIGH",
            "dataCenters": [
                {"id": "US-TX-3", "name": "US Texas 3", "availability": "HIGH"},
                {"id": "EU-RO-1", "name": "EU Romania 1", "availability": "MEDIUM"},
            ],
        },
        {
            "id": "NVIDIA H100 80GB HBM3",
            "name": "H100 80GB",
            "pool": None,
            "manufacturer": "NVIDIA",
            "memory": 80,
            "secure": True,
            "community": False,
            "price": {"secure": 2.69, "community": 0.0},
            "maxCount": {"secure": 8, "community": 0},
            "availability": "NONE",
            "dataCenters": [{"id": "US-TX-3", "name": "US Texas 3", "availability": "NONE"}],
        },
        {
            "id": "NVIDIA RTX A4500",
            "name": "RTX A4500",
            "pool": None,
            "manufacturer": "NVIDIA",
            "memory": 20,
            "secure": True,
            "community": False,
            "price": {"secure": 0.19, "community": 0.0},
            "maxCount": {"secure": 4, "community": 0},
            "availability": "NONE",
        },
    ]
}


@pytest.fixture(autouse=True)
def _reset_cache():
    catalog_client.reset_cache()
    yield
    catalog_client.reset_cache()
    catalog_client._clock = __import__("time").monotonic


def _transport(handler):
    return httpx.MockTransport(handler)


async def test_fetch_catalog_sends_bearer_auth_and_a_single_get_to_the_v2_catalog():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=CATALOG_PAYLOAD)

    result = await fetch_catalog("super-secret-key", transport=_transport(handler))

    assert len(calls) == 1
    assert calls[0].method == "GET"
    assert DEFAULT_CATALOG_URL == "https://api.runpod.io/v2/catalog/gpus"
    assert calls[0].url.copy_with(query=None) == httpx.URL(DEFAULT_CATALOG_URL)
    assert calls[0].headers.get("authorization") == "Bearer super-secret-key"
    assert "api_key" not in calls[0].url.params
    assert len(result) == 2


async def test_fetch_catalog_scopes_availability_to_secure_cloud_pods():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=CATALOG_PAYLOAD)

    await fetch_catalog("key", transport=_transport(handler))

    params = calls[0].url.params
    assert params["include"] == "AVAILABILITY"
    assert params["product"] == "POD"
    assert params["cloud"] == "SECURE"


async def test_fetch_catalog_inverts_gpus_into_data_centers_with_memory_and_stock():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=CATALOG_PAYLOAD)

    result = await fetch_catalog("key", transport=_transport(handler))

    tx = next(dc for dc in result if dc.id == "US-TX-3")
    assert tx.name == "US Texas 3"
    rtx = next(g for g in tx.gpus if g.gpu_type_id == "NVIDIA GeForce RTX 4090")
    assert rtx.memory_gb == 24
    assert rtx.stock_status == "High"
    assert rtx.gpu_type_display_name == "RTX 4090"
    h100 = next(g for g in tx.gpus if g.gpu_type_id == "NVIDIA H100 80GB HBM3")
    assert h100.stock_status == "None"
    assert h100.memory_gb == 80

    ro = next(dc for dc in result if dc.id == "EU-RO-1")
    assert [g.stock_status for g in ro.gpus] == ["Medium"]


async def test_fetch_catalog_surfaces_the_error_detail_on_http_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401, json={"title": "Unauthorized", "status": 401, "detail": "missing bearer token"}
        )

    with pytest.raises(RunPodCatalogError, match="missing bearer token"):
        await fetch_catalog("key", transport=_transport(handler))


async def test_fetch_catalog_raises_on_server_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    with pytest.raises(RunPodCatalogError):
        await fetch_catalog("key", transport=_transport(handler))


async def test_fetch_catalog_raises_on_connection_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(RunPodCatalogError):
        await fetch_catalog("key", transport=_transport(handler))


async def test_fetch_catalog_rejects_a_catalog_with_no_data_centers():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"gpus": []})

    with pytest.raises(RunPodCatalogError, match="no data centers"):
        await fetch_catalog("rejected-key", transport=_transport(handler))


async def test_get_catalog_caches_within_the_ttl_window():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=CATALOG_PAYLOAD)

    fake_now = [1000.0]
    catalog_client._clock = lambda: fake_now[0]

    await get_catalog("key", transport=_transport(handler))
    fake_now[0] += 10.0
    await get_catalog("key", transport=_transport(handler))

    assert len(calls) == 1


async def test_get_catalog_refetches_after_the_ttl_expires():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=CATALOG_PAYLOAD)

    fake_now = [1000.0]
    catalog_client._clock = lambda: fake_now[0]

    await get_catalog("key", transport=_transport(handler))
    fake_now[0] += 61.0
    await get_catalog("key", transport=_transport(handler))

    assert len(calls) == 2


async def test_get_catalog_keys_the_cache_by_api_key():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=CATALOG_PAYLOAD)

    fake_now = [1000.0]
    catalog_client._clock = lambda: fake_now[0]

    await get_catalog("key-one", transport=_transport(handler))
    await get_catalog("key-two", transport=_transport(handler))

    assert len(calls) == 2


SPEC_PAYLOAD = {
    "data": {
        "gpuTypes": [
            {
                "id": "NVIDIA GeForce RTX 4090",
                "all": {"minMemory": 31, "minVcpu": 8},
                "dc0": {"minMemory": 62, "minVcpu": 16},
                "dc1": None,
            },
            {"id": "NVIDIA RTX A4500", "all": None, "dc0": None, "dc1": None},
        ]
    }
}


async def test_fetch_gpu_specs_maps_ram_and_vcpu_per_data_center():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=SPEC_PAYLOAD)

    specs = await catalog_client.fetch_gpu_specs(
        "k", ["EU-NL-1", "US-TX-3"], transport=httpx.MockTransport(handler)
    )

    assert specs == {
        ("NVIDIA GeForce RTX 4090", None): catalog_client.GpuSpec(ram_gb=31, vcpu=8),
        ("NVIDIA GeForce RTX 4090", "EU-NL-1"): catalog_client.GpuSpec(ram_gb=62, vcpu=16),
    }
    assert calls[0].headers["authorization"] == "Bearer k"
    assert 'dataCenterId: "EU-NL-1"' in json.loads(calls[0].content)["query"]


async def test_fetch_gpu_specs_raises_a_catalog_error_on_http_failure():
    transport = httpx.MockTransport(lambda request: httpx.Response(500, json={"error": "boom"}))

    with pytest.raises(RunPodCatalogError):
        await catalog_client.fetch_gpu_specs("k", ["EU-NL-1"], transport=transport)


async def test_fetch_catalog_reads_the_secure_price():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=CATALOG_PAYLOAD))

    data_centers = await fetch_catalog("k", transport=transport)

    rtx = next(g for dc in data_centers for g in dc.gpus if g.gpu_type_id == "NVIDIA GeForce RTX 4090")
    assert rtx.price_per_hr == 0.44


async def test_fetch_catalog_keeps_a_gpu_with_no_data_centers_as_unplaced_out_of_stock():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=CATALOG_PAYLOAD)

    result = await fetch_catalog("key", transport=_transport(handler))

    assert [g.gpu_type_id for g in catalog_client.unplaced_gpus(result)] == ["NVIDIA RTX A4500"]
    a4500 = catalog_client.unplaced_gpus(result)[0]
    assert (a4500.stock_status, a4500.memory_gb, a4500.price_per_hr) == ("None", 20, 0.19)
    assert all(g.gpu_type_id != "NVIDIA RTX A4500" for dc in result for g in dc.gpus)


async def test_fetch_catalog_accepts_a_catalog_where_every_gpu_is_unplaced():
    payload = {"gpus": [{"id": "g", "name": "G", "memory": 24, "availability": "NONE"}]}

    result = await fetch_catalog("key", transport=_transport(lambda request: httpx.Response(200, json=payload)))

    assert list(result) == []
    assert [g.gpu_type_id for g in catalog_client.unplaced_gpus(result)] == ["g"]


async def test_get_catalog_cache_keeps_the_unplaced_gpus():
    payload = CATALOG_PAYLOAD

    first = await get_catalog("key", transport=_transport(lambda request: httpx.Response(200, json=payload)))
    second = await get_catalog("key", transport=_transport(lambda request: httpx.Response(500)))

    assert [g.gpu_type_id for g in catalog_client.unplaced_gpus(second)] == ["NVIDIA RTX A4500"]
    assert first is second


def _gpu(gpu_id, **extra):
    return {"id": gpu_id, "name": gpu_id, "memory": 24, "availability": "NONE", **extra}


async def test_fetch_catalog_follows_the_cursor_and_merges_every_page():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        if "cursor" not in request.url.params:
            return httpx.Response(
                200,
                json={
                    "gpus": [_gpu("a", dataCenters=[{"id": "DC-1", "availability": "HIGH"}])],
                    "pagination": {"hasNextPage": True, "nextCursor": "c2"},
                },
            )
        return httpx.Response(
            200,
            json={
                "gpus": [_gpu("b", dataCenters=[{"id": "DC-1", "availability": "LOW"}])],
                "pagination": {"hasNextPage": False, "nextCursor": None},
            },
        )

    result = await fetch_catalog("key", transport=_transport(handler))

    assert [g.gpu_type_id for g in result[0].gpus] == ["a", "b"]
    assert len(seen) == 2
    assert seen[0]["limit"] == "100" and "cursor" not in seen[0]
    assert seen[1]["cursor"] == "c2"


async def test_fetch_catalog_stops_at_the_page_cap_when_the_server_never_finishes():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            200,
            json={
                "gpus": [_gpu(f"g{len(calls)}", secure=True)],
                "pagination": {"hasNextPage": True, "nextCursor": "again"},
            },
        )

    result = await fetch_catalog("key", transport=_transport(handler))

    assert len(calls) == catalog_client.MAX_CATALOG_PAGES
    assert len(catalog_client.unplaced_gpus(result)) == catalog_client.MAX_CATALOG_PAGES


async def test_fetch_catalog_raises_when_a_later_page_fails():
    def handler(request: httpx.Request) -> httpx.Response:
        if "cursor" in request.url.params:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(
            200,
            json={"gpus": [_gpu("a", secure=True)], "pagination": {"hasNextPage": True, "nextCursor": "c2"}},
        )

    with pytest.raises(RunPodCatalogError):
        await fetch_catalog("key", transport=_transport(handler))


async def test_fetch_catalog_skips_gpus_that_cannot_be_rented_on_secure_cloud():
    payload = {
        "gpus": [
            _gpu("community", secure=False, maxCount={"community": 6, "secure": 0}),
            _gpu("no-secure-capacity", maxCount={"community": 6, "secure": 0}),
            _gpu("a5000", secure=True, maxCount={"community": 4, "secure": 10}),
            _gpu("b300-pc", secure=True, availability="LOW", maxCount={"secure": 8}),
        ]
    }

    result = await fetch_catalog("key", transport=_transport(lambda request: httpx.Response(200, json=payload)))

    unplaced = catalog_client.unplaced_gpus(result)
    assert [g.gpu_type_id for g in unplaced] == ["a5000", "b300-pc"]
    assert {g.stock_status for g in unplaced} == {"None"}
