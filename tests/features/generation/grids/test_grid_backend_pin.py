import pytest

from src.features.generation.grids.dto import CreateGridRequest
from tests.features.generation.grids.conftest import axis, base_request


def body(**request_overrides):
    return CreateGridRequest(
        request=base_request(**request_overrides),
        x_axis=axis("sampler", ["a", "b", "c"]),
        y_axis=axis("steps", [10, 20]),
        lock_seed=False,
    )


@pytest.mark.asyncio
async def test_every_cell_carries_the_backend_the_grid_was_pinned_to(harness):
    await harness.service.create(harness.users["u1"], body(backend="b1"))

    assert len(harness.submitted) == 6
    assert {s["request"].backend for s in harness.submitted} == {"b1"}


@pytest.mark.asyncio
async def test_a_grid_without_a_backend_submits_cells_without_one(harness):
    await harness.service.create(harness.users["u1"], body())

    assert {s["request"].backend for s in harness.submitted} == {None}


@pytest.mark.asyncio
async def test_the_pin_is_stored_with_the_grid_and_retried_cells_keep_it(harness):
    grid = await harness.service.create(harness.users["u1"], body(backend="b1"))
    for number in range(6):
        harness.set_status(f"gen-{number:03d}", "completed")
    harness.set_status("gen-001", "failed")
    first_batch = len(harness.submitted)

    assert harness.grids.get(grid["id"]).base_request["backend"] == "b1"
    await harness.service.retry_failed(grid["id"], harness.users["u1"])

    retried = harness.submitted[first_batch:]
    assert retried
    assert {s["request"].backend for s in retried} == {"b1"}
