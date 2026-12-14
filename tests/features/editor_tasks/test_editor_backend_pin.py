import numpy as np
import pytest

from tests.features.editor_tasks.parts_support import (
    UPSCALE,
    build_parts_manager,
    gradient,
    settle_part,
    until,
    upscale_body,
)
from tests.features.editor_tasks.run_support import USER, body, build_manager, make_edit, make_users


def pinned_setup(preset, backend):
    setup = {"preset_id": preset, "mode": "editor:edit", "form_data": {"steps": 20}}
    if backend is not None:
        setup["backend"] = backend
    return setup


@pytest.fixture
def single(mock_db, tmp_path):
    make_users()
    manager, fakes = build_manager(tmp_path)
    return manager, fakes, make_edit().id


@pytest.fixture
def upscaling(mock_db, tmp_path):
    make_users()
    manager, fakes, tasks = build_parts_manager(tmp_path, {"UP-SCALE": UPSCALE})
    gradient(1024, 1024).save(fakes.files["picture"])
    return manager, fakes, make_edit().id


@pytest.mark.asyncio
async def test_a_single_run_submits_with_the_backend_of_its_setup(single):
    manager, fakes, edit_id = single

    await manager.start(USER, "edit_region", body(edit_id, setup=pinned_setup("A-CROP", "Main GPU")))

    assert [request.backend for request in fakes.requests] == ["Main GPU"]


@pytest.mark.asyncio
async def test_a_run_without_a_backend_submits_without_one(single):
    manager, fakes, edit_id = single

    await manager.start(USER, "edit_region", body(edit_id))

    assert [request.backend for request in fakes.requests] == [None]


@pytest.mark.asyncio
async def test_every_part_of_a_multi_part_run_keeps_the_backend(upscaling):
    manager, fakes, edit_id = upscaling

    await manager.start(
        USER, "upscale", upscale_body(edit_id, scale=4, setup=pinned_setup("UP-SCALE", "Main GPU"))
    )
    await settle_part(manager, fakes, "g1", results=[np.zeros((4, 4, 3), dtype=np.uint8)], size=(4, 4))
    await until(lambda: len(fakes.requests) == 2)

    assert [request.backend for request in fakes.requests] == ["Main GPU", "Main GPU"]
