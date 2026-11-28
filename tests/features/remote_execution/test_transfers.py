import asyncio

import pytest

from src.features.remote_execution.transfers import RemotePushTracker


@pytest.mark.asyncio
async def test_a_backend_is_pushing_only_while_its_upload_runs():
    tracker = RemotePushTracker()
    release = asyncio.Event()

    async def upload():
        await release.wait()

    task = tracker.track("backend-1", upload())

    assert tracker.is_pushing_to("backend-1") is True
    assert tracker.is_pushing_to("backend-2") is False

    release.set()
    await task
    await asyncio.sleep(0)

    assert tracker.is_pushing_to("backend-1") is False


@pytest.mark.asyncio
async def test_a_failed_upload_stops_counting_and_other_uploads_keep_the_backend_busy():
    tracker = RemotePushTracker()
    release = asyncio.Event()

    async def failing():
        raise RuntimeError("worker went away")

    async def long_running():
        await release.wait()

    failed = tracker.track("backend-1", failing())
    running = tracker.track("backend-1", long_running())
    await asyncio.gather(failed, return_exceptions=True)
    await asyncio.sleep(0)

    assert tracker.is_pushing_to("backend-1") is True

    release.set()
    await running
    await asyncio.sleep(0)

    assert tracker.is_pushing_to("backend-1") is False
