"""`ComputeStatusMonitor.tick()` against the same fakes as `test_operations`:
the heartbeat that makes a pod paused in the provider's console show up here
- and stop being routed to - without anyone clicking refresh.
"""

import asyncio

import pytest

from src.features.provisioning.contracts import ComputeProvisionerError, ComputeStatus
from src.features.provisioning.monitor import (
    DEFAULT_INTERVAL_SECONDS,
    MIN_INTERVAL_SECONDS,
    ComputeStatusMonitor,
    resolve_interval,
)

from src.features.provisioning import operations

from tests.features.provisioning.test_operations import (
    Collaborators,
    FakeProvisioner,
    ProvisionProgress,
    _HangingStartProvisioner,
    _seed_remote_backend,
    _stopped_row,
)


def _monitor(c: Collaborators, **kwargs) -> ComputeStatusMonitor:
    return ComputeStatusMonitor(c.registry, c.repository, c.backend_registry, c.hub, c.jobs, **kwargs)


async def _running_row(c: Collaborators):
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")
    row = await c.provision_and_wait()
    assert row.status == "running"
    assert c.backend().enabled is True
    c.hub.messages.clear()
    return row


async def test_running_to_stopped_disables_the_backend_and_broadcasts_once():
    c = Collaborators()
    row = await _running_row(c)
    c.provisioner.status_state = "stopped"
    c.provisioner.status_detail = "Pod pod-1 is EXITED (stopped)"

    await _monitor(c).tick()

    fresh = c.repository.get_by_id(row.id)
    assert fresh.status == "stopped"
    assert fresh.status_detail == "Pod pod-1 is EXITED (stopped)"
    assert fresh.status_checked_at is not None
    assert c.backend().enabled is False
    assert c.backend().base_url == "https://fake-worker:8100"  # disabled, not disconnected
    assert [r["status"] for r in c.hub.rows()] == ["stopped"]


@pytest.mark.parametrize("state", ["missing", "failed"])
async def test_missing_or_failed_disables_the_backend_too(state):
    c = Collaborators()
    await _running_row(c)
    c.provisioner.status_state = state

    await _monitor(c).tick()

    assert c.backend().enabled is False


async def test_unreachable_does_not_disable_the_backend():
    c = Collaborators()
    await _running_row(c)
    c.provisioner.status_state = "unreachable"

    await _monitor(c).tick()

    assert c.backend().enabled is True
    assert [r["status"] for r in c.hub.rows()] == ["unreachable"]


async def test_no_broadcast_and_no_backend_change_when_nothing_changed():
    c = Collaborators()
    row = await _running_row(c)
    c.provisioner.status_detail = "Worker is up"
    c.repository.update_status(row.id, "running", detail="Worker is up")

    await _monitor(c).tick()
    await _monitor(c).tick()

    assert c.hub.messages == []
    assert c.backend().enabled is True
    assert c.repository.get_by_id(row.id).status_checked_at is not None  # still stamped every tick


async def test_stopped_to_running_broadcasts_but_does_not_enable_the_backend():
    c = Collaborators()
    row = await _running_row(c)
    c.provisioner.status_state = "stopped"
    await _monitor(c).tick()
    assert c.backend().enabled is False
    c.hub.messages.clear()

    c.provisioner.status_state = "running"
    await _monitor(c).tick()

    assert c.repository.get_by_id(row.id).status == "running"
    assert c.backend().enabled is False  # operator intent - the UI offers "Enable backend"
    assert [r["status"] for r in c.hub.rows()] == ["running"]


class _BrokenProvisioner(FakeProvisioner):
    async def status(self, handle):
        raise ComputeProvisionerError("RunPod API error 429: rate limited")


async def test_provider_error_marks_unknown_with_the_message_and_the_loop_survives():
    c = Collaborators()
    row = await _running_row(c)
    c.registry._provisioners["fake"] = _BrokenProvisioner()

    monitor = _monitor(c)
    await monitor.tick()
    await monitor.tick()

    fresh = c.repository.get_by_id(row.id)
    assert fresh.status == "unknown"
    assert fresh.status_detail == "RunPod API error 429: rate limited"
    assert c.backend().enabled is True  # unknown is not a reason to stop routing
    assert [r["status"] for r in c.hub.rows()] == ["unknown"]


class _ExplodingProvisioner(FakeProvisioner):
    async def status(self, handle):
        raise RuntimeError("bug in the plugin")


async def test_unexpected_exception_marks_unknown_and_the_loop_survives():
    c = Collaborators()
    row = await _running_row(c)
    c.registry._provisioners["fake"] = _ExplodingProvisioner()

    await _monitor(c).tick()

    assert c.repository.get_by_id(row.id).status == "unknown"
    assert c.repository.get_by_id(row.id).status_detail == "bug in the plugin"


class _SlowProvisioner(FakeProvisioner):
    async def status(self, handle):
        await asyncio.sleep(10)
        return ComputeStatus(state="running")


async def test_status_call_timeout_marks_unknown():
    c = Collaborators()
    row = await _running_row(c)
    c.registry._provisioners["fake"] = _SlowProvisioner()

    await _monitor(c, call_timeout_seconds=0.01).tick()

    fresh = c.repository.get_by_id(row.id)
    assert fresh.status == "unknown"
    assert "timed out" in fresh.status_detail


class _HangingProvisioner(FakeProvisioner):
    async def provision(self, request, report):
        await report(ProvisionProgress(stage="creating", message="Requesting pod"))
        await asyncio.Event().wait()

    async def status(self, handle):
        raise AssertionError("status() must not be asked about a row still provisioning")


async def test_rows_with_a_running_job_are_skipped():
    c = Collaborators(_HangingProvisioner())
    await _seed_remote_backend(c.backend_registry)
    row = await c.provision()
    await asyncio.sleep(0)
    c.hub.messages.clear()

    await _monitor(c).tick()

    assert c.repository.get_by_id(row.id).status == "provisioning"
    assert c.hub.messages == []
    await c.jobs.cancel(row.id)


async def test_starting_rows_with_a_running_job_are_skipped():
    c = Collaborators(_HangingStartProvisioner())
    row = await _stopped_row(c)
    await operations.start_compute(c.registry, c.repository, c.backend_registry, c.hub, c.jobs, row.id)
    await asyncio.sleep(0)
    c.hub.messages.clear()
    c.provisioner.status_state = "stopped"  # what the provider would say mid-resume

    await _monitor(c).tick()

    assert c.repository.get_by_id(row.id).status == "starting"
    assert c.hub.messages == []
    await c.jobs.cancel(row.id)


async def test_a_starting_row_with_no_job_behind_it_is_asked_about_not_failed():
    """The process died mid-start: the resource exists, so the provider's
    answer is the truth - and the backend still is not re-enabled, since only
    the operator's own start does that."""
    c = Collaborators()
    row = await _stopped_row(c)
    c.repository.update_status(row.id, "starting", detail="Starting")
    c.provisioner.status_state = "running"
    c.provisioner.status_detail = "Pod pod-1 RUNNING, worker answered"

    await _monitor(c).tick()

    fresh = c.repository.get_by_id(row.id)
    assert fresh.status == "running"
    assert fresh.status_detail == "Pod pod-1 RUNNING, worker answered"
    assert c.backend().enabled is False
    assert [r["status"] for r in c.hub.rows()] == ["running"]


async def test_a_provisioning_row_with_no_job_behind_it_is_failed():
    """The process died mid-bring-up: nothing will ever finish that row."""
    c = Collaborators()
    await _seed_remote_backend(c.backend_registry)
    row = c.repository.create(
        provider_id="fake", handle="", profile_name="orphan", status="provisioning", backend_id="remote-1",
    )

    await _monitor(c).tick()

    fresh = c.repository.get_by_id(row.id)
    assert fresh.status == "failed"
    assert "restart" in fresh.status_detail
    assert [r["status"] for r in c.hub.rows()] == ["failed"]


async def test_unregistered_provider_marks_unknown():
    c = Collaborators()
    row = await _running_row(c)
    c.registry._provisioners.clear()

    await _monitor(c).tick()

    fresh = c.repository.get_by_id(row.id)
    assert fresh.status == "unknown"
    assert "fake" in fresh.status_detail


async def test_start_and_stop_run_the_loop():
    c = Collaborators()
    row = await _running_row(c)
    c.provisioner.status_state = "stopped"
    monitor = _monitor(c, interval_seconds=60)

    monitor.start()
    await asyncio.sleep(0.05)
    await monitor.stop()

    assert c.repository.get_by_id(row.id).status == "stopped"
    assert c.backend().enabled is False


class _FakeSettings:
    def __init__(self, value):
        self.value = value

    def get_setting(self, key, default=None):
        return self.value if self.value is not None else default


def test_resolve_interval_reads_the_setting_and_clamps_to_the_floor():
    assert resolve_interval(None) == DEFAULT_INTERVAL_SECONDS
    assert resolve_interval(_FakeSettings(None)) == DEFAULT_INTERVAL_SECONDS
    assert resolve_interval(_FakeSettings(30)) == 30
    assert resolve_interval(_FakeSettings("45")) == 45
    assert resolve_interval(_FakeSettings(1)) == MIN_INTERVAL_SECONDS
    assert resolve_interval(_FakeSettings("garbage")) == DEFAULT_INTERVAL_SECONDS


class _KeyedSettings:
    def __init__(self, minutes):
        self.minutes = minutes

    def get_setting(self, key, default=None):
        if key == "provisioning.idle_stop_minutes":
            return self.minutes
        return default


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, minutes):
        self.now += minutes * 60


class _Load:
    def __init__(self, queued=0, running=0):
        self.queued = queued
        self.running = running

    def __call__(self, backend_id):
        return {"queued": self.queued, "running": self.running}


def _idle_monitor(c, minutes, load, clock):
    return _monitor(c, settings=_KeyedSettings(minutes), load_source=load, clock=clock)


async def test_idle_stop_is_off_when_the_setting_is_zero():
    c = Collaborators()
    row = await _running_row(c)
    clock = _Clock()
    monitor = _idle_monitor(c, 0, _Load(), clock)

    await monitor.tick()
    clock.advance(10_000)
    await monitor.tick()

    assert c.provisioner.stopped == []
    assert c.repository.get_by_id(row.id).status == "running"


async def test_idle_for_less_than_the_limit_is_not_stopped():
    c = Collaborators()
    await _running_row(c)
    clock = _Clock()
    monitor = _idle_monitor(c, 10, _Load(), clock)

    await monitor.tick()
    clock.advance(9)
    await monitor.tick()

    assert c.provisioner.stopped == []


async def test_idle_past_the_limit_stops_the_compute_exactly_once():
    c = Collaborators()
    row = await _running_row(c)
    clock = _Clock()
    monitor = _idle_monitor(c, 10, _Load(), clock)

    await monitor.tick()
    clock.advance(10)
    await monitor.tick()
    c.provisioner.status_state = "stopped"
    clock.advance(10)
    await monitor.tick()
    await monitor.tick()

    assert len(c.provisioner.stopped) == 1
    assert c.repository.get_by_id(row.id).status == "stopped"
    assert c.backend().enabled is False


@pytest.mark.parametrize("busy", [{"queued": 1}, {"running": 1}])
async def test_work_appearing_resets_the_idle_clock(busy):
    c = Collaborators()
    await _running_row(c)
    clock = _Clock()
    load = _Load()
    monitor = _idle_monitor(c, 10, load, clock)

    await monitor.tick()
    clock.advance(9)
    load.queued, load.running = busy.get("queued", 0), busy.get("running", 0)
    await monitor.tick()
    load.queued = load.running = 0
    await monitor.tick()
    clock.advance(9)
    await monitor.tick()
    assert c.provisioner.stopped == []

    clock.advance(10)
    await monitor.tick()
    assert len(c.provisioner.stopped) == 1


async def test_non_running_rows_are_never_idle_stopped():
    c = Collaborators()
    row = await _running_row(c)
    c.provisioner.status_state = "unreachable"
    clock = _Clock()
    monitor = _idle_monitor(c, 1, _Load(), clock)

    await monitor.tick()
    clock.advance(100)
    await monitor.tick()

    assert c.repository.get_by_id(row.id).status == "unreachable"
    assert c.provisioner.stopped == []


async def test_without_a_load_source_nothing_is_stopped():
    c = Collaborators()
    await _running_row(c)
    clock = _Clock()
    monitor = _monitor(c, settings=_KeyedSettings(1), clock=clock)

    await monitor.tick()
    clock.advance(100)
    await monitor.tick()

    assert c.provisioner.stopped == []


class _Transfers:
    def __init__(self, active=False):
        self.active = active

    def __call__(self, backend_id):
        return self.active


async def test_a_transfer_in_progress_keeps_the_compute_from_being_idle_stopped():
    c = Collaborators()
    await _running_row(c)
    clock = _Clock()
    transfers = _Transfers(active=True)
    monitor = _monitor(
        c, settings=_KeyedSettings(10), load_source=_Load(), transfer_source=transfers, clock=clock
    )

    await monitor.tick()
    clock.advance(10_000)
    await monitor.tick()

    assert c.provisioner.stopped == []


async def test_the_idle_clock_restarts_when_the_transfer_ends():
    c = Collaborators()
    row = await _running_row(c)
    clock = _Clock()
    transfers = _Transfers(active=True)
    monitor = _monitor(
        c, settings=_KeyedSettings(10), load_source=_Load(), transfer_source=transfers, clock=clock
    )

    await monitor.tick()
    clock.advance(500)
    await monitor.tick()
    transfers.active = False
    await monitor.tick()
    clock.advance(9)
    await monitor.tick()
    assert c.provisioner.stopped == []

    clock.advance(1)
    await monitor.tick()

    assert len(c.provisioner.stopped) == 1
    assert c.repository.get_by_id(row.id).status == "stopped"


async def test_a_failing_transfer_source_is_never_treated_as_idle():
    c = Collaborators()
    await _running_row(c)
    clock = _Clock()

    def broken(backend_id):
        raise RuntimeError("tracker unavailable")

    monitor = _monitor(
        c, settings=_KeyedSettings(1), load_source=_Load(), transfer_source=broken, clock=clock
    )

    await monitor.tick()
    clock.advance(100)
    await monitor.tick()

    assert c.provisioner.stopped == []


async def test_without_a_transfer_source_idle_stop_behaves_as_before():
    c = Collaborators()
    await _running_row(c)
    clock = _Clock()
    monitor = _idle_monitor(c, 10, _Load(), clock)

    await monitor.tick()
    clock.advance(10)
    await monitor.tick()

    assert len(c.provisioner.stopped) == 1


class _FailingStopProvisioner(FakeProvisioner):
    async def stop(self, handle):
        if handle == self.failing_handle:
            raise ComputeProvisionerError("stop refused")
        await super().stop(handle)


async def test_a_stop_failure_does_not_block_other_rows_and_retries_later():
    provisioner = _FailingStopProvisioner()
    c = Collaborators(provisioner)
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")
    await _seed_remote_backend(c.backend_registry, backend_id="remote-2", name="Second")
    first = await c.provision_and_wait()
    second = await c.provision_and_wait(backend_id="remote-2")
    provisioner.failing_handle = first.handle
    assert first.handle != second.handle
    clock = _Clock()
    monitor = _idle_monitor(c, 5, _Load(), clock)

    await monitor.tick()
    clock.advance(5)
    await monitor.tick()

    assert provisioner.stopped == [second.handle]
    assert c.repository.get_by_id(first.id).status == "running"
    assert c.repository.get_by_id(second.id).status == "stopped"

    provisioner.failing_handle = None
    await monitor.tick()

    assert provisioner.stopped == [second.handle, first.handle]
