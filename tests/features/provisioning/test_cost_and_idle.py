import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from src.features.provisioning import operations
from src.features.provisioning.contracts import ComputeStatus, ProvisionResult
from src.features.provisioning.monitor import ComputeStatusMonitor

from tests.features.provisioning.test_monitor import _Clock, _KeyedSettings, _Load, _monitor, _running_row
from tests.features.provisioning.test_operations import Collaborators, FakeProvisioner, _seed_remote_backend
from tests.features.provisioning.test_package_prefetch import FakeFetcher, _collaborators as _fetcher_collaborators, _rent

STARTED = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)


class PricedProvisioner(FakeProvisioner):
    def __init__(self):
        super().__init__()
        self.reported_price = 0.6
        self.reported_stopped_price = 0.01
        self.reported_started_at = STARTED

    async def provision(self, request, report):
        result = await super().provision(request, report)
        return dataclasses.replace(
            result,
            price_per_hour=self.reported_price,
            stopped_price_per_hour=self.reported_stopped_price,
            started_at=self.reported_started_at,
        )

    async def status(self, handle):
        return ComputeStatus(
            state=self.status_state,
            detail=self.status_detail,
            price_per_hour=self.reported_price,
            started_at=self.reported_started_at,
        )


async def _priced_running_row():
    c = Collaborators(PricedProvisioner())
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")
    row = await c.provision_and_wait()
    c.hub.messages.clear()
    return c, row


async def test_a_bring_up_stores_the_prices_the_provisioner_reported():
    c, row = await _priced_running_row()

    assert row.price_per_hour == 0.6
    assert row.stopped_price_per_hour == 0.01
    assert row.started_at == STARTED


async def test_a_provisioner_that_reports_no_prices_leaves_them_unset():
    c = Collaborators()
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")

    row = await c.provision_and_wait()

    assert row.price_per_hour is None
    assert row.to_dict()["accrued_cost"] is None


async def test_the_monitor_records_a_changed_rate_and_broadcasts_it_without_a_state_change():
    c, row = await _priced_running_row()
    c.provisioner.reported_price = 0.9
    c.provisioner.status_detail = None
    c.repository.update_status(row.id, "running", detail=None)

    await _monitor(c).tick()

    assert c.repository.get_by_id(row.id).price_per_hour == 0.9
    assert [r["price_per_hour"] for r in c.hub.rows()] == [0.9]


async def test_the_status_route_path_records_reported_prices_too():
    c, row = await _priced_running_row()
    c.provisioner.reported_price = 0.75

    refreshed = await operations.refresh_status(c.registry, c.repository, c.hub, row.id, c.backend_registry)

    assert refreshed.price_per_hour == 0.75


def _idle_monitor(c, global_minutes, clock):
    return _monitor(c, settings=_KeyedSettings(global_minutes), load_source=_Load(), clock=clock)


async def test_a_per_rental_override_stops_the_compute_even_with_the_global_setting_off():
    c = Collaborators()
    row = await _running_row(c)
    c.repository.set_idle_stop_minutes(row.id, 5)
    clock = _Clock()
    monitor = _idle_monitor(c, 0, clock)

    await monitor.tick()
    clock.advance(6)
    await monitor.tick()

    assert len(c.provisioner.stopped) == 1


async def test_an_override_of_zero_keeps_a_compute_running_despite_the_global_setting():
    c = Collaborators()
    row = await _running_row(c)
    c.repository.set_idle_stop_minutes(row.id, 0)
    clock = _Clock()
    monitor = _idle_monitor(c, 10, clock)

    await monitor.tick()
    clock.advance(1000)
    await monitor.tick()

    assert c.provisioner.stopped == []
    assert c.repository.get_by_id(row.id).idle_stop_at is None


async def test_without_an_override_the_global_setting_applies():
    c = Collaborators()
    await _running_row(c)
    clock = _Clock()
    monitor = _idle_monitor(c, 10, clock)

    await monitor.tick()
    clock.advance(9)
    await monitor.tick()
    assert c.provisioner.stopped == []

    clock.advance(2)
    await monitor.tick()
    assert len(c.provisioner.stopped) == 1


async def test_a_longer_override_wins_over_a_shorter_global_setting():
    c = Collaborators()
    row = await _running_row(c)
    c.repository.set_idle_stop_minutes(row.id, 30)
    clock = _Clock()
    monitor = _idle_monitor(c, 5, clock)

    await monitor.tick()
    clock.advance(20)
    await monitor.tick()

    assert c.provisioner.stopped == []


async def test_the_monitor_publishes_when_the_idle_stop_will_happen_and_clears_it_when_work_arrives():
    c = Collaborators()
    row = await _running_row(c)
    clock = _Clock()
    load = _Load()
    monitor = _monitor(c, settings=_KeyedSettings(10), load_source=load, clock=clock)

    await monitor.tick()

    idle = c.repository.get_by_id(row.id)
    assert idle.idle_since is not None
    assert idle.idle_stop_at - idle.idle_since == timedelta(minutes=10)
    assert c.hub.rows()[-1]["idle_stop_at"] is not None

    load.running = 1
    await monitor.tick()

    busy = c.repository.get_by_id(row.id)
    assert busy.idle_since is None
    assert busy.idle_stop_at is None
    assert c.hub.rows()[-1]["idle_stop_at"] is None


async def test_a_steady_idle_countdown_is_not_rebroadcast_every_tick():
    c = Collaborators()
    await _running_row(c)
    clock = _Clock()
    monitor = _idle_monitor(c, 10, clock)

    await monitor.tick()
    c.hub.messages.clear()
    clock.advance(0.01)
    await monitor.tick()

    assert c.hub.messages == []


async def test_changing_the_override_restarts_the_published_countdown():
    c = Collaborators()
    row = await _running_row(c)
    clock = _Clock()
    monitor = _idle_monitor(c, 10, clock)
    await monitor.tick()

    await operations.set_idle_stop(c.repository, c.hub, row.id, 20)

    changed = c.repository.get_by_id(row.id)
    assert changed.idle_stop_minutes == 20
    assert changed.idle_stop_at is None
    await monitor.tick()
    assert c.repository.get_by_id(row.id).idle_stop_at - c.repository.get_by_id(row.id).idle_since == timedelta(minutes=20)


async def test_setting_the_override_broadcasts_the_row():
    c = Collaborators()
    row = await _running_row(c)

    updated = await operations.set_idle_stop(c.repository, c.hub, row.id, 15)

    assert updated.idle_stop_minutes == 15
    assert [r["idle_stop_minutes"] for r in c.hub.rows()] == [15]


async def test_clearing_the_override_returns_to_the_global_setting():
    c = Collaborators()
    row = await _running_row(c)
    await operations.set_idle_stop(c.repository, c.hub, row.id, 15)

    updated = await operations.set_idle_stop(c.repository, c.hub, row.id, None)

    assert updated.idle_stop_minutes is None


async def test_setting_the_override_of_an_unknown_row_raises():
    c = Collaborators()

    with pytest.raises(operations.ProvisionedComputeNotFoundError):
        await operations.set_idle_stop(c.repository, c.hub, "nope", 5)


async def test_renting_with_an_idle_override_stores_it_on_the_row():
    c = Collaborators()

    row = await operations.rent_compute(
        c.registry, c.repository, c.backend_registry, c.jobs,
        provider_id="fake", values={"gpu_type_id": "fake-gpu"}, idle_stop_minutes=25,
    )
    await c.jobs.wait(row.id)

    assert c.repository.get_by_id(row.id).idle_stop_minutes == 25


async def test_provisioning_without_an_override_leaves_it_unset():
    c = Collaborators()
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")

    row = await c.provision_and_wait()

    assert row.idle_stop_minutes is None


async def test_renting_another_like_this_keeps_the_override():
    c = Collaborators()
    source = await operations.rent_compute(
        c.registry, c.repository, c.backend_registry, c.jobs,
        provider_id="fake", values={"gpu_type_id": "fake-gpu"}, idle_stop_minutes=25,
    )
    await c.jobs.wait(source.id)

    copy = await operations.clone_compute(c.registry, c.repository, c.backend_registry, c.jobs, source.id)
    await c.jobs.wait(copy.id)

    assert c.repository.get_by_id(copy.id).idle_stop_minutes == 25


async def test_file_progress_from_the_package_fetch_is_stored_and_broadcast():
    snapshots = [
        {"total": 2, "finished": 0, "complete": False, "files": []},
        {"total": 2, "finished": 2, "complete": True, "files": []},
    ]
    fetcher = FakeFetcher(snapshots=snapshots)
    c = _fetcher_collaborators(fetcher)

    row = await _rent(c, package_ids=["pkg-a"])
    await c.jobs.wait(row.id)

    assert c.repository.get_by_id(row.id).package_progress == snapshots[-1]
    streamed = [r["package_progress"] for r in c.hub.rows() if r["package_progress"] is not None]
    assert snapshots[0] in streamed
    assert streamed[-1] == snapshots[-1]
