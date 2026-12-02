import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.features.provisioning import operations
from src.features.provisioning.contracts import COMPUTE_STATES, STATE_PAUSED
from src.features.provisioning.monitor import ComputeStatusMonitor
from src.features.provisioning.operations import ComputeBidNotSupportedError, ComputeNotStartableError
from src.features.provisioning.routes import ProvisioningController, build_admin_router
from src.platform.security.current_user import get_current_active_user
from src.platform.security.user import AccountType, User

from tests.features.provisioning.test_monitor import (
    _Clock,
    _KeyedSettings,
    _Load,
    _monitor,
    _running_row,
)
from tests.features.provisioning.test_operations import (
    Collaborators,
    FakeBackendRegistry,
    FakeHub,
    FakeProvisioner,
    FakeProvisionerRegistry,
    FakeRepository,
    _seed_remote_backend,
)


class BidProvisioner(FakeProvisioner):
    supports_bid_change = True

    def __init__(self):
        super().__init__()
        self.bids = []
        self.provision_values = {"rental_type": "interruptible", "bid_price": 0.2}

    async def change_bid(self, handle, price):
        self.bids.append((handle, price))
        return {"bid_price": price}


def test_paused_is_a_known_state():
    assert STATE_PAUSED == "paused"
    assert STATE_PAUSED in COMPUTE_STATES


async def test_an_outbid_machine_becomes_paused_and_is_neither_terminated_nor_routed_to():
    c = Collaborators()
    row = await _running_row(c)
    c.provisioner.status_state = "paused"
    c.provisioner.status_detail = "Paused - outbid"

    await _monitor(c).tick()

    fresh = c.repository.get_by_id(row.id)
    assert fresh.status == "paused"
    assert fresh.status_detail == "Paused - outbid"
    assert c.backend().enabled is False
    assert c.provisioner.terminated == []
    assert c.provisioner.stopped == []
    assert [r["status"] for r in c.hub.rows()] == ["paused"]


async def test_a_paused_machine_stays_paused_across_ticks_without_rebroadcasting():
    c = Collaborators()
    row = await _running_row(c)
    c.provisioner.status_state = "paused"
    monitor = _monitor(c)

    await monitor.tick()
    c.hub.messages.clear()
    await monitor.tick()
    await monitor.tick()

    assert c.repository.get_by_id(row.id).status == "paused"
    assert c.backend().enabled is False
    assert c.hub.rows() == []


async def test_a_paused_machine_is_never_idle_stopped():
    c = Collaborators()
    row = await _running_row(c)
    c.provisioner.status_state = "paused"
    clock = _Clock()
    monitor = _monitor(c, settings=_KeyedSettings(1), load_source=_Load(), clock=clock)

    await monitor.tick()
    clock.advance(100)
    await monitor.tick()

    assert c.repository.get_by_id(row.id).status == "paused"
    assert c.provisioner.stopped == []


async def test_a_paused_machine_returns_to_running_and_is_routed_to_again_on_its_own():
    c = Collaborators()
    row = await _running_row(c)
    monitor = _monitor(c)
    c.provisioner.status_state = "paused"
    await monitor.tick()
    assert c.backend().enabled is False

    c.provisioner.status_state = "running"
    await monitor.tick()

    assert c.repository.get_by_id(row.id).status == "running"
    assert c.backend().enabled is True


async def test_an_on_demand_refresh_also_disables_then_re_enables_the_backend():
    c = Collaborators()
    row = await _running_row(c)

    c.provisioner.status_state = "paused"
    await operations.refresh_status(c.registry, c.repository, c.hub, row.id, c.backend_registry)
    assert c.backend().enabled is False

    c.provisioner.status_state = "running"
    await operations.refresh_status(c.registry, c.repository, c.hub, row.id, c.backend_registry)
    assert c.backend().enabled is True


async def test_a_stopped_machine_is_not_re_enabled_by_the_monitor():
    c = Collaborators()
    row = await _running_row(c)
    monitor = _monitor(c)
    c.provisioner.status_state = "stopped"
    await monitor.tick()
    c.provisioner.status_state = "running"
    await monitor.tick()

    assert c.repository.get_by_id(row.id).status == "running"
    assert c.backend().enabled is False


async def test_a_paused_row_cannot_be_started():
    c = Collaborators()
    row = await _running_row(c)
    c.provisioner.status_state = "paused"
    await _monitor(c).tick()

    with pytest.raises(ComputeNotStartableError):
        await operations.start_compute(c.registry, c.repository, c.backend_registry, c.hub, c.jobs, row.id)


async def test_rental_values_reported_by_the_provisioner_are_kept_on_the_row():
    c = Collaborators(BidProvisioner())
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")

    row = await c.provision_and_wait()

    assert row.submitted_values["rental_type"] == "interruptible"
    assert row.to_dict()["rental_type"] == "interruptible"
    assert row.to_dict()["bid_price"] == 0.2


async def test_a_row_without_rental_values_reports_none():
    c = Collaborators()
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")

    row = await c.provision_and_wait()

    assert row.to_dict()["rental_type"] is None
    assert row.to_dict()["bid_price"] is None


async def test_changing_the_bid_calls_the_provider_and_updates_the_row():
    c = Collaborators(BidProvisioner())
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")
    row = await c.provision_and_wait()
    c.hub.messages.clear()

    updated = await operations.change_bid(c.registry, c.repository, c.hub, row.id, 0.45)

    assert c.provisioner.bids == [(row.handle, 0.45)]
    assert updated.to_dict()["bid_price"] == 0.45
    assert [r["bid_price"] for r in c.hub.rows()] == [0.45]


async def test_changing_the_bid_of_a_provider_without_bids_is_refused():
    c = Collaborators()
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")
    row = await c.provision_and_wait()

    with pytest.raises(ComputeBidNotSupportedError):
        await operations.change_bid(c.registry, c.repository, c.hub, row.id, 0.45)


def _client(provisioner):
    registry = FakeProvisionerRegistry([provisioner])
    repository = FakeRepository()
    backend_registry = FakeBackendRegistry()
    hub = FakeHub()
    jobs = operations.ComputeProvisioningJobs(registry, repository, backend_registry, hub)
    controller = ProvisioningController(registry, repository, backend_registry, jobs, hub)

    class _Container:
        provisioning_controller = controller

    app = FastAPI()
    app.include_router(build_admin_router(_Container()))
    app.dependency_overrides[get_current_active_user] = lambda: User(
        id="u1", username="u", email="u@example.com", password_hash="h", account_type=AccountType.ADMIN
    )
    return app, repository


def _row(repository, provider_id):
    return repository.create(
        provider_id=provider_id, handle="h-1", profile_name="p", status="running",
        submitted_values={"rental_type": "interruptible", "bid_price": 0.2},
    )


def test_the_bid_route_changes_the_bid():
    provisioner = BidProvisioner()
    app, repository = _client(provisioner)
    row = _row(repository, "fake")

    response = TestClient(app).post(f"/api/admin/provisioning/{row.id}/bid", json={"price": 0.5})

    assert response.status_code == 200
    assert response.json()["data"]["bid_price"] == 0.5
    assert provisioner.bids == [("h-1", 0.5)]


def test_the_bid_route_is_a_409_for_a_provider_that_cannot_change_bids():
    app, repository = _client(FakeProvisioner())
    row = _row(repository, "fake")

    response = TestClient(app).post(f"/api/admin/provisioning/{row.id}/bid", json={"price": 0.5})

    assert response.status_code == 409
    assert response.json()["detail"]["error"] == "bid_not_supported"


def test_the_bid_route_rejects_a_non_positive_price():
    app, repository = _client(BidProvisioner())
    row = _row(repository, "fake")

    response = TestClient(app).post(f"/api/admin/provisioning/{row.id}/bid", json={"price": 0})

    assert response.status_code == 422


def test_the_bid_route_of_an_unknown_row_is_not_found():
    app, _ = _client(BidProvisioner())

    response = TestClient(app).post("/api/admin/provisioning/nope/bid", json={"price": 0.5})

    assert response.json()["error"] == "not_found"
