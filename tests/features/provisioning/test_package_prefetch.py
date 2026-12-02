import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.features.provisioning import operations
from src.features.provisioning.routes import ProvisioningController, build_admin_router
from src.features.provisioning.operations import ComputeProvisioningJobs
from src.platform.security.current_user import get_current_active_user
from src.platform.security.user import AccountType, User

from tests.features.provisioning.test_operations import (
    Collaborators,
    FakeBackendRegistry,
    FakeHub,
    FakeProvisioner,
    FakeProvisionerRegistry,
    FakeRepository,
    VolumeSharingProvisioner,
    _seed_remote_backend,
    _start,
    _stopped_row,
)


class FakeFetcher:
    def __init__(self, lines=(), error=None, snapshots=()):
        self.calls = []
        self.lines = list(lines)
        self.snapshots = list(snapshots)
        self.error = error
        self.gate = None

    async def apply(self, backend_id, package_ids, report, progress=None):
        self.calls.append((backend_id, list(package_ids)))
        for line in self.lines:
            await report(line)
        for snapshot in self.snapshots:
            await progress(snapshot)
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error


def _collaborators(fetcher, provisioner=None):
    c = Collaborators(provisioner)
    c.jobs.bind_package_fetcher(fetcher)
    return c


async def _rent(c, **kwargs):
    return await operations.rent_compute(
        c.registry, c.repository, c.backend_registry, c.jobs,
        provider_id="fake", values={"gpu_type_id": "fake-gpu"}, **kwargs,
    )


async def test_rent_with_packages_stores_them_and_prefetches_onto_the_new_backend_once_ready():
    fetcher = FakeFetcher(lines=["Fetching model packages: 0 of 2 files", "Model packages: all 2 files ready"])
    c = _collaborators(fetcher)

    row = await _rent(c, package_ids=["pkg-a", "pkg-b"])
    assert row.package_ids == ["pkg-a", "pkg-b"]
    await c.jobs.wait(row.id)

    stored = c.repository.get_by_id(row.id)
    assert fetcher.calls == [(stored.backend_id, ["pkg-a", "pkg-b"])]
    assert stored.status == "running"
    package_lines = [e for e in stored.progress if e["stage"] == "model_packages"]
    assert [e["message"] for e in package_lines] == [
        "Fetching model packages: 0 of 2 files",
        "Model packages: all 2 files ready",
    ]


async def test_a_rent_payload_without_package_ids_still_works_and_prefetches_nothing():
    fetcher = FakeFetcher()
    c = _collaborators(fetcher)

    row = await _rent(c)
    await c.jobs.wait(row.id)

    assert c.repository.get_by_id(row.id).package_ids == []
    assert c.repository.get_by_id(row.id).status == "running"
    assert fetcher.calls == []


async def test_prefetch_does_not_hold_the_row_in_provisioning_and_the_backend_is_already_enabled():
    fetcher = FakeFetcher()
    fetcher.gate = asyncio.Event()
    c = _collaborators(fetcher)

    row = await _rent(c, package_ids=["pkg-a"])
    await c.jobs._tasks[row.id]
    await asyncio.sleep(0)

    stored = c.repository.get_by_id(row.id)
    assert stored.status == "running"
    assert c.backend(stored.backend_id).enabled is True
    assert c.jobs.is_running(row.id) is False
    fetcher.gate.set()
    await c.jobs.wait(row.id)


async def test_a_worker_that_never_answered_the_handshake_is_not_prefetched_onto():
    fetcher = FakeFetcher()
    c = _collaborators(fetcher)
    c.provisioner.ready = False

    row = await _rent(c, package_ids=["pkg-a"])
    await c.jobs.wait(row.id)

    assert c.repository.get_by_id(row.id).status == "unreachable"
    assert fetcher.calls == []


async def test_a_failing_prefetch_leaves_the_rent_running_with_a_warning_line():
    fetcher = FakeFetcher(error=RuntimeError("worker disk full"))
    c = _collaborators(fetcher)

    row = await _rent(c, package_ids=["pkg-a"])
    await c.jobs.wait(row.id)

    stored = c.repository.get_by_id(row.id)
    assert stored.status == "running"
    assert c.backend(stored.backend_id).enabled is True
    assert stored.progress[-1]["stage"] == "model_packages"
    assert stored.progress[-1]["message"] == "Model packages could not be fetched: worker disk full"


async def test_no_bound_fetcher_means_a_package_rent_just_runs():
    c = Collaborators()

    row = await _rent(c, package_ids=["pkg-a"])
    await c.jobs.wait(row.id)

    assert c.repository.get_by_id(row.id).status == "running"


async def test_start_reapplies_the_packages_the_row_was_rented_with():
    fetcher = FakeFetcher()
    c = _collaborators(fetcher)
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")
    first = await c.provision_and_wait(package_ids=["pkg-a"])
    assert fetcher.calls == [("remote-1", ["pkg-a"])]
    await operations.stop_compute(c.registry, c.repository, c.backend_registry, c.hub, first.id)

    await _start(c, first.id)
    await c.jobs.wait(first.id)

    assert c.repository.get_by_id(first.id).status == "running"
    assert fetcher.calls == [("remote-1", ["pkg-a"]), ("remote-1", ["pkg-a"])]


async def test_start_of_a_row_without_packages_prefetches_nothing():
    fetcher = FakeFetcher()
    c = _collaborators(fetcher)
    row = await _stopped_row(c)

    await _start(c, row.id)
    await c.jobs.wait(row.id)

    assert fetcher.calls == []


async def test_clone_inherits_the_packages_of_its_source():
    fetcher = FakeFetcher()
    c = _collaborators(fetcher, VolumeSharingProvisioner())
    await _seed_remote_backend(c.backend_registry, backend_id="remote-1")
    source = await c.provision_and_wait(package_ids=["pkg-a", "pkg-b"])

    clone = await operations.clone_compute(c.registry, c.repository, c.backend_registry, c.jobs, source.id)
    await c.jobs.wait(clone.id)

    stored = c.repository.get_by_id(clone.id)
    assert stored.package_ids == ["pkg-a", "pkg-b"]
    assert fetcher.calls[-1] == (stored.backend_id, ["pkg-a", "pkg-b"])
    assert stored.backend_id != "remote-1"


async def test_terminating_a_row_cancels_a_prefetch_still_running():
    fetcher = FakeFetcher()
    fetcher.gate = asyncio.Event()
    c = _collaborators(fetcher)
    row = await _rent(c, package_ids=["pkg-a"])
    await c.jobs._tasks[row.id]
    await asyncio.sleep(0)
    task = c.jobs._package_tasks[row.id]

    await operations.terminate_compute(c.registry, c.repository, c.backend_registry, c.hub, c.jobs, row.id)

    assert task.cancelled()


def _admin():
    return User(id="u1", username="u", email="u@example.com", password_hash="h", account_type=AccountType.ADMIN)


def _client(fetcher):
    provisioner = FakeProvisioner()
    registry = FakeProvisionerRegistry([provisioner])
    repository = FakeRepository()
    backend_registry = FakeBackendRegistry()
    hub = FakeHub()
    jobs = ComputeProvisioningJobs(registry, repository, backend_registry, hub)
    jobs.bind_package_fetcher(fetcher)
    controller = ProvisioningController(registry, repository, backend_registry, jobs, hub)

    class _Container:
        provisioning_controller = controller

    app = FastAPI()
    app.include_router(build_admin_router(_Container()))
    app.dependency_overrides[get_current_active_user] = _admin
    return app, jobs, repository


def test_the_rent_route_accepts_package_ids_and_exposes_them_on_the_row():
    fetcher = FakeFetcher()
    app, jobs, repository = _client(fetcher)

    with TestClient(app) as client:
        response = client.post(
            "/api/admin/provisioning/rent",
            json={"provider_id": "fake", "values": {"gpu_type_id": "fake-gpu"}, "package_ids": ["pkg-a"]},
        )
        assert response.status_code == 200
        assert response.json()["data"]["package_ids"] == ["pkg-a"]
        row_id = response.json()["data"]["id"]
        listed = client.get("/api/admin/provisioning").json()["data"]["items"]
        assert listed[0]["package_ids"] == ["pkg-a"]
        client.portal.call(jobs.wait, row_id)

    assert fetcher.calls[0][1] == ["pkg-a"]


def test_the_rent_route_still_accepts_the_old_payload():
    app, jobs, repository = _client(FakeFetcher())

    with TestClient(app) as client:
        response = client.post(
            "/api/admin/provisioning/rent",
            json={"provider_id": "fake", "values": {"gpu_type_id": "fake-gpu"}},
        )
        assert response.status_code == 200
        assert response.json()["data"]["package_ids"] == []
        client.portal.call(jobs.wait, response.json()["data"]["id"])
