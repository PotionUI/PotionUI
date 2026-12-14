import asyncio

import pytest

from src.features.provisioning import operations
from src.features.provisioning.contracts import ComputeCapacityError, ComputeProvisionerError
from src.features.provisioning.operations import ComputeProvisioningJobs
from src.features.provisioning.retry import (
    KEEP_TRYING_KEY,
    RETRY_EVERY_KEY,
    RETRY_KEYS,
    RETRY_STOP_AFTER_KEY,
    RetryPolicy,
    parse_retry_policy,
)
from tests.features.provisioning.test_operations import (
    Collaborators,
    FakeProvisioner,
    _seed_remote_backend,
)


class _Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def time(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


class _FlakyProvisioner(FakeProvisioner):
    def __init__(self, capacity_failures, error=ComputeCapacityError):
        super().__init__()
        self.capacity_failures = capacity_failures
        self.error = error
        self.attempts = 0

    async def provision(self, request, report):
        self.attempts += 1
        if self.capacity_failures is None or self.attempts <= self.capacity_failures:
            raise self.error("There are no longer any instances available")
        return await super().provision(request, report)


def _collab(provisioner):
    c = Collaborators(provisioner)
    clock = _Clock()
    c.jobs = ComputeProvisioningJobs(
        c.registry, c.repository, c.backend_registry, c.hub, sleep=clock.sleep, clock=clock.time
    )
    return c, clock


async def _run(c, **values):
    await _seed_remote_backend(c.backend_registry)
    return await c.provision_and_wait(values={"gpu_type_id": "fake-gpu", **values})


async def test_retries_capacity_errors_until_success_and_honours_the_interval():
    c, clock = _collab(_FlakyProvisioner(3))

    row = await _run(c, keep_trying=True, retry_every_seconds=45)

    assert row.status == "running"
    assert c.provisioner.attempts == 4
    assert clock.sleeps == [45, 45, 45]
    messages = [e["message"] for e in row.progress]
    assert "No GPU free yet - trying again in 45 s (attempt 3)" in messages


async def test_without_keep_trying_a_capacity_error_fails_at_once():
    c, clock = _collab(_FlakyProvisioner(3))

    row = await _run(c)

    assert row.status == "failed"
    assert c.provisioner.attempts == 1
    assert clock.sleeps == []


async def test_non_capacity_errors_are_not_retried():
    c, clock = _collab(_FlakyProvisioner(3, error=ComputeProvisionerError))

    row = await _run(c, keep_trying=True)

    assert row.status == "failed"
    assert c.provisioner.attempts == 1
    assert clock.sleeps == []


async def test_stops_after_the_configured_minutes_and_reports_the_attempts():
    c, clock = _collab(_FlakyProvisioner(None))

    row = await _run(c, keep_trying=True, retry_every_seconds=30, retry_stop_after_minutes=2)

    assert row.status == "failed"
    assert c.provisioner.attempts == 5
    assert "gave up after 5 attempts" in row.status_detail
    assert "no longer any instances" in row.status_detail
    assert sum(clock.sleeps) <= 120


async def test_zero_stop_after_keeps_trying_until_cancelled():
    c, clock = _collab(_FlakyProvisioner(None))
    await _seed_remote_backend(c.backend_registry)

    row = await c.provision(values={
        "gpu_type_id": "fake-gpu", "keep_trying": True, "retry_every_seconds": 10, "retry_stop_after_minutes": 0,
    })
    for _ in range(300):
        await asyncio.sleep(0)

    assert c.provisioner.attempts > 20
    assert c.jobs.is_running(row.id)
    assert await c.jobs.cancel(row.id) is True
    assert not c.jobs.is_running(row.id)


async def test_cancel_during_the_wait_stops_the_loop():
    c = Collaborators(_FlakyProvisioner(None))
    gate = asyncio.Event()

    async def blocked_sleep(seconds):
        await gate.wait()

    c.jobs = ComputeProvisioningJobs(
        c.registry, c.repository, c.backend_registry, c.hub, sleep=blocked_sleep
    )
    await _seed_remote_backend(c.backend_registry)
    row = await c.provision(values={"gpu_type_id": "fake-gpu", "keep_trying": True})
    for _ in range(20):
        await asyncio.sleep(0)

    assert c.provisioner.attempts == 1
    assert await c.jobs.cancel(row.id) is True
    gate.set()
    await asyncio.sleep(0)
    assert c.provisioner.attempts == 1


async def test_retry_keys_never_reach_the_provider():
    c, _ = _collab(_FlakyProvisioner(1))

    row = await _run(c, keep_trying=True, retry_every_seconds=20, retry_stop_after_minutes=5, volume_size_gb=50)

    assert row.status == "running"
    assert c.provisioner.provisioned
    for request in c.provisioner.provisioned:
        assert not RETRY_KEYS & set(request.values)
        assert request.values["volume_size_gb"] == 50


async def test_interval_is_clamped_to_the_minimum():
    c, clock = _collab(_FlakyProvisioner(1))

    await _run(c, keep_trying=True, retry_every_seconds=1)

    assert clock.sleeps == [10]


async def test_describe_fields_appends_the_retry_fields():
    c, _ = _collab(FakeProvisioner())

    fields = await operations.describe_fields(c.registry, "fake")

    by_key = {f.key: f for f in fields}
    assert [f.key for f in fields][-3:] == ["keep_trying", "retry_every_seconds", "retry_stop_after_minutes"]
    assert by_key["keep_trying"].type == "boolean"
    assert by_key["keep_trying"].default is False
    assert by_key["retry_every_seconds"].default == 30
    assert by_key["retry_every_seconds"].visible_when == {"key": "keep_trying", "equals": True}
    assert by_key["retry_stop_after_minutes"].default == 60


async def test_describe_fields_does_not_pass_retry_values_to_the_provider():
    seen = []

    class _Spy(FakeProvisioner):
        async def describe_fields(self, values=None):
            seen.append(dict(values or {}))
            return await super().describe_fields(values)

    c, _ = _collab(_Spy())

    await operations.describe_fields(c.registry, "fake", {"gpu_type_id": "fake-gpu", "keep_trying": True})

    assert seen == [{"gpu_type_id": "fake-gpu"}]


async def test_clone_keeps_retry_values_off_values_for_another():
    seen = []

    class _Spy(FakeProvisioner):
        async def values_for_another(self, handle, values):
            seen.append(dict(values))
            return values

    c, _ = _collab(_Spy())
    await _seed_remote_backend(c.backend_registry)
    row = await c.provision_and_wait(values={"gpu_type_id": "fake-gpu", "keep_trying": True})

    clone = await operations.clone_compute(c.registry, c.repository, c.backend_registry, c.jobs, row.id)

    assert seen == [{"gpu_type_id": "fake-gpu"}]
    assert clone.submitted_values["keep_trying"] is True


@pytest.mark.parametrize(
    "retry_values, enabled, every_seconds, stop_after_minutes",
    [
        ({RETRY_EVERY_KEY: "abc"}, False, 30, 60),
        ({RETRY_EVERY_KEY: ""}, False, 30, 60),
        ({RETRY_EVERY_KEY: None}, False, 30, 60),
        ({RETRY_EVERY_KEY: True}, False, 30, 60),
        ({RETRY_EVERY_KEY: -5}, False, 10, 60),
        ({RETRY_STOP_AFTER_KEY: "abc"}, False, 30, 60),
        ({RETRY_STOP_AFTER_KEY: -3}, False, 30, 0),
        ({RETRY_STOP_AFTER_KEY: None}, False, 30, 60),
        ({KEEP_TRYING_KEY: "false"}, False, 30, 60),
        ({KEEP_TRYING_KEY: "0"}, False, 30, 60),
        ({KEEP_TRYING_KEY: ""}, False, 30, 60),
        ({KEEP_TRYING_KEY: "true"}, True, 30, 60),
        ({KEEP_TRYING_KEY: "on"}, True, 30, 60),
        ({KEEP_TRYING_KEY: "1"}, True, 30, 60),
        ({KEEP_TRYING_KEY: True}, True, 30, 60),
    ],
)
def test_parse_retry_policy_tolerates_malformed_values(retry_values, enabled, every_seconds, stop_after_minutes):
    assert parse_retry_policy(retry_values) == RetryPolicy(
        enabled=enabled, every_seconds=every_seconds, stop_after_minutes=stop_after_minutes
    )
