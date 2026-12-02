from datetime import datetime, timezone

import pytest

from backend.client import NetworkVolume, Pod
from backend.provisioning import (
    NETWORK_VOLUME_CREATE,
    ProvisioningProfile,
    RunPodProvisioningManager,
    storage_cost_per_hour,
)
from backend.resources import RunPodResourceManager

from .test_client import POD_PAYLOAD
from .test_provisioning import FakePluginRepository, FakeRunPodClient, _always_ready, _no_sleep, _noop_report


def _pod(**overrides):
    fields = dict(
        id="pod-1", name="", image="", desired_status="RUNNING", public_ip=None,
        port_mappings={}, ports=[], cost_per_hr=0.5, network_volume_id=None,
        last_started_at="2026-06-01T12:02:00Z", container_disk_gb=20.0, volume_gb=0.0,
    )
    fields.update(overrides)
    return Pod(**fields)


def test_pod_reads_rate_start_time_and_disks_from_the_api_payload():
    pod = Pod.from_api(POD_PAYLOAD)

    assert pod.cost_per_hr == 0.44
    assert pod.last_started_at == "2026-06-01T12:02:00Z"
    assert pod.container_disk_gb == 50.0
    assert pod.volume_gb == 20.0


def test_pod_without_cost_fields_reads_as_unpriced():
    pod = Pod.from_api({"id": "p", "status": "RUNNING"})

    assert pod.cost_per_hr is None
    assert pod.last_started_at is None


def test_storage_cost_covers_disks_and_the_network_volume_per_hour():
    pod = _pod(container_disk_gb=50.0, volume_gb=20.0)

    per_hour = storage_cost_per_hour(pod, 100)

    assert per_hour == pytest.approx((70 * 0.20 + 100 * 0.07) / 730, rel=1e-3)


def test_storage_cost_is_none_when_nothing_is_stored():
    assert storage_cost_per_hour(_pod(container_disk_gb=0.0), 0) is None


def test_large_network_volumes_bill_at_the_lower_rate():
    pod = _pod(container_disk_gb=0.0)

    assert storage_cost_per_hour(pod, 2000) == pytest.approx(2000 * 0.05 / 730, rel=1e-3)


@pytest.fixture
def resources(scratch_db):
    manager = RunPodResourceManager()
    manager.create_table()
    return manager


def _manager(client, resources):
    return RunPodProvisioningManager(
        client, resources, FakePluginRepository(),
        readiness_probe=_always_ready, sleep=_no_sleep,
    )


async def test_provision_hands_back_the_pod_rate_and_storage_rate(resources):
    client = FakeRunPodClient()
    original = client.create_pod

    async def priced(**kwargs):
        pod = await original(**kwargs)
        priced_pod = _pod(id=pod.id, cost_per_hr=0.34, network_volume_id=kwargs.get("network_volume_id"))
        client._pods_by_id[pod.id] = priced_pod
        return priced_pod

    client.create_pod = priced
    profile = ProvisioningProfile(
        name="prof-1", gpu_type_id="gpu", image_ref="img", region="US-TX-3", volume_size_gb=100,
        worker_port=8100, container_disk_gb=20, network_volume=NETWORK_VOLUME_CREATE,
    )

    result = await _manager(client, resources).provision(profile, _noop_report)

    assert result.price_per_hour == 0.34
    assert result.stopped_price_per_hour == pytest.approx((20 * 0.20 + 100 * 0.07) / 730, rel=1e-3)
    assert result.started_at == datetime(2026, 6, 1, 12, 2, tzinfo=timezone.utc)


async def test_reconcile_of_a_running_pod_reports_the_live_rate_and_start_time(resources):
    client = FakeRunPodClient()
    resources.record("prof-1", "pod", "pod-1", meta={"worker_port": 8100})
    client.pod_to_return = _pod(cost_per_hr=0.69)
    manager = _manager(client, resources)
    manager._repo.set_plugin_setting("runpod-provider", "worker_token:prof-1", "tok")

    outcome = await manager.reconcile("prof-1")

    assert outcome.state == "running"
    assert outcome.price_per_hour == 0.69
    assert outcome.started_at == datetime(2026, 6, 1, 12, 2, tzinfo=timezone.utc)


async def test_reconcile_of_a_stopped_pod_reports_no_rate(resources):
    client = FakeRunPodClient()
    resources.record("prof-1", "pod", "pod-1", meta={"worker_port": 8100})
    client.pod_to_return = _pod(desired_status="EXITED", cost_per_hr=0.69)

    outcome = await _manager(client, resources).reconcile("prof-1")

    assert outcome.state == "stopped"
    assert outcome.price_per_hour is None
