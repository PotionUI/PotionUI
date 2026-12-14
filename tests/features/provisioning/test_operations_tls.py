from dataclasses import replace

from src.features.provisioning import operations
from src.features.provisioning.contracts import ProvisionResult
from tests.features.provisioning.test_operations import (
    Collaborators,
    FakeProvisioner,
    _clone,
    _running_source,
    _seed_remote_backend,
    _start_and_wait,
    _stopped_row,
)

FIRST_CERT = "-----BEGIN CERTIFICATE-----\nfirst\n-----END CERTIFICATE-----\n"
SECOND_CERT = "-----BEGIN CERTIFICATE-----\nsecond\n-----END CERTIFICATE-----\n"


class TlsProvisioner(FakeProvisioner):
    def __init__(self):
        super().__init__()
        self.provision_certificate = FIRST_CERT
        self.start_certificate = SECOND_CERT

    async def provision(self, request, report):
        result = await super().provision(request, report)
        return replace(result, tls_certificate=self.provision_certificate)

    async def start(self, handle, report):
        result = await super().start(handle, report)
        return replace(result, tls_certificate=self.start_certificate)


def test_the_result_field_is_optional_and_defaults_to_none():
    result = ProvisionResult(handle="h", base_url="u", worker_token="t", ready=True)

    assert result.tls_certificate is None


async def test_connect_writes_the_certificate_onto_the_backend():
    c = Collaborators(TlsProvisioner())
    await _seed_remote_backend(c.backend_registry)

    await c.provision_and_wait()

    assert c.backend().tls_certificate == FIRST_CERT


async def test_a_provisioner_that_never_sets_the_field_leaves_the_backend_unpinned():
    c = Collaborators()
    await _seed_remote_backend(c.backend_registry)

    await c.provision_and_wait()

    assert c.backend().tls_certificate is None
    assert c.backend().base_url == "https://fake-worker:8100"


async def test_connect_clears_a_stale_certificate_when_the_result_has_none():
    c = Collaborators()
    await _seed_remote_backend(c.backend_registry)
    c.backend().tls_certificate = FIRST_CERT

    await c.provision_and_wait()

    assert c.backend().tls_certificate is None


async def test_start_applies_the_new_base_url_and_certificate():
    c = Collaborators(TlsProvisioner())
    row = await _stopped_row(c)
    assert c.backend().tls_certificate == FIRST_CERT

    await _start_and_wait(c, row.id)

    assert c.backend().base_url == "https://fake-worker-restarted:8100"
    assert c.backend().tls_certificate == SECOND_CERT
    assert c.backend().enabled is True


async def test_start_with_an_unchanged_result_leaves_the_connection_as_it_was():
    provisioner = TlsProvisioner()
    provisioner.start_base_url = "https://fake-worker:8100"
    provisioner.start_worker_token = "tok-abc123"
    provisioner.start_certificate = FIRST_CERT
    c = Collaborators(provisioner)
    row = await _stopped_row(c)

    await _start_and_wait(c, row.id)

    backend = c.backend()
    assert (backend.base_url, backend.worker_token, backend.tls_certificate) == (
        "https://fake-worker:8100", "tok-abc123", FIRST_CERT,
    )


async def test_start_drops_the_certificate_when_the_provider_no_longer_pins():
    provisioner = TlsProvisioner()
    c = Collaborators(provisioner)
    row = await _stopped_row(c)
    provisioner.start_certificate = None

    await _start_and_wait(c, row.id)

    assert c.backend().tls_certificate is None


async def test_terminate_clears_the_certificate_with_the_rest_of_the_connection():
    c = Collaborators(TlsProvisioner())
    await _seed_remote_backend(c.backend_registry)
    row = await c.provision_and_wait()

    await operations.terminate_compute(c.registry, c.repository, c.backend_registry, c.hub, c.jobs, row.id)

    assert c.backend().tls_certificate is None


async def test_a_clone_does_not_inherit_the_source_certificate_before_its_own_connects():
    c = Collaborators(TlsProvisioner())
    source = await _running_source(c)
    assert c.backend().tls_certificate == FIRST_CERT

    row = await _clone(c, source.id)

    assert c.backend(row.backend_id).tls_certificate is None
    await c.jobs.wait(row.id)
