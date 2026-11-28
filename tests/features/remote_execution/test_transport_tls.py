import httpx
import pytest

from src.features.remote_execution.transport import (
    WorkerProtocolError,
    WorkerTlsConfigError,
    WorkerTransport,
)
from src.platform.http.tls import client_ssl_context
from src.platform.security.worker_tls import generate_worker_tls
from tests.platform.security.tls_loopback import serve_tls

TIMEOUT = httpx.Timeout(5.0)


async def _get(transport: WorkerTransport, port: int):
    async with transport._client(timeout=TIMEOUT) as client:
        return (await client.get(f"https://127.0.0.1:{port}/")).text


class _RecordingClient:
    calls = []

    def __init__(self, **kwargs):
        type(self).calls.append(kwargs)


@pytest.fixture
def recorded_clients(monkeypatch):
    _RecordingClient.calls = []
    monkeypatch.setattr("src.features.remote_execution.transport.httpx.AsyncClient", _RecordingClient)
    return _RecordingClient.calls


def test_an_unpinned_transport_builds_the_same_system_trust_client_as_before(recorded_clients):
    WorkerTransport("http://10.0.0.5:7690", "tok")._client(timeout=TIMEOUT)

    assert recorded_clients[0]["verify"] is client_ssl_context()


def test_an_unpinned_https_transport_keeps_system_trust(recorded_clients):
    WorkerTransport("https://pod.example:443", "tok")._client(timeout=TIMEOUT)

    assert recorded_clients[0]["verify"] is client_ssl_context()


def test_a_pinned_transport_builds_a_client_that_is_not_system_trust(recorded_clients):
    tls = generate_worker_tls()
    WorkerTransport("https://1.2.3.4:9000", "tok", tls_certificate=tls.certificate_pem)._client(timeout=TIMEOUT)

    verify = recorded_clients[0]["verify"]
    assert verify is not client_ssl_context()
    assert len(verify.get_ca_certs()) == 1


@pytest.mark.parametrize("base_url", ["http://1.2.3.4:9000", "HTTP://1.2.3.4:9000", "1.2.3.4:9000", ""])
def test_a_pinned_transport_refuses_a_url_that_is_not_https(base_url):
    tls = generate_worker_tls()

    with pytest.raises(WorkerTlsConfigError, match="not https"):
        WorkerTransport(base_url, "tok", tls_certificate=tls.certificate_pem)


def test_the_refusal_is_a_protocol_error_and_never_carries_the_token():
    tls = generate_worker_tls()

    with pytest.raises(WorkerProtocolError) as raised:
        WorkerTransport("http://1.2.3.4:9000", "secret-token-value", tls_certificate=tls.certificate_pem)

    assert "secret-token-value" not in str(raised.value)


def test_a_pinned_transport_with_an_unreadable_certificate_is_refused():
    with pytest.raises(WorkerTlsConfigError, match="not a valid PEM"):
        WorkerTransport("https://1.2.3.4:9000", "tok", tls_certificate="garbage")


async def test_a_pinned_transport_reaches_the_worker_that_holds_the_pinned_certificate():
    tls = generate_worker_tls()
    with serve_tls(tls) as port:
        transport = WorkerTransport(f"https://127.0.0.1:{port}", "tok", tls_certificate=tls.certificate_pem)

        assert await _get(transport, port) == "ok"


async def test_a_pinned_transport_rejects_a_worker_holding_another_certificate():
    served, pinned = generate_worker_tls(), generate_worker_tls()
    with serve_tls(served) as port:
        transport = WorkerTransport(f"https://127.0.0.1:{port}", "tok", tls_certificate=pinned.certificate_pem)

        with pytest.raises(httpx.ConnectError):
            await _get(transport, port)


async def test_an_unpinned_transport_does_not_trust_a_self_signed_worker():
    with serve_tls(generate_worker_tls()) as port:
        transport = WorkerTransport(f"https://127.0.0.1:{port}", "tok")

        with pytest.raises(httpx.ConnectError):
            await _get(transport, port)
