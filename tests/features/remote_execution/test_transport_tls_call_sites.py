from src.features.backends.backend_config import NativeRemoteBackendConfig
from src.features.backends.native_remote_backend import RemoteNativeBackend
from src.features.remote_execution import ops
from src.features.remote_execution.reconciler import RemoteExecutionReconciler
from src.platform.security.worker_tls import generate_worker_tls


def _config(**overrides):
    values = dict(id="b1", name="Remote", base_url="https://1.2.3.4:9000", worker_token="tok")
    values.update(overrides)
    return NativeRemoteBackendConfig(**values)


def test_ops_transport_for_carries_the_pin():
    pem = generate_worker_tls().certificate_pem

    assert ops.transport_for(_config(tls_certificate=pem))._verify is not None
    assert ops.transport_for(_config())._verify is None


def test_the_backend_builds_its_transport_with_the_pin():
    pem = generate_worker_tls().certificate_pem

    pinned = RemoteNativeBackend.__new__(RemoteNativeBackend)
    pinned.config = _config(tls_certificate=pem)
    pinned._transport_override = None
    plain = RemoteNativeBackend.__new__(RemoteNativeBackend)
    plain.config = _config()
    plain._transport_override = None

    assert pinned._transport()._verify is not None
    assert plain._transport()._verify is None


async def test_the_reconciler_resumes_events_through_a_pinned_transport(monkeypatch):
    seen = []

    class RecordingTransport:
        def __init__(self, *args, **kwargs):
            seen.append(kwargs.get("tls_certificate"))

        async def stream_events(self, execution_id, after=None):
            return
            yield

    monkeypatch.setattr("src.features.remote_execution.reconciler.WorkerTransport", RecordingTransport)
    reconciler = RemoteExecutionReconciler.__new__(RemoteExecutionReconciler)
    reconciler._event_pull_timeout = 1.0
    pem = generate_worker_tls().certificate_pem
    row = type("Row", (), {"id": "r", "event_cursor": 0})()

    await reconciler._resume_row(row, _config(tls_certificate=pem))

    assert seen == [pem]
