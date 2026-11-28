from src.features.backends.backend_config import NativeRemoteBackendConfig
from src.platform.security.worker_tls import generate_worker_tls


def test_a_stored_config_without_the_field_loads_unpinned():
    stored = {
        "id": "b1", "name": "Remote", "base_url": "http://10.0.0.5:7690", "worker_token": "tok",
        "enabled": True, "connect_timeout_seconds": 10.0, "request_timeout_seconds": 60.0,
    }

    config = NativeRemoteBackendConfig(**stored)

    assert config.tls_certificate is None
    assert config.is_configured() is True


def test_the_certificate_round_trips_through_a_dump():
    pem = generate_worker_tls().certificate_pem
    config = NativeRemoteBackendConfig(id="b1", name="Remote", base_url="https://1.2.3.4:9", tls_certificate=pem)

    restored = NativeRemoteBackendConfig(**config.model_dump())

    assert restored.tls_certificate == pem


def test_the_certificate_is_not_a_secret_and_not_an_admin_form_field():
    assert "tls_certificate" not in NativeRemoteBackendConfig.secret_field_names()
    assert "worker_token" in NativeRemoteBackendConfig.secret_field_names()
    assert "tls_certificate" not in [f["name"] for f in NativeRemoteBackendConfig.engine_fields()]
    assert "worker_token" in [f["name"] for f in NativeRemoteBackendConfig.engine_fields()]
