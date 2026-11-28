import logging
import os
import ssl
import stat
import sys

import pytest
import uvicorn

from src.features.remote_execution.worker.config import WorkerConfig, WorkerMisconfigured
from src.platform.security.worker_tls import generate_worker_tls

BASE_ENV = {"POTIONUI_WORKER_TOKEN": "tok"}


def _env(tls=None, **extra):
    env = dict(BASE_ENV)
    if tls is not None:
        env["POTIONUI_WORKER_TLS_CERT"] = tls.certificate_pem
        env["POTIONUI_WORKER_TLS_KEY"] = tls.private_key_pem
    env.update(extra)
    return env


def test_neither_variable_means_plain_http_exactly_as_before(tmp_path):
    config = WorkerConfig.from_env(_env())

    assert config.tls_enabled is False
    assert config.tls_server_options(tmp_path) == {}
    assert list(tmp_path.iterdir()) == []


def test_blank_variables_count_as_unset(tmp_path):
    config = WorkerConfig.from_env(_env(POTIONUI_WORKER_TLS_CERT="  ", POTIONUI_WORKER_TLS_KEY=""))

    assert config.tls_enabled is False


def test_both_variables_produce_uvicorn_tls_settings(tmp_path):
    tls = generate_worker_tls()
    config = WorkerConfig.from_env(_env(tls))

    options = config.tls_server_options(tmp_path)

    assert config.tls_enabled is True
    assert set(options) == {"ssl_certfile", "ssl_keyfile"}
    assert open(options["ssl_certfile"]).read().strip() == tls.certificate_pem.strip()
    assert open(options["ssl_keyfile"]).read().strip() == tls.private_key_pem.strip()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_the_key_and_certificate_files_are_private_to_the_owner(tmp_path):
    config = WorkerConfig.from_env(_env(generate_worker_tls()))

    options = config.tls_server_options(tmp_path)

    for path in options.values():
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


@pytest.mark.parametrize("missing", ["POTIONUI_WORKER_TLS_CERT", "POTIONUI_WORKER_TLS_KEY"])
def test_only_one_variable_refuses_to_start_with_a_clear_error(missing):
    tls = generate_worker_tls()
    env = _env(tls)
    del env[missing]

    with pytest.raises(WorkerMisconfigured, match="must be set together") as raised:
        WorkerConfig.from_env(env)

    assert tls.private_key_pem not in str(raised.value)


def test_the_private_key_never_appears_in_the_repr_or_logs(caplog, tmp_path):
    tls = generate_worker_tls()
    with caplog.at_level(logging.DEBUG):
        config = WorkerConfig.from_env(_env(tls))
        config.tls_server_options(tmp_path)

    body = tls.private_key_pem.split("\n")[1]
    assert body not in repr(config)
    assert body not in caplog.text


def test_a_certificate_and_key_that_do_not_match_are_refused_without_echoing_them(tmp_path):
    first, second = generate_worker_tls(), generate_worker_tls()
    env = _env(first, POTIONUI_WORKER_TLS_KEY=second.private_key_pem)
    config = WorkerConfig.from_env(env)

    with pytest.raises(WorkerMisconfigured, match="matching PEM") as raised:
        config.tls_server_options(tmp_path)

    assert second.private_key_pem.split("\n")[1] not in str(raised.value)


def test_a_flattened_pem_with_escaped_newlines_is_restored(tmp_path):
    tls = generate_worker_tls()
    flat = {
        "POTIONUI_WORKER_TLS_CERT": tls.certificate_pem.strip().replace("\n", "\\n"),
        "POTIONUI_WORKER_TLS_KEY": tls.private_key_pem.strip().replace("\n", "\\n"),
    }

    options = WorkerConfig.from_env(_env(**flat)).tls_server_options(tmp_path)

    assert open(options["ssl_certfile"]).read().strip() == tls.certificate_pem.strip()


def test_uvicorn_builds_a_tls_context_of_at_least_version_1_2_from_the_options(tmp_path):
    options = WorkerConfig.from_env(_env(generate_worker_tls())).tls_server_options(tmp_path)

    server_config = uvicorn.Config(lambda scope, receive, send: None, **options)
    server_config.load()

    assert server_config.is_ssl is True
    assert server_config.ssl.minimum_version >= ssl.TLSVersion.TLSv1_2
