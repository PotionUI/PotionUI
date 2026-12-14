import http.client
import ssl

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.x509.oid import NameOID

from src.platform.security.worker_tls import (
    WORKER_TLS_COMMON_NAME,
    WORKER_TLS_VALIDITY_DAYS,
    generate_worker_tls,
    worker_ssl_context,
)
from tests.platform.security.tls_loopback import serve_tls


def _get(port, context):
    connection = http.client.HTTPSConnection("127.0.0.1", port, context=context, timeout=5)
    try:
        connection.request("GET", "/")
        return connection.getresponse().read()
    finally:
        connection.close()


def test_generated_certificate_is_a_self_signed_p256_sha256_certificate():
    tls = generate_worker_tls()
    certificate = x509.load_pem_x509_certificate(tls.certificate_pem.encode())

    assert certificate.subject == certificate.issuer
    assert certificate.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value == WORKER_TLS_COMMON_NAME
    assert isinstance(certificate.signature_hash_algorithm, hashes.SHA256)
    assert certificate.public_key().curve.name == "secp256r1"
    assert (certificate.not_valid_after_utc - certificate.not_valid_before_utc).days >= WORKER_TLS_VALIDITY_DAYS
    certificate.verify_directly_issued_by(certificate)


def test_generated_private_key_matches_the_certificate():
    tls = generate_worker_tls()
    certificate = x509.load_pem_x509_certificate(tls.certificate_pem.encode())
    key = serialization.load_pem_private_key(tls.private_key_pem.encode(), password=None)

    public = serialization.PublicFormat.SubjectPublicKeyInfo
    pem = serialization.Encoding.PEM
    assert key.public_key().public_bytes(pem, public) == certificate.public_key().public_bytes(pem, public)


def test_two_generated_certificates_differ_in_serial_key_and_pem():
    first, second = generate_worker_tls(), generate_worker_tls()

    assert first.certificate_pem != second.certificate_pem
    assert first.private_key_pem != second.private_key_pem
    serials = {x509.load_pem_x509_certificate(t.certificate_pem.encode()).serial_number for t in (first, second)}
    assert len(serials) == 2


def test_the_private_key_is_not_in_the_repr():
    tls = generate_worker_tls()

    assert tls.private_key_pem not in repr(tls)
    assert "PRIVATE KEY" not in repr(tls)


def test_pinned_context_trusts_only_its_certificate_and_checks_no_hostname():
    context = worker_ssl_context(generate_worker_tls().certificate_pem)

    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is False
    assert context.minimum_version >= ssl.TLSVersion.TLSv1_2
    assert len(context.get_ca_certs()) == 1


def test_a_client_pinned_to_the_servers_certificate_connects_by_ip():
    tls = generate_worker_tls()
    with serve_tls(tls) as port:
        assert _get(port, worker_ssl_context(tls.certificate_pem)) == b"ok"


def test_a_client_pinned_to_a_different_certificate_is_rejected():
    served, other = generate_worker_tls(), generate_worker_tls()
    with serve_tls(served) as port:
        with pytest.raises(ssl.SSLCertVerificationError):
            _get(port, worker_ssl_context(other.certificate_pem))


def test_a_client_with_default_system_trust_is_rejected():
    with serve_tls(generate_worker_tls()) as port:
        with pytest.raises(ssl.SSLCertVerificationError):
            _get(port, ssl.create_default_context())


def test_a_garbage_pin_is_refused_at_context_build():
    with pytest.raises(ssl.SSLError):
        worker_ssl_context("not a certificate")
