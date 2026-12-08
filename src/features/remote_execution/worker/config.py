"""Worker process configuration, read once from the environment at boot.

Deliberately not a Pydantic settings model wired to the PotionUI settings
table: a worker has no PotionUI database, so environment variables are the
only configuration surface it can have.
"""

from __future__ import annotations

import base64
import binascii
import os
import re
import ssl
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional


class WorkerMisconfigured(RuntimeError):
    """The worker cannot start because a required setting is missing."""


def _write_private_file(path: Path, text: str) -> Path:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="ascii", newline="\n") as handle:
        handle.write(text)
    return path


_PEM_MARKER = "-----"
_BASE64URL = re.compile(r"[A-Za-z0-9_-]+={0,2}")


def _decode_base64url(text: str) -> Optional[bytes]:
    if not _BASE64URL.fullmatch(text):
        return None
    unpadded = text.rstrip("=")
    try:
        return base64.urlsafe_b64decode(unpadded + "=" * (-len(unpadded) % 4))
    except (binascii.Error, ValueError):
        return None


def _der_to_pem(der: bytes, label: str) -> str:
    body = base64.b64encode(der).decode("ascii")
    lines = [body[start:start + 64] for start in range(0, len(body), 64)]
    return "\n".join([f"-----BEGIN {label}-----", *lines, f"-----END {label}-----"])


def _pem_from_env(value: Optional[str], label: str = "CERTIFICATE") -> Optional[str]:
    text = (value or "").strip()
    if not text:
        return None
    if text.startswith(_PEM_MARKER):
        if "\n" not in text:
            text = text.replace("\\n", "\n")
        return text + "\n"
    decoded = _decode_base64url(text)
    if decoded is None:
        return text + "\n"
    if decoded.startswith(_PEM_MARKER.encode("ascii")):
        return decoded.decode("ascii", errors="replace").strip() + "\n"
    if label == "CERTIFICATE":
        return ssl.DER_cert_to_PEM_cert(decoded)
    return _der_to_pem(decoded, label) + "\n"


@dataclass(frozen=True)
class WorkerConfig:
    token: str
    worker_id: str
    provider: str
    host: str
    port: int
    work_dir: Path
    artifacts_dir: Path
    #: None degrades compute_build_fingerprint() to a protocol-version-only
    #: value - see src.pipelines.remote_fingerprint.compute_build_fingerprint.
    build_id: Optional[str]
    #: None means "probe this host instead of trusting an operator override" -
    #: see src.bootstrap.worker_container._probe_default_device/_dtype.
    device: Optional[str]
    dtype: Optional[str]
    vram_limit_gb: Optional[float]
    #: The network-volume mount every staged model lands under, keyed by
    #: role/filename - see ModelBundleEntryV1.relative_path. Deliberately
    #: outside work_dir: a model depot is persistent across executions and
    #: (on RunPod) the mount PotionUI does not otherwise own. Defaulted so
    #: existing direct WorkerConfig(...) construction (tests predating the
    #: model depot) keeps working without naming it.
    model_dir: Path = Path("/models")
    tls_certificate_pem: Optional[str] = None
    tls_private_key_pem: Optional[str] = field(default=None, repr=False)

    @property
    def tls_enabled(self) -> bool:
        return self.tls_certificate_pem is not None and self.tls_private_key_pem is not None

    def tls_server_options(self, directory: Path) -> dict:
        if not self.tls_enabled:
            return {}
        certfile = _write_private_file(directory / "worker-tls-cert.pem", self.tls_certificate_pem)
        keyfile = _write_private_file(directory / "worker-tls-key.pem", self.tls_private_key_pem)
        try:
            ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(certfile, keyfile)
        except (ssl.SSLError, OSError) as exc:
            raise WorkerMisconfigured(
                "POTIONUI_WORKER_TLS_CERT and POTIONUI_WORKER_TLS_KEY do not hold a matching PEM "
                f"certificate and private key ({type(exc).__name__})"
            ) from None
        return {"ssl_certfile": str(certfile), "ssl_keyfile": str(keyfile)}

    def requested_device(self) -> str:
        """What this worker was asked to run on, for the handshake to report.

        Unset means the worker probes for itself
        (``src.bootstrap.worker_container._probe_default_device``), and that
        probe answers ``cpu`` for a *broken* CUDA install as readily as for a
        host that genuinely has no GPU. Reporting the request rather than that
        degraded result is the only way a dispatching host can tell a
        driver-too-old pod from a deliberate CPU worker.
        """
        return self.device or "cuda"

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "WorkerConfig":
        source = os.environ if env is None else env

        token = (source.get("POTIONUI_WORKER_TOKEN") or "").strip()
        if not token:
            raise WorkerMisconfigured(
                "POTIONUI_WORKER_TOKEN is required - refusing to start an "
                "unauthenticated worker"
            )

        tls_certificate_pem = _pem_from_env(source.get("POTIONUI_WORKER_TLS_CERT"))
        tls_private_key_pem = _pem_from_env(source.get("POTIONUI_WORKER_TLS_KEY"), "PRIVATE KEY")
        if (tls_certificate_pem is None) != (tls_private_key_pem is None):
            raise WorkerMisconfigured(
                "POTIONUI_WORKER_TLS_CERT and POTIONUI_WORKER_TLS_KEY must be set together - "
                "refusing to start with only one of them"
            )

        work_dir = Path(source.get("POTIONUI_WORKER_DIR", "./worker_data")).resolve()
        vram_raw = source.get("POTIONUI_WORKER_VRAM_GB")

        return cls(
            token=token,
            worker_id=source.get("POTIONUI_WORKER_ID") or f"worker-{uuid.uuid4().hex[:12]}",
            provider=source.get("POTIONUI_WORKER_PROVIDER", "manual"),
            host=source.get("POTIONUI_WORKER_HOST", "127.0.0.1"),
            port=int(source.get("POTIONUI_WORKER_PORT", "7690")),
            work_dir=work_dir,
            artifacts_dir=work_dir / "artifacts",
            model_dir=Path(source.get("POTIONUI_WORKER_MODEL_DIR", "/models")).resolve(),
            build_id=source.get("POTIONUI_BUILD_ID") or None,
            device=source.get("POTIONUI_WORKER_DEVICE") or None,
            dtype=source.get("POTIONUI_WORKER_DTYPE") or None,
            vram_limit_gb=float(vram_raw) if vram_raw else None,
            tls_certificate_pem=tls_certificate_pem,
            tls_private_key_pem=tls_private_key_pem,
        )
