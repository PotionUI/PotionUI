from __future__ import annotations

import errno
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from src.pipelines.cloud import CloudRunError
from src.platform.runtime.cuda_allocator import (
    DRIVER_OOM_MESSAGES,
    RESTART_ACTION,
    WORKER_RESTART_ACTION,
    allocator_damage,
    needs_gpu_restart,
    record_driver_oom,
)

_CUDA_OOM_MARKERS = (
    "cuda out of memory",
    "cuda error: out of memory",
    "hip out of memory",
    "cublas_status_execution_failed",
)

_DRIVER_OOM_MARKERS = tuple(message.lower() for message in DRIVER_OOM_MESSAGES)

_MODEL_FILE_EXTENSIONS = (
    ".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx", ".task",
)

_MISSING_FILE_MARKERS = ("no such file or directory", "file not found", "does not exist")

_DISK_FULL_MARKERS = ("no space left on device",)

_CORRUPT_WEIGHTS_MARKERS = (
    "headertoolarge",
    "invalid header",
    "header too large",
    "error while deserializing header",
)

_AUTH_REQUIRED_MARKERS = ("401 unauthorized", "403 forbidden", "http 401", "http 403")

_BACKEND_UNREACHABLE_MARKERS = (
    "worker unreachable",
    "connection refused",
    "could not reach",
    "failed to establish a new connection",
)

UNCLASSIFIED = "unclassified"

WORKER_GPU_RESTART_REQUIRED = "worker_gpu_restart_required"

_CATEGORIES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "cuda_oom": (
        "Ran out of GPU memory (VRAM) during generation.",
        (
            "Lower the resolution one tier",
            "Reduce the frame count (video presets only)",
            "Switch to an fp8 or smaller model variant",
            "Close other applications using the GPU",
        ),
    ),
    "gpu_restart_required": (
        "This process can no longer use the GPU: a CUDA out-of-memory left its memory allocator unusable. "
        "Restart Backend (Administration > Backends) before the next generation.",
        (RESTART_ACTION,),
    ),
    WORKER_GPU_RESTART_REQUIRED: (
        "A CUDA out-of-memory left the remote worker's GPU allocator unusable. "
        "Restart the worker process (or its container) before the next generation.",
        (WORKER_RESTART_ACTION,),
    ),
    "host_ram_oom": (
        "Ran out of host RAM while streaming model weights.",
        (
            "Switch to a smaller model variant",
            "Try a different model family with a lighter memory footprint",
        ),
    ),
    "missing_model_file": (
        "A model file this preset needs is missing.",
        (
            "Re-download the model from Models -> Downloads",
            "Check the file wasn't moved or deleted on disk",
        ),
    ),
    "model_not_selected": (
        "A model this preset needs was not selected.",
        (
            "Pick the model in the preset's model fields",
            "If the picker offers none, assign the model to the user or a group they belong to in Administration -> Models",
        ),
    ),
    "disk_full": (
        "The disk is full.",
        (
            "Free up space on the drive backing your models/output directories",
            "Remove old outputs or unused model checkpoints",
        ),
    ),
    "corrupt_weights": (
        "A model file appears corrupted or incomplete.",
        (
            "Delete the local copy and re-download it from Models -> Downloads",
            "The download may have been interrupted - try again",
        ),
    ),
    "auth_required": (
        "The source requires credentials.",
        ("Add or refresh the provider's credentials in Administration -> Plugins",),
    ),
    "backend_unreachable": (
        "Could not reach the configured backend.",
        (
            "Check the backend is running and reachable",
            "Verify the backend's URL/port in Administration -> Backends",
        ),
    ),
    "banned_prompt": (
        "This prompt was refused by this server's content policy.",
        ("Rephrase the prompt and try again",),
    ),
    "content_blocked": (
        "Blocked by content policy.",
        (
            "Try a different prompt or seed",
            "Ask your administrator about the content policy",
        ),
    ),
    "content_check_unavailable": (
        "Content check unavailable.",
        ("Ask your administrator to install the content check model",),
    ),
    "cloud_auth": (
        "The cloud provider rejected the API key.",
        ("Ask your administrator to check the key in Administration -> Backends",),
    ),
    "cloud_credits": (
        "The cloud provider account is out of credits.",
        ("Ask your administrator to top up the provider account",),
    ),
    "cloud_refused": (
        "The cloud provider refused this request.",
        (
            "Try a different prompt or input",
            "Ask your administrator about the provider's content rules",
        ),
    ),
    "cloud_rate_limited": (
        "The cloud provider is rate limiting requests.",
        ("Wait a little and try again",),
    ),
    "cloud_invalid_request": (
        "The cloud provider rejected the request settings.",
        ("Change the settings or the input files and try again",),
    ),
    "cloud_unavailable": (
        "The cloud provider is temporarily unavailable.",
        ("Try again in a few minutes",),
    ),
    "cloud_timeout": (
        "The cloud provider did not finish in time.",
        (
            "Try again",
            "Ask your administrator to raise the backend's time limit",
        ),
    ),
    "cloud_failed": (
        "The cloud provider could not complete the request.",
        ("Try again", "Try a different model"),
    ),
    "cloud_expired": (
        "The cloud provider's result expired before it could be downloaded.",
        ("Try again",),
    ),
    UNCLASSIFIED: (
        "Something went wrong while generating.",
        (
            "Try again",
            "If it keeps failing, send the error ID to your administrator",
        ),
    ),
}

ERROR_CATEGORIES: Tuple[str, ...] = tuple(_CATEGORIES)

_ASK_ADMIN = "Send the error ID to your administrator"

_USER_CATEGORIES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "cuda_oom": (
        "This was too much for the server's GPU right now.",
        ("Try a lower resolution", "Try again in a moment"),
    ),
    "gpu_restart_required": (
        "The server's GPU needs a restart before it can generate again.",
        ("Ask your administrator to restart the backend",),
    ),
    WORKER_GPU_RESTART_REQUIRED: (
        "The server's GPU needs a restart before it can generate again.",
        ("Ask your administrator to restart the worker",),
    ),
    "host_ram_oom": (
        "This was too much for the server's memory right now.",
        ("Try again in a moment", "If it keeps happening, send the error ID to your administrator"),
    ),
    "missing_model_file": (
        "A model this needs isn't available on the server.",
        ("Try a different model", _ASK_ADMIN),
    ),
    "model_not_selected": (
        "A model this needs isn't available to your account.",
        ("Try a different model", _ASK_ADMIN),
    ),
    "disk_full": (
        "The server has run out of storage space.",
        (_ASK_ADMIN,),
    ),
    "corrupt_weights": (
        "A model this needs is damaged on the server.",
        ("Try a different model", _ASK_ADMIN),
    ),
    "auth_required": (
        "The server couldn't get access to a model this needs.",
        (_ASK_ADMIN,),
    ),
    "backend_unreachable": (
        "The server that runs generations couldn't be reached.",
        ("Try again in a moment",),
    ),
    "banned_prompt": (
        "This prompt was refused by this server's content policy.",
        ("Rephrase the prompt and try again",),
    ),
    "content_blocked": (
        "Blocked by content policy.",
        (
            "Try a different prompt or seed",
            "Ask your administrator about the content policy",
        ),
    ),
    "content_check_unavailable": (
        "Content check unavailable.",
        (_ASK_ADMIN,),
    ),
    "cloud_auth": (
        "The online generation service isn't available on this server right now.",
        (_ASK_ADMIN,),
    ),
    "cloud_credits": (
        "The online generation service has run out of credits.",
        (_ASK_ADMIN,),
    ),
    "cloud_refused": (
        "The online generation service refused this request.",
        ("Try a different prompt or input",),
    ),
    "cloud_rate_limited": (
        "The online generation service is busy right now.",
        ("Wait a little and try again",),
    ),
    "cloud_invalid_request": (
        "The online generation service couldn't use these settings.",
        ("Change the settings or the input files and try again",),
    ),
    "cloud_unavailable": (
        "The online generation service is temporarily unavailable.",
        ("Try again in a few minutes",),
    ),
    "cloud_timeout": (
        "The online generation service took too long.",
        ("Try again",),
    ),
    "cloud_failed": (
        "The online generation service couldn't finish this request.",
        ("Try again", "Try a different model"),
    ),
    "cloud_expired": (
        "The result expired before it could be saved.",
        ("Try again",),
    ),
    UNCLASSIFIED: (
        "Something went wrong while generating.",
        ("Try again", "If it keeps happening, send the error ID to your administrator"),
    ),
}

_VIDEO_USER_HINTS: Dict[str, Tuple[str, ...]] = {
    "cuda_oom": ("Try a lower resolution", "Try fewer frames"),
}


@dataclass
class ErrorClassification:
    category: str
    summary: str
    suggestions: List[str] = field(default_factory=list)


def classification_for_code(code: Optional[str]) -> ErrorClassification:
    category = code if code in _CATEGORIES else UNCLASSIFIED
    summary, suggestions = _CATEGORIES[category]
    return ErrorClassification(category=category, summary=summary, suggestions=list(suggestions))


def user_classification_for_code(code: Optional[str], video: bool = False) -> ErrorClassification:
    category = code if code in _USER_CATEGORIES else UNCLASSIFIED
    summary, suggestions = _USER_CATEGORIES[category]
    if video:
        suggestions = _VIDEO_USER_HINTS.get(category, suggestions)
    return ErrorClassification(category=category, summary=summary, suggestions=list(suggestions))


def classify_generation_error(exc: BaseException) -> ErrorClassification:
    if isinstance(exc, CloudRunError):
        classification = classification_for_code(f"cloud_{exc.kind}")
        context = getattr(exc, "context", "")
        if context:
            classification.summary = f"{context} {classification.summary}"
        return classification
    record_driver_oom(exc)
    for category, matches in _EXCEPTION_CHECKS:
        if matches(exc):
            return classification_for_code(category)
    return classify_error_text(str(exc))


def classify_error_text(text: Optional[str]) -> ErrorClassification:
    message = (text or "").lower()
    for category, matches in _TEXT_CHECKS:
        if matches(message):
            return classification_for_code(category)
    return classification_for_code(UNCLASSIFIED)


def worker_failure_category(code: Optional[str], text: Optional[str]) -> str:
    if code == "gpu_restart_required":
        return WORKER_GPU_RESTART_REQUIRED
    if code in _CATEGORIES:
        return code
    message = (text or "").lower()
    for category, matches in _TEXT_CHECKS:
        if category != "gpu_restart_required" and matches(message):
            return category
    return UNCLASSIFIED


def _has_any(message: str, markers: Tuple[str, ...]) -> bool:
    return any(marker in message for marker in markers)


def _text_is_missing_model_file(message: str) -> bool:
    return _has_any(message, _MISSING_FILE_MARKERS) and _has_any(message, _MODEL_FILE_EXTENSIONS)


def _text_is_fatal_driver_oom(message: str) -> bool:
    return _has_any(message, _DRIVER_OOM_MARKERS) and allocator_damage() is not None


def _text_is_cuda_oom(message: str) -> bool:
    return _has_any(message, _CUDA_OOM_MARKERS) or _has_any(message, _DRIVER_OOM_MARKERS)


_TEXT_CHECKS: Tuple[Tuple[str, Callable[[str], bool]], ...] = (
    (WORKER_GPU_RESTART_REQUIRED, lambda m: "worker's gpu allocator" in m),
    ("gpu_restart_required", lambda m: "can no longer use the gpu" in m),
    ("gpu_restart_required", _text_is_fatal_driver_oom),
    ("cuda_oom", _text_is_cuda_oom),
    ("missing_model_file", _text_is_missing_model_file),
    ("disk_full", lambda m: _has_any(m, _DISK_FULL_MARKERS)),
    ("corrupt_weights", lambda m: _has_any(m, _CORRUPT_WEIGHTS_MARKERS)),
    ("auth_required", lambda m: _has_any(m, _AUTH_REQUIRED_MARKERS)),
    ("backend_unreachable", lambda m: _has_any(m, _BACKEND_UNREACHABLE_MARKERS)),
)


def _is_cuda_oom(exc: BaseException) -> bool:
    from src.platform.runtime.native.errors import is_cuda_oom

    return is_cuda_oom(exc)


def _is_host_ram_exhausted(exc: BaseException) -> bool:
    from src.platform.runtime.native.errors import HostMemoryExhaustedError

    return isinstance(exc, HostMemoryExhaustedError)


def _is_missing_model_file(exc: BaseException) -> bool:
    return isinstance(exc, FileNotFoundError) and _has_any(str(exc).lower(), _MODEL_FILE_EXTENSIONS)


def _is_model_not_selected(exc: BaseException) -> bool:
    from src.platform.runtime.native.errors import ModelNotSelectedError

    return isinstance(exc, ModelNotSelectedError)

def _is_disk_full(exc: BaseException) -> bool:
    return isinstance(exc, OSError) and exc.errno == errno.ENOSPC


def _is_corrupt_weights(exc: BaseException) -> bool:
    try:
        import safetensors
    except ImportError:
        return False
    return isinstance(exc, safetensors.SafetensorError)


def _is_auth_required(exc: BaseException) -> bool:
    try:
        import httpx
    except ImportError:
        return False
    return isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (401, 403)


def _is_backend_unreachable(exc: BaseException) -> bool:
    from src.features.remote_execution.transport import WorkerUnreachableError

    if isinstance(exc, (WorkerUnreachableError, ConnectionError)):
        return True
    try:
        import httpx
    except ImportError:
        return False
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))


_EXCEPTION_CHECKS: Tuple[Tuple[str, Callable[[BaseException], bool]], ...] = (
    ("gpu_restart_required", needs_gpu_restart),
    ("cuda_oom", _is_cuda_oom),
    ("host_ram_oom", _is_host_ram_exhausted),
    ("missing_model_file", _is_missing_model_file),
    ("model_not_selected", _is_model_not_selected),
    ("disk_full", _is_disk_full),
    ("corrupt_weights", _is_corrupt_weights),
    ("auth_required", _is_auth_required),
    ("backend_unreachable", _is_backend_unreachable),
)
