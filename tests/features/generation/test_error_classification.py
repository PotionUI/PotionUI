"""Classifying a generation-ending exception into an actionable category."""

import errno

import httpx
import pytest
import safetensors
import torch

from src.features.generation.error_classification import (
    classification_for_code,
    classify_error_text,
    classify_generation_error,
    user_classification_for_code,
    worker_failure_category,
)
from src.features.remote_execution.transport import WorkerUnreachableError
from src.platform.runtime.cuda_allocator import WORKER_RESTART_ACTION, CudaAllocatorDamaged
from src.platform.runtime.native.errors import HostMemoryExhaustedError


def test_a_real_cuda_oom_classifies_as_cuda_oom():
    exc = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "cuda_oom"
    assert classification.suggestions


def test_a_cuda_oom_rewrapped_as_a_plain_runtime_error_still_classifies():
    """A pipe can catch the original torch exception deep in a call stack and
    re-raise a plain RuntimeError - the type is gone, but torch's own wording
    survives in the message. The classifier must still catch it."""
    exc = RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB (GPU 0; 23.99 GiB total)")

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "cuda_oom"


def test_a_driver_level_cuda_oom_classifies_as_cuda_oom():
    exc = torch.AcceleratorError("CUDA error: out of memory\nSearch for `cudaErrorMemoryAllocation'")

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "cuda_oom"


def test_another_accelerator_error_is_not_a_cuda_oom():
    exc = torch.AcceleratorError("CUDA error: an illegal memory access was encountered")

    assert classify_generation_error(exc).category == "unclassified"


def test_text_classification_recognises_a_driver_level_cuda_oom():
    classification = classify_error_text("CUDA error: out of memory\nCUDA kernel errors might be asynchronously reported")

    assert classification.category == "cuda_oom"


def test_a_cublas_execution_failure_classifies_as_cuda_oom():
    exc = RuntimeError("CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling `cublasGemmEx( handle, opa, opb, m, n, k )`")

    classification = classify_generation_error(exc)

    assert classification.category == "cuda_oom"
    assert classification.suggestions


def test_a_cublas_execution_failure_raised_as_an_accelerator_error_classifies_as_cuda_oom():
    exc = torch.AcceleratorError("CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling `cublasLtMatmul`")

    assert classify_generation_error(exc).category == "cuda_oom"


def test_text_classification_recognises_a_cublas_execution_failure():
    classification = classify_error_text("RuntimeError: CUDA error: CUBLAS_STATUS_EXECUTION_FAILED when calling `cublasGemmEx`")

    assert classification.category == "cuda_oom"


def test_a_text_encode_refused_for_its_working_memory_is_shown_as_a_host_ram_failure_not_a_gpu_one():
    from src.platform.runtime.native.memory.residency import TextEncodeWorkingMemoryError

    exc = TextEncodeWorkingMemoryError("MiniMax-H3-Image cannot read these 16 pictures", working_gb=56.0, room_gb=40.0)

    assert classify_generation_error(exc).category == "host_ram_oom"


def test_host_memory_exhausted_classifies_as_host_ram_oom():
    exc = HostMemoryExhaustedError("partial-residency streaming needs ~40.0GB pinned host RAM but only 8.0GB is free")

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "host_ram_oom"
    assert classification.suggestions


def test_a_missing_safetensors_file_classifies_as_missing_model_file():
    exc = FileNotFoundError("[Errno 2] No such file or directory: '/models/checkpoints/sdxl/model.safetensors'")

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "missing_model_file"
    assert classification.suggestions


def test_a_missing_mediapipe_task_file_classifies_as_missing_model_file():
    exc = FileNotFoundError("The MediaPipe face detection model is not installed (models/mediapipe/face_landmarker.task).")

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "missing_model_file"


def test_an_unselected_detector_model_classifies_as_model_not_selected():
    from src.platform.runtime.native.errors import ModelNotSelectedError

    exc = ModelNotSelectedError("detailer/native: no mediapipe face detector model selected")

    classification = classify_generation_error(exc)

    assert classification.category == "model_not_selected"
    assert classification.suggestions
    assert user_classification_for_code("model_not_selected").category == "model_not_selected"


def test_a_missing_file_without_a_model_extension_does_not_classify_as_missing_model_file():
    """Conservative: a FileNotFoundError for a config/JSON file is not
    necessarily a missing model weight."""
    exc = FileNotFoundError("[Errno 2] No such file or directory: '/models/checkpoints/sdxl/config.json'")

    classification = classify_generation_error(exc)

    assert classification is None or classification.category != "missing_model_file"


def test_disk_full_via_errno_classifies_as_disk_full():
    exc = OSError(errno.ENOSPC, "No space left on device")

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "disk_full"
    assert classification.suggestions


def test_disk_full_via_message_classifies_as_disk_full():
    exc = OSError("write failed: No space left on device")

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "disk_full"


def test_a_safetensors_error_classifies_as_corrupt_weights():
    exc = safetensors.SafetensorError("Error while deserializing header: header too large")

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "corrupt_weights"
    assert classification.suggestions


def test_an_http_401_classifies_as_auth_required():
    request = httpx.Request("GET", "https://example.invalid/api/model")
    response = httpx.Response(401, request=request)
    exc = httpx.HTTPStatusError("401 Unauthorized", request=request, response=response)

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "auth_required"
    assert classification.suggestions


def test_an_http_403_classifies_as_auth_required():
    request = httpx.Request("GET", "https://example.invalid/api/model")
    response = httpx.Response(403, request=request)
    exc = httpx.HTTPStatusError("403 Forbidden", request=request, response=response)

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "auth_required"


def test_a_worker_unreachable_error_classifies_as_backend_unreachable():
    exc = WorkerUnreachableError("could not reach worker at http://127.0.0.1:8099: connection refused")

    classification = classify_generation_error(exc)

    assert classification is not None
    assert classification.category == "backend_unreachable"
    assert classification.suggestions


def test_an_unrelated_exception_falls_back_to_a_neutral_classification():
    exc = ValueError("preset form is missing a required field")

    classification = classify_generation_error(exc)

    assert classification.category == "unclassified"
    assert classification.summary == "Something went wrong while generating."
    assert str(exc) not in classification.summary
    assert classification.suggestions


def test_an_exception_with_a_curated_detail_is_still_classified_safely():
    exc = ValueError("preset form is missing a required field")
    exc.detail = "Node 12 (KSampler): CUDA error"

    classification = classify_generation_error(exc)

    assert classification.category == "unclassified"
    assert "Node 12" not in classification.summary


def test_text_classification_recognises_a_rewrapped_missing_model_file():
    classification = classify_error_text("[Errno 2] No such file or directory: '/models/x/model.safetensors'")

    assert classification.category == "missing_model_file"


def test_text_classification_recognises_a_worker_that_cannot_be_reached():
    classification = classify_error_text("Remote worker unreachable: connection refused")

    assert classification.category == "backend_unreachable"


def test_text_classification_of_empty_text_is_unclassified():
    assert classify_error_text(None).category == "unclassified"


def test_an_unknown_code_resolves_to_the_unclassified_classification():
    classification = classification_for_code("no_such_code")

    assert classification.category == "unclassified"
    assert classification.summary == "Something went wrong while generating."


def test_every_classification_is_free_of_paths_and_exception_names():
    for code in ("cuda_oom", "host_ram_oom", "missing_model_file", "disk_full",
                 "corrupt_weights", "auth_required", "backend_unreachable", "unclassified"):
        classification = classification_for_code(code)
        text = " ".join([classification.summary, *classification.suggestions])
        assert classification.category == code
        assert "/" not in text.replace("models/output", "").replace("URL/port", "")
        assert "Error" not in text
        assert "Traceback" not in text


def test_a_cloud_failure_with_context_leads_with_it():
    from src.pipelines.cloud import CloudRunError

    error = CloudRunError("credits", "Out of credits", context="Shot 3 of 4 failed. Shots 1-2 were kept.")

    classification = classify_generation_error(error)

    assert classification.category == "cloud_credits"
    assert classification.summary == "Shot 3 of 4 failed. Shots 1-2 were kept. The cloud provider account is out of credits."
    assert classify_generation_error(CloudRunError("credits", "x")).summary == "The cloud provider account is out of credits."


def test_the_wsl_allocator_failure_is_not_marked_when_the_driver_retries(monkeypatch):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "retry")
    monkeypatch.setattr(cuda_allocator, "_damage", None)

    classify_generation_error(RuntimeError("CUDA driver error: device not ready"))

    assert cuda_allocator.allocator_damage() is None


def test_classifying_a_failure_records_the_first_fatal_driver_oom(monkeypatch):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setattr(cuda_allocator, "_damage", None)
    monkeypatch.setattr(cuda_allocator, "_stop_growing_expandable_segments", lambda: None)
    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "fatal")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    classify_generation_error(RuntimeError("CUDA driver error: device not ready"))

    assert cuda_allocator.allocator_damage() == "CUDA driver error: device not ready"


def test_the_refusal_of_a_damaged_process_asks_for_a_restart():
    from src.platform.runtime.cuda_allocator import RESTART_ACTION, CudaAllocatorDamaged

    classification = classify_generation_error(CudaAllocatorDamaged("CUDA driver error: device not ready"))

    assert classification.category == "gpu_restart_required"
    assert classification.summary.startswith("This process can no longer use the GPU")
    assert classification.suggestions == [RESTART_ACTION]


def test_a_driver_oom_is_a_restart_only_once_the_allocator_is_damaged(monkeypatch):
    from src.platform.runtime import cuda_allocator

    exc = RuntimeError("CUDA driver error: device not ready")
    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "retry")
    monkeypatch.setattr(cuda_allocator, "_damage", None)
    assert classify_generation_error(exc).category == "cuda_oom"

    monkeypatch.setattr(cuda_allocator, "_damage", "CUDA driver error: device not ready")
    assert classify_generation_error(exc).category == "gpu_restart_required"
    assert classify_generation_error(torch.cuda.OutOfMemoryError("CUDA out of memory")).category == "cuda_oom"


@pytest.mark.parametrize("text", ["CUDA driver error: device not ready", "CUDA driver error: out of memory"])
def test_the_driver_oom_that_damages_the_allocator_asks_for_a_restart_at_once(monkeypatch, text):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setattr(cuda_allocator, "_damage", None)
    monkeypatch.setattr(cuda_allocator, "_stop_growing_expandable_segments", lambda: None)
    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "fatal")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    classification = classify_generation_error(RuntimeError(text))

    assert classification.category == "gpu_restart_required"
    assert cuda_allocator.allocator_damage() == text


def test_a_stored_refusal_reads_as_a_restart_from_its_text():
    text = "CudaAllocatorDamaged: A CUDA out-of-memory left this process's GPU allocator unusable. This process can no longer use the GPU: restart it"

    assert classify_error_text(text).category == "gpu_restart_required"


def test_users_are_told_to_ask_for_a_restart():
    from src.features.generation.error_classification import user_classification_for_code

    copy = user_classification_for_code("gpu_restart_required", video=True)

    assert copy.summary == "The server's GPU needs a restart before it can generate again."
    assert copy.suggestions == ["Ask your administrator to restart the backend"]


def test_the_wsl_allocator_failure_classifies_as_cuda_oom(monkeypatch):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "retry")
    exc = RuntimeError("CUDA driver error: device not ready")

    classification = classify_generation_error(exc)

    assert classification.category == "cuda_oom"
    assert classification.suggestions


@pytest.mark.parametrize("text", ["CUDA driver error: device not ready", "CUDA driver error: out of memory"])
def test_a_driver_oom_reads_as_cuda_oom_from_its_text_where_the_driver_retries(monkeypatch, text):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "retry")

    assert classify_error_text(text).category == "cuda_oom"
    assert classify_error_text(f"RuntimeError: {text}").category == "cuda_oom"


@pytest.mark.parametrize("text", ["CUDA driver error: device not ready", "CUDA driver error: out of memory"])
def test_a_driver_oom_read_from_text_asks_for_a_restart_only_in_a_damaged_process(monkeypatch, text):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "fatal")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    damage = "CUDA driver error: device not ready"
    monkeypatch.setattr(cuda_allocator, "_damage", damage)

    assert classify_error_text(f"RuntimeError: {text}").category == "gpu_restart_required"
    assert classify_error_text(f"RuntimeError: {text}").suggestions == [cuda_allocator.RESTART_ACTION]
    assert cuda_allocator.allocator_damage() == damage


@pytest.mark.parametrize("text", ["CUDA driver error: device not ready", "CUDA driver error: out of memory"])
def test_a_driver_oom_read_from_a_worker_or_an_old_row_reads_as_an_oom_in_a_healthy_process(monkeypatch, text):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "fatal")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setattr(cuda_allocator, "_damage", None)

    classification = classify_error_text(f"RuntimeError: {text}")

    assert classification.category == "cuda_oom"
    assert cuda_allocator.RESTART_ACTION not in classification.suggestions
    assert cuda_allocator.allocator_damage() is None


def test_the_text_of_a_driver_oom_is_classified_like_the_exception_under_either_policy(monkeypatch):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setattr(cuda_allocator, "_damage", None)
    monkeypatch.setattr(cuda_allocator, "_stop_growing_expandable_segments", lambda: None)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    exc = RuntimeError("CUDA driver error: device not ready")
    for policy in ("retry", "fatal"):
        monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, policy)
        monkeypatch.setattr(cuda_allocator, "_damage", None)

        expected = classify_generation_error(exc).category

        assert classify_error_text(f"RuntimeError: {exc}").category == expected, policy


def test_a_plain_cuda_oom_text_never_asks_for_a_restart(monkeypatch):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "fatal")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    assert classify_error_text("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB").category == "cuda_oom"


def test_another_driver_error_is_not_read_as_an_oom_from_its_text(monkeypatch):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "fatal")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    assert classify_error_text("RuntimeError: CUDA driver error: invalid argument").category == "unclassified"


def test_a_workers_refusal_asks_for_the_worker_restart_not_the_backend():
    classification = classification_for_code("worker_gpu_restart_required")

    assert classification.category == "worker_gpu_restart_required"
    assert classification.summary.startswith("A CUDA out-of-memory left the remote worker's GPU allocator")
    assert classification.suggestions == [WORKER_RESTART_ACTION]
    assert "Restart Backend" not in classification.summary


@pytest.mark.parametrize("cause", ["CUDA driver error: device not ready", None])
def test_a_stored_worker_refusal_reads_as_a_worker_restart_from_its_text(cause):
    text = f"CudaAllocatorDamaged: {CudaAllocatorDamaged(cause, worker=True)}"

    assert classify_error_text(text).category == "worker_gpu_restart_required"


def test_a_stored_process_refusal_stays_a_restart_of_the_process():
    text = str(CudaAllocatorDamaged("CUDA driver error: device not ready"))

    assert classify_error_text(text).category == "gpu_restart_required"


def test_the_worker_restart_summary_reads_back_as_a_worker_restart():
    summary = classification_for_code("worker_gpu_restart_required").summary

    assert classify_error_text(summary).category == "worker_gpu_restart_required"


def test_users_are_told_to_ask_for_the_worker_restart():
    copy = user_classification_for_code("worker_gpu_restart_required", video=True)

    assert copy.summary == "The server's GPU needs a restart before it can generate again."
    assert copy.suggestions == ["Ask your administrator to restart the worker"]


@pytest.mark.parametrize("cause", ["CUDA driver error: device not ready", None])
def test_a_worker_refusal_is_not_read_as_its_own_restart_by_a_host_without_the_worker_category(monkeypatch, cause):
    from src.features.generation import error_classification
    from src.platform.runtime import cuda_allocator

    monkeypatch.setattr(cuda_allocator, "_damage", None)
    monkeypatch.setattr(
        error_classification,
        "_TEXT_CHECKS",
        tuple(check for check in error_classification._TEXT_CHECKS if check[0] != "worker_gpu_restart_required"),
    )

    category = classify_error_text(str(CudaAllocatorDamaged(cause, worker=True))).category

    assert category != "gpu_restart_required"


@pytest.mark.parametrize("code", ["cuda_oom", "host_ram_oom", "missing_model_file", "worker_gpu_restart_required"])
def test_a_workers_code_the_host_knows_is_kept(code):
    assert worker_failure_category(code, "whatever the message says") == code


def test_a_worker_never_hands_the_host_its_own_restart_category():
    assert worker_failure_category("gpu_restart_required", "anything") == "worker_gpu_restart_required"


@pytest.mark.parametrize(
    ("code", "text", "category"),
    [
        ("pipe_failed", "CUDA driver error: device not ready", "cuda_oom"),
        ("pipe_failed", "CUDA out of memory. Tried to allocate 2.00 GiB", "cuda_oom"),
        ("worker_error", "No such file or directory: /models/a.safetensors", "missing_model_file"),
        (None, "This process can no longer use the GPU: restart it", "unclassified"),
        ("pipe_failed", "boom", "unclassified"),
        ("pipe_failed", None, "unclassified"),
    ],
)
def test_a_workers_code_the_host_does_not_know_falls_back_to_the_text(code, text, category):
    assert worker_failure_category(code, text) == category


def test_a_worker_text_never_asks_a_damaged_host_for_its_own_restart(monkeypatch):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setattr(cuda_allocator, "_damage", "CUDA driver error: device not ready")

    assert classify_error_text("CUDA driver error: device not ready").category == "gpu_restart_required"
    assert worker_failure_category("pipe_failed", "CUDA driver error: device not ready") == "cuda_oom"


def test_a_worker_text_never_marks_the_host(monkeypatch):
    from src.platform.runtime import cuda_allocator

    monkeypatch.setattr(cuda_allocator, "_damage", None)
    monkeypatch.setenv(cuda_allocator.DRIVER_OOM_POLICY_ENV, "fatal")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    worker_failure_category("pipe_failed", "CUDA driver error: device not ready")

    assert cuda_allocator.allocator_damage() is None
