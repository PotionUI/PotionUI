"""Shared model-loader helpers for the native single/multi-DiT loader pipes.

Every native model-loader pipe (Anima, Flux, Krea-2, Qwen, Wan22, Z-Image)
re-implemented the same private helpers for resolving a model-picker file
path, filtering active LoRAs, reading the VRAM budget off the ``GPU`` service,
and applying a LoRA stack to a loaded DiT. This module is the single copy;
callers pass a ``log_tag`` (e.g. ``"MODEL LOADER FLUX"``) to preserve their
existing per-preset log lines.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from src.platform.observability.profiling import get_profiler
from src.platform.runtime.model_lifecycle.lifecycle import get_model_lifecycle
from src.platform.runtime.native.engine import NativeModel
from src.platform.runtime.native.io.safetensors_loader import load_torch_file
from src.platform.runtime.native.lora import AdapterApplication, apply_loras_with_report, parse_lora_window
from src.pipelines.contracts import logger
from src.pipelines.contracts import PipeInput
from src.pipelines.pipes._shared.generation.lora_cache import file_identity, lora_state_dict_cache
from src.pipelines.outputs import (
    Icon,
    ModelGenerationOutput,
    ModelsGenerationOutput,
    Progress,
    ProgressGenerationOutput,
)

COLD_LOAD_NOTE = (
    ". Loading this model for the first time — this can take a few minutes. "
    "Later runs start in seconds."
)


def path_of(component: Optional[Dict[str, Any]]) -> Optional[str]:
    """Pull a non-empty ``file_path`` out of a model-picker config dict."""
    if not component:
        return None
    path = component.get("file_path")
    if path is None or str(path).strip() == "":
        return None
    return str(path)


class ComponentProgress:
    """Emits one ``ProgressGenerationOutput`` per component of a multi-
    ``MODELS.acquire()`` loader pipe, so the frontend gets a real N-of-``total``
    fraction across the minutes a cold multi-GB load can take instead of a
    single static message for the whole thing.

    ``advance()`` is called once per component, in acquire order, BEFORE that
    component's ``acquire()`` call — so the emitted state describes the
    component about to load, not the one just finished. When ``cache_key``
    has no live entry in ``models`` yet (a cold, from-disk load rather than a
    warm cache reuse), ``COLD_LOAD_NOTE`` is appended so the user isn't left
    staring at a bar that looks stuck.
    """

    def __init__(self, generation_outputs: callable, models: Optional[Any], label: str, total: int) -> None:
        self._generation_outputs = generation_outputs
        self._models = models
        self._label = label
        self._total = total
        self._step = 0

    def advance(self, component: str, cache_key: str) -> None:
        step = self._step
        self._step += 1
        state = f"{self._label} — {component} ({step + 1} of {self._total})"
        is_cached = getattr(self._models, "is_cached", None)
        if callable(is_cached):
            if is_cached(cache_key):
                return
            state += COLD_LOAD_NOTE
        self._generation_outputs(ProgressGenerationOutput(
            state=state, progress=Progress(step, self._total), bar=False,
        ))


def _affects_audio(value: Any, path: Any, log_tag: str) -> bool:
    if value is None or isinstance(value, bool):
        return value is not False
    text = str(value).strip().lower()
    if text in ("", "true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise ValueError(
        f"[{log_tag or 'model_loader'}] LoRA {Path(str(path)).name} has an unreadable 'audio' "
        f"setting {value!r}; use true or false"
    )


LORA_OPTION_STEP_WINDOW = "step_window"
LORA_OPTION_AUDIO = "audio"


def active_loras(
    loras: Any, *, supported_options: FrozenSet[str] = frozenset(), log_tag: str = "",
) -> List[Dict[str, Any]]:
    """Selected LoRA entries with a real file and a non-zero weight.

    Each returned entry carries ``window``: a
    :class:`~src.platform.runtime.native.lora.LoraStepWindow` when the raw entry
    asked for one via ``step_start``/``step_end``, else ``None`` (the entry is
    baked into the model at load time, exactly as before windows existed).

    ``supported_options`` is the caller's declaration of which row options its
    loader/generator can actually honour (``LORA_OPTION_STEP_WINDOW``,
    ``LORA_OPTION_AUDIO``). An entry that asks for an option outside that set —
    a step window, or ``audio: false`` — raises rather than being silently
    baked/applied anyway: for the motivating ``krea2-turbo-sda`` case, an
    always-on application is a documented quality collapse, not a mild
    approximation, and the same reasoning holds for a LoRA a preset asked to
    keep out of the audio track.
    """
    out: List[Dict[str, Any]] = []
    for lora in loras or []:
        path = lora.get("file_path") or lora.get("model")
        weight = lora.get("weight", lora.get("strength"))
        if not path or str(path).strip() == "":
            continue
        try:
            if float(weight) == 0.0:
                continue
        except (TypeError, ValueError):
            continue
        window = parse_lora_window(lora)
        if window is not None and LORA_OPTION_STEP_WINDOW not in supported_options:
            raise ValueError(
                f"[{log_tag or 'model_loader'}] LoRA {Path(str(path)).name} requests a step window "
                f"({window.describe()}), but this model family bakes LoRAs into the model at load "
                f"time and cannot switch one off mid-generation. Remove step_start/step_end, or use "
                f"a family whose generator supports step windows."
            )
        audio = _affects_audio(lora.get("audio"), path, log_tag)
        if not audio and LORA_OPTION_AUDIO not in supported_options:
            raise ValueError(
                f"[{log_tag or 'model_loader'}] LoRA {Path(str(path)).name} is set to leave the audio "
                f"alone, but this model family cannot keep a LoRA out of its audio. Remove the "
                f"'audio: false' setting from this LoRA."
            )
        entry = {"file_path": str(path), "weight": float(weight), "window": window}
        if not audio:
            entry["audio"] = False
        out.append(entry)
    return out


def partition_step_windows(
    loras: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split :func:`active_loras` output into ``(baked, windowed)``.

    ``baked`` is applied at load and folded into the model's LoRA fingerprint;
    ``windowed`` is deliberately kept OUT of both — a windowed LoRA patched
    into a cached model would leak past its window into every later generation
    that reuses the cache entry.
    """
    baked = [lora for lora in loras if lora.get("window") is None]
    windowed = [lora for lora in loras if lora.get("window") is not None]
    return baked, windowed


@dataclass(frozen=True)
class LoraFileRead:
    """What obtaining one LoRA state dict cost.

    ``nbytes`` is the state dict's tensor footprint, not the file's size on
    disk: ``load_torch_file`` mmaps safetensors, so the read returns long
    before the pages it hands back have actually been faulted in, and the
    footprint is the number that predicts the later paging.

    ``cached`` says the parse was served from :mod:`lora_cache` rather than
    re-read, which is what makes ``seconds`` near-zero.
    """

    file_path: str
    nbytes: int
    seconds: float
    cached: bool = False


def _state_dict_bytes(state_dict: Dict[str, Any]) -> int:
    """Tensor footprint of a loaded state dict. Reads shape/dtype metadata
    only, so it never faults an mmapped tensor's pages in."""
    return sum(t.numel() * t.element_size() for t in state_dict.values() if hasattr(t, "numel"))


def _read_lora_file(file_path: str) -> Tuple[Dict[str, Any], LoraFileRead]:
    """One LoRA state dict plus its :class:`LoraFileRead`, marked for the
    profiler. Served from the parsed-LoRA cache when the file is unchanged
    since it was last read (see :mod:`lora_cache` for what "unchanged" means)."""
    started = time.perf_counter()

    def _parse() -> Tuple[Dict[str, Any], int]:
        state_dict = load_torch_file(file_path, device="cpu")[0]
        return state_dict, _state_dict_bytes(state_dict)

    state_dict, nbytes, hit = lora_state_dict_cache().get_or_load(file_path, _parse)
    read = LoraFileRead(file_path, nbytes, time.perf_counter() - started, cached=hit)
    get_profiler().mark("lora.file_read", file=Path(file_path).name,
                        bytes=read.nbytes, seconds=read.seconds, cached=hit)
    return state_dict, read


def read_lora_state_dict(file_path: str) -> Dict[str, Any]:
    """One LoRA state dict, through the parsed-LoRA cache.

    The public form of :func:`_read_lora_file` for a caller that does its own
    stack assembly (MiniMax-H3's VDN loader inspects each adapter's keys before
    deciding what to do with it) and would otherwise re-read the file itself,
    outside the cache, on every generation.
    """
    return _read_lora_file(file_path)[0]


def load_windowed_lora_stack(loras: List[Dict[str, Any]]) -> List[Any]:
    """Load windowed entries into the ``(state_dict, strength, window,
    file_path)`` 4-tuples :class:`~src.platform.runtime.native.lora.LoraStepWindowHook`
    toggles -- ``file_path`` is what the hook's application-evidence diagnostics
    use as the adapter's durable source identity (see ``AdapterApplication``);
    without it every windowed LoRA would report as an indistinguishable
    ``"window-lora[i]"`` placeholder.

    Rebuilds unconditionally; :func:`windowed_lora_stack` is the caller-facing
    form that skips the rebuild when the request has not changed.
    """
    started = time.perf_counter()
    stack: List[Any] = []
    total_bytes = 0
    for lora in loras:
        state_dict, read = _read_lora_file(lora["file_path"])
        total_bytes += read.nbytes
        stack.append((state_dict, lora["weight"], lora["window"], lora["file_path"]))
    get_profiler().mark("lora.windowed_stack", branch="rebuilt", files=len(stack),
                        bytes=total_bytes, seconds=time.perf_counter() - started)
    return stack


def _entry_stamp(lora: Dict[str, Any]) -> str:
    """One LoRA request's identity: which file, at what strength, in the state
    that file is in right now.

    The last part is the one that is easy to leave out and expensive to miss.
    A stack stamp of path and strength alone says a retrained adapter,
    overwritten at the same path, is the same request as the adapter it
    replaced -- so ``sync_loras`` no-ops and the DiT keeps sampling the OLD
    adapter, and a loader that folds the stamp into its MODELS fingerprint gets
    a cache hit on the same stale weights. Neither ever recovers while that DiT
    stays resident. ``mtime_ns`` and size are the same identity the parsed-LoRA
    cache keys on, so the two agree about what "changed" means.

    A file that cannot be stat'd stamps ``?``: no worse than the path-and-
    strength stamp this replaces, and it is about to fail the read anyway.
    """
    identity = file_identity(lora["file_path"])
    state = "?" if identity is None else f"{identity[1]}:{identity[2]}"
    audio = "" if lora.get("audio", True) else "~no-audio"
    return f"{lora['file_path']}@{lora['weight']}#{state}{audio}"


def lora_stack_fingerprint(loras: List[Dict[str, Any]]) -> str:
    """Stamp of a baked LoRA stack, empty for an empty stack.

    What every native loader compares to decide whether the resident weights
    already carry the requested adapters -- through ``sync_loras`` for the
    families whose DiT cache key is LoRA-independent, and through the MODELS
    fingerprint for the families that bust and reload.
    """
    return "+".join(_entry_stamp(lora) for lora in loras)


def windowed_stack_fingerprint(loras: List[Dict[str, Any]]) -> str:
    """Stamp of a windowed request: :func:`_entry_stamp` plus the window.

    ``window`` is a frozen ``LoraStepWindow``, so a start/end edit shows up
    here even when the file and weight are unchanged -- and a window edit
    genuinely changes the stack, since the hook toggles by index.
    """
    return "+".join(f"{_entry_stamp(lora)}{lora['window']}" for lora in loras) or "none"




# The native engine's tiering models activation/decode spikes explicitly
# (memory/tiering.py, calibrated against measured peaks), so the GPU manager's
# default 15% multiplicative margin would double-count the same reserve — on a
# 32GB card that stacked ~4.6GB (margin) + headroom and pushed a 26.3GB
# Krea-2 into partial-residency streaming. 3% covers allocator/driver slack.
_NATIVE_SAFETY_MARGIN = 0.97


def _lifecycle_for(pipe_input: PipeInput) -> Any:
    models = pipe_input.input.get("MODELS", None)
    return models if hasattr(models, "reclaim_foreign_vram") else get_model_lifecycle()


def _reclaim_for_budget(pipe_input: PipeInput, gpu: Any) -> float:
    lifecycle = _lifecycle_for(pipe_input)
    if lifecycle is None:
        return 0.0
    index = getattr(gpu, "device_index", 0)
    device = f"cuda:{index if isinstance(index, int) else 0}"
    try:
        lifecycle.reclaim_foreign_vram(device)
        idle = lifecycle.idle_resident_gb(device)
    except Exception:
        logger.warning("Reclaiming idle VRAM before the budget read failed; continuing", exc_info=True)
        return 0.0
    return float(idle) if isinstance(idle, (int, float)) and idle > 0 else 0.0


def vram_budget(pipe_input: PipeInput, vram_limit_gb: Any, log_tag: str) -> Optional[float]:
    """Read the VRAM budget off the ``GPU`` service, logging under ``log_tag``."""
    gpu = pipe_input.input.get("GPU", None)
    if gpu is None:
        return None
    reclaimable = _reclaim_for_budget(pipe_input, gpu)
    if reclaimable > 0.0:
        budget = gpu.get_vram_budget(vram_limit_gb, safety_margin=_NATIVE_SAFETY_MARGIN, reclaimable_gb=reclaimable)
    else:
        budget = gpu.get_vram_budget(vram_limit_gb, safety_margin=_NATIVE_SAFETY_MARGIN)
    logger.info("[%s] VRAM budget: %s", log_tag, budget)
    return budget


def load_lora_stack_timed(loras: List[Dict[str, Any]]) -> Tuple[List[Any], List[LoraFileRead]]:
    """:func:`load_lora_stack` plus one :class:`LoraFileRead` per entry, in the
    same order, for a caller that reports what the read cost."""
    stack: List[Any] = []
    reads: List[LoraFileRead] = []
    for lora in loras:
        state_dict, read = _read_lora_file(lora["file_path"])
        stack.append((state_dict, lora["weight"]))
        reads.append(read)
    return stack, reads


def load_lora_stack(loras: List[Dict[str, Any]]) -> List[Any]:
    """Load each LoRA file's state dict from disk (CPU) into the
    ``(state_dict, strength)`` stack shape ``apply_loras``/
    ``temporarily_applied_loras`` expect."""
    return load_lora_stack_timed(loras)[0]


def describe_lora_stack(reports: Sequence[AdapterApplication]) -> str:
    """One line saying what a LoRA stack cost and which application mode it
    landed in.

    The mode split is the part worth reading: an all-``runtime`` stack
    recomputes ``up @ down`` against the dequantised weight on EVERY forward of
    every one of those linears, so a stack that reports ``in-place 0 / runtime
    N`` is paying per-step for what an ``in-place N`` stack paid once at load.
    ``delta tensors on`` names where the staged rank factors ended up (see
    ``lora/apply.py``'s ``_stage_runtime_deltas``) -- anything but the compute
    device there means a host-to-device copy per forward.
    """
    source_mb = sum(r.source_bytes for r in reports) / (1024 ** 2)
    staged_mb = sum(r.staged_bytes for r in reports) / (1024 ** 2)
    devices = sorted({r.staged_device for r in reports if r.staged_device})
    masked = sum(r.masked_params for r in reports)
    return (
        f"loras: {len(reports)} files, {source_mb:.1f} MB, "
        f"load {sum(r.load_seconds for r in reports):.2f}s, "
        f"apply {sum(r.apply_seconds for r in reports):.2f}s, "
        f"in-place {sum(r.inplace_params for r in reports)} / "
        f"runtime {sum(r.runtime_params for r in reports)}"
        f"{f' / row-masked {masked}' if masked else ''} linears, "
        f"delta tensors on {'+'.join(devices) or 'none'} ({staged_mb:.1f} MB)"
    )


def apply_loras_to(
    dit_model: NativeModel,
    loras: List[Dict[str, Any]],
    log_tag: str,
    generation_outputs: Optional[Callable] = None,
) -> List[AdapterApplication]:
    """Load and apply a LoRA stack onto ``dit_model``, logging under ``log_tag``.

    Returns the per-file application evidence (see ``AdapterApplication``) in
    ``loras`` order — ``[]`` for an empty stack. When ``generation_outputs``
    is given, a stack carrying any zero-effect or partially-ignored adapter
    also gets surfaced through it (see ``emit_lora_application_diagnostics``).
    Most callers pass ``None`` here and instead stash the returned evidence
    on ``dit_model`` and surface it once, after the acquire, via
    ``reemit_lora_application_diagnostics`` — that path also covers a
    ``MODELS`` cache HIT, which never calls this function at all.
    """
    if not loras:
        return []
    stack, reads = load_lora_stack_timed(loras)
    file_paths = [lora["file_path"] for lora in loras]
    patched, unmatched, reports = apply_loras_with_report(dit_model.module, stack, names=file_paths)
    reports = [replace(report, load_seconds=read.seconds, source_bytes=read.nbytes)
               for report, read in zip(reports, reads)]
    logger.info("[%s] %s", log_tag, describe_lora_stack(reports))
    if patched == 0:
        # A fully-unmatched stack means the LoRA had NO effect on the output —
        # silent-looking from the UI, so surface it loudly with enough detail
        # (the first unmatched stems) to identify the trainer's key dialect.
        names = ", ".join(Path(path).name for path in file_paths)
        logger.warning(
            "[%s] LoRA(s) had NO effect (%s): 0 params patched, %d unmatched keys. "
            "This architecture did not recognise the LoRA's key naming; first unmatched: %s",
            log_tag, names, len(unmatched), unmatched[:5],
        )
        emit_lora_application_diagnostics(generation_outputs, reports, log_tag)
        return reports
    logger.info("[%s] applied %d LoRA(s): %d params patched, %d unmatched keys",
                log_tag, len(loras), patched, len(unmatched))
    if unmatched:
        # Show the shape of what didn't match at INFO — a large unmatched set is
        # usually a whole sub-model (e.g. a text-encoder LoRA half we don't
        # apply) or an unknown dialect, and the stems identify which.
        logger.info("[%s] first unmatched LoRA keys: %s", log_tag, unmatched[:6])
    emit_lora_application_diagnostics(generation_outputs, reports, log_tag)
    return reports


def _bounded_source_id(source: str) -> str:
    """A bounded, directory-disambiguating identifier for a LoRA's ``source``.

    ``ModelGenerationOutput.name`` (``Path(source).stem``) is a friendly
    label, not an identifier — two trainers both shipping a
    ``v1.safetensors`` collapse to the same display name, and evidence keyed
    only on that name for two different files is not durable evidence at
    all. This is the last TWO path segments (parent dir + filename) plus an
    8-hex-char hash of the FULL source string, so it stays short (bounded)
    while remaining unique per distinct source even when the friendly name
    collides. A non-path source (the step-window hook's positional
    ``"window-lora[i]"`` placeholder, absent a real file) degrades to just
    that string plus its own hash — still bounded, still unique per label.
    """
    parts = Path(source).parts
    short = "/".join(parts[-2:]) if len(parts) >= 2 else (parts[-1] if parts else source)
    digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:8]
    return f"{short}#{digest}"


def emit_lora_application_diagnostics(
    generation_outputs: Optional[Callable],
    reports: Sequence[AdapterApplication],
    log_tag: str,
) -> None:
    """Surface per-adapter LoRA application evidence to the generation stream.

    A no-op when ``generation_outputs`` is ``None`` (a caller that has none
    to thread through, e.g. a direct/unit-test call) or when every adapter
    fully matched with nothing ignored — the common case stays exactly as
    quiet as before this existed. Otherwise
    emits ONE ``ProgressGenerationOutput`` warning, the same
    ``icon=Icon(name="alert-triangle")`` idiom generator pipes already use
    for a generation-visible caveat, plus one ``ModelsGenerationOutput``
    carrying the per-adapter evidence — captured durably into the
    generation's run report by the existing pipe_artifact recording, and
    distinct from the *requested* stack identity a loader's
    ``describe_models()`` emits up front. Each entry carries both the
    friendly ``name`` AND the unambiguous ``source_id`` (see
    :func:`_bounded_source_id`) plus a bounded sample of its unmatched keys,
    so the durable evidence distinguishes same-named files in different
    directories and keeps enough of the "why" to diagnose without the raw
    request needing to be replayed.
    """
    if generation_outputs is None or not reports:
        return
    flagged = [r for r in reports if r.zero_effect or r.unmatched_keys or r.ignored]
    if not flagged:
        return
    message = (
        f"[{log_tag}] one or more LoRAs had no effect on the output"
        if any(r.zero_effect for r in flagged)
        else f"[{log_tag}] one or more LoRAs applied only partially"
    )
    generation_outputs(ProgressGenerationOutput(state=message, icon=Icon(name="alert-triangle")))
    generation_outputs(ModelsGenerationOutput(models=[
        ModelGenerationOutput(
            name=Path(r.source).stem,
            type="lora",
            matched_params=r.matched_params,
            unmatched_keys=r.unmatched_keys,
            zero_effect=r.zero_effect,
            ignored=[f"{ic.kind}×{ic.count}" for ic in r.ignored] or None,
            source_id=_bounded_source_id(r.source),
            unmatched_sample=list(r.unmatched_sample) or None,
            reason=r.reason,
        )
        for r in reports
    ]))


def reemit_lora_application_diagnostics(
    dit_model: NativeModel,
    generation_outputs: Optional[Callable],
    log_tag: str,
) -> None:
    """Re-surface whatever LoRA application evidence is stashed on
    ``dit_model`` (``_active_lora_application`` — set by ``apply_loras_to``/
    ``sync_loras`` the last time this DiT's stack was actually applied),
    once per generation, regardless of whether THIS acquire was a fresh load
    or a cache hit reusing already-patched weights.

    For the families whose ``MODELS`` fingerprint folds in the LoRA stack
    (Anima/Qwen/Z-Image/LTX/MiniMax-H3/Wan22 — a stack change busts the cache
    and reloads), a cache HIT never re-runs ``load_dit``/``apply_loras_to``
    at all, so nothing about that stack would otherwise be re-announced on a
    later generation reusing it; this call, right after acquiring the DiT
    component, is the loader's one fixed point for surfacing it regardless
    of hit or miss. Flux/Krea-2 get the same guarantee from ``sync_loras``
    itself (its own cache-HIT no-op branch) and must NOT also call this on
    the path ``sync_loras`` already ran on — only on the uncached direct-load
    branch neither of them ever reaches.
    """
    emit_lora_application_diagnostics(
        generation_outputs, getattr(dit_model, "_active_lora_application", ()), log_tag,
    )
