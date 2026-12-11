"""Process-global GPU residency coordinator (ComfyUI ``load_models_gpu`` style).

The native engine loads each heavy component (DiT / text encoder / VAE) under its
own ``MODELS`` cache key and moves it to the GPU only for the phase that needs it.
But the phases run in *different pipes*: ``prompt_encoder`` encodes (needs the TE
on the GPU) before ``generator/*`` samples (needs the DiT on the GPU), and once a
generation leaves the DiT resident on the GPU, the next generation's encode would
have to squeeze the TE in beside a 24GB DiT — or silently fall back to a CPU
encode (the bug this fixes).

This coordinator is the missing seam: every ``NativeModel`` that moves to a CUDA
device registers here, and a phase that is about to claim VRAM calls
:meth:`ensure_free`, which offloads the least-recently-used resident component(s)
back to CPU/RAM until the request fits — exactly ComfyUI's "free memory then
load" behaviour, scoped to the native engine. It is deliberately *estimate
driven* (offload by known component sizes) so it is deterministic and unit
testable without a GPU; the caller empties the CUDA cache once afterwards to hand
the freed blocks back to the allocator.
"""

from __future__ import annotations

import itertools
import logging
import sys
import threading
import time
import weakref
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable, Iterable

import torch

from src.platform.runtime.cuda_allocator import driver_oom_retries
from src.platform.runtime.system_memory import get_system_memory
from src.platform.runtime.vram_cap import apply_vram_cap_bytes
from src.platform.settings.runtime_flags import runtime_flag

from ..errors import HostMemoryExhaustedError, retry_after_cuda_oom
from .text_encoder import (
    TextEncoderFootprint,
    TextEncoderPlacementSettings,
    encoder_gb_on_device,
    text_encoder_footprint,
    text_encoder_modules,
    text_encoder_placement_settings,
)
from .tiering import ComponentPlacement, plan_text_encoder_placement

logger = logging.getLogger(__name__)

_BYTES_PER_GB = 1024 ** 3
_ORPHAN_RECLAIM_DELAY_S = 1.0


def _reclaim_host_after_orphan_release(
    trim_host_allocator: Callable[[], None],
    empty_pinned_host_cache: Callable[[], None],
) -> None:
    try:
        trim_host_allocator()
        empty_pinned_host_cache()
        logger.info(
            "residency: an orphaned model's last reference was finally released; "
            "trimmed host allocator and released cached pinned host memory"
        )
    except Exception:
        logger.debug("residency: post-orphan-release reclaim failed", exc_info=True)


def device_index(device: str | torch.device) -> int:
    """CUDA ordinal for a device string (``"cuda"`` -> 0, ``"cuda:1"`` -> 1)."""
    s = str(device)
    if ":" in s:
        try:
            return int(s.split(":", 1)[1])
        except ValueError:  # pragma: no cover - malformed device string
            return 0
    return 0


def module_size_gb(module: Any) -> float:
    """Estimated resident size (params + buffers) of an ``nn.Module`` in GB.

    Sums the underlying ``nn.Module`` of a native wrapper: a ``NativeModel``
    exposes ``.module``; a composite text encoder (Flux1 = T5 + CLIP-L) exposes
    ``.t5`` / ``.clip_l`` each wrapping a ``.module``. Returns 0.0 for anything
    with no discoverable parameters (so it never blocks an offload decision).
    """
    seen: set[int] = set()
    total = 0

    def module_bytes(m: Any) -> int:
        inner = getattr(m, "module", m)
        if not isinstance(inner, torch.nn.Module) or id(inner) in seen:
            return 0
        seen.add(id(inner))
        tensors = list(inner.parameters()) + list(inner.buffers())
        return sum(t.numel() * t.element_size() for t in tensors)

    for attr in ("module", "t5", "clip_l"):
        sub = getattr(module, attr, None)
        if sub is not None:
            total += module_bytes(sub)
    if total == 0:
        total = module_bytes(module)
    return total / _BYTES_PER_GB


def _weights_gb_by_device(wrapper: Any) -> dict[str, float]:
    """Per-device byte census (GB) of every real parameter/buffer backing
    ``wrapper``.

    A single sentinel tensor's ``.device`` (the first cut of this check) can
    read "cuda:0" while the bulk of a large composite module is still on CPU —
    e.g. a small embedding or norm moved but the 48 transformer blocks behind
    it didn't — which would look identical to a correct move in a mark that
    only samples one tensor. Summing bytes per device instead makes a partial
    move impossible to hide: a healthy co-resident encode reports
    ``{"cuda:0": <full size>}``; a partial-move regression reports both
    ``"cuda:0"`` and ``"cpu"`` with the CPU share carrying the bulk of the
    bytes. Empty dict when no real module/tensor is discoverable.
    """
    totals: dict[str, int] = {}
    seen: set[int] = set()
    for real in _iter_real_modules(wrapper):
        for t in itertools.chain(real.parameters(), real.buffers()):
            if t is None or id(t) in seen:
                continue
            seen.add(id(t))
            dev = str(t.device)
            totals[dev] = totals.get(dev, 0) + t.numel() * t.element_size()
    return {dev: n / _BYTES_PER_GB for dev, n in totals.items()}


def _iter_real_modules(wrapper: Any) -> list[torch.nn.Module]:
    """Discover the actual ``nn.Module``(s) backing a native TE wrapper.

    Mirrors :func:`module_size_gb`'s discovery walk: a single-role wrapper
    exposes ``.module``; a composite (Flux1 = T5 + CLIP-L) exposes ``.t5``/
    ``.clip_l``, each in turn wrapping a ``.module``. Falls back to treating
    ``wrapper`` itself as the module when it already is one. Used so
    ``run_text_encode`` can move every real module in place even if some
    wrapper's own ``.to()`` fails to cascade to one of its parts.
    """
    seen: set[int] = set()
    found: list[torch.nn.Module] = []

    def add(m: Any) -> None:
        inner = getattr(m, "module", m)
        if isinstance(inner, torch.nn.Module) and id(inner) not in seen:
            seen.add(id(inner))
            found.append(inner)

    for attr in ("module", "t5", "clip_l"):
        sub = getattr(wrapper, attr, None)
        if sub is not None:
            add(sub)
    if not found:
        add(wrapper)
    return found


@dataclass
class _Entry:
    model_ref: "weakref.ref[Any]"
    device: str
    size_gb: float
    last_used: float
    # Set by mark_orphaned() when ModelLifecycle evicted this model's
    # cache entry but could not unload it immediately (something else held a
    # reference at that moment - see manager.py's _evict_entry A3 safety).
    # A later reclaim (ensure_free/offload_all) re-checks the refcount for an
    # orphaned entry and fully unloads it if the stale holder has since let
    # go, instead of unconditionally offloading it to host RAM where it would
    # sit forever with no cache entry pointing at it.
    orphaned: bool = False


class OffloadResult(list):
    """``list[Any]`` of components :meth:`GpuResidencyRegistry.offload_all`
    actually offloaded, plus the stats a caller reporting on the run (e.g. the
    Clear VRAM admin action) needs. Subclasses ``list`` so every existing
    truthiness/``len()``/membership/equality check on the return value keeps
    working unchanged.
    """

    def __init__(self, models: Iterable[Any] = (), *, freed_gb: float = 0.0, failed: Iterable[Any] = ()) -> None:
        super().__init__(models)
        self.freed_gb = freed_gb
        self.failed = list(failed)


class GpuResidencyRegistry:
    """Tracks GPU-resident native components and evicts LRU to free VRAM.

    Holds each component via ``weakref.ref`` — this registry must never be an
    ownership root. When ``ModelLifecycle`` drops a cache entry without
    an explicit unload (the refcount>2 fast path), the model's last strong
    reference dies with it; a strong-ref entry here would keep the whole
    GPU-resident component (a multi-GB DiT) alive forever, invisible to every
    eviction path. Dead refs are pruned opportunistically wherever entries
    are read.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[int, _Entry] = {}

    # -- registration (driven by NativeModel.move_to / offload) -------------

    def note_resident(self, model: Any, device: str | torch.device, size_gb: float) -> None:
        """Record that ``model`` now holds VRAM on ``device`` (cuda only)."""
        if not str(device).startswith("cuda"):
            self.note_offloaded(model)
            return
        with self._lock:
            self._prune_dead()
            self._entries[id(model)] = _Entry(
                weakref.ref(model), str(device), float(size_gb or 0.0), time.monotonic()
            )

    def note_offloaded(self, model: Any) -> None:
        """Record that ``model`` no longer holds VRAM."""
        with self._lock:
            self._entries.pop(id(model), None)

    def mark_orphaned(self, model: Any) -> None:
        """Flag a GPU-resident component whose owning cache entry was just
        evicted (fingerprint bust / preset switch) while still referenced
        elsewhere, so ``ModelLifecycle`` could not unload it (see
        ``_evict_entry``'s A3 safety - refcount>2 at eviction time). No-op if
        ``model`` isn't currently tracked (not GPU-resident, or already pruned).

        This does NOT unload anything itself - it only marks the entry so the
        next reclaim (``ensure_free``/``offload_all``) re-checks whether the
        stale holder has since released, and fully frees the model instead of
        parking it in host RAM forever with no cache entry left to reference
        it (exactly this sat at "final_rss 31.98GB" after a LoRA swap orphaned
        the old DiT).

        Also registers a ``weakref.finalize`` on ``model`` regardless of
        whether it's currently tracked here. This is the ONLY reliable
        catch-all: ``NativeModel.offload()`` calls ``note_offloaded()``, which
        removes the entry from ``_entries`` entirely - so once an orphaned
        entry has been offloaded once (exactly what the production evidence
        showed: TE-encode's ``ensure_free`` offloaded the orphaned DiT to host
        RAM), there is no SECOND chance for a later ``_reclaim`` call to catch
        it, because it is no longer GPU-resident/tracked at all. The
        finalizer has no such timing dependency - it fires exactly once,
        whenever the object's actual last reference (wherever it lives) goes
        away, and guarantees a host-allocator trim happens then, closing the
        "the freed multi-GB weights never get trimmed" gap regardless of
        which code path or how much later that release happens.
        """
        with self._lock:
            entry = self._entries.get(id(model))
            if entry is not None:
                entry.orphaned = True

        def _on_finally_released() -> None:
            try:
                from src.platform.runtime.model_lifecycle.lifecycle import (
                    empty_pinned_host_cache,
                    trim_host_allocator,
                )
            except Exception:
                logger.debug("residency: post-orphan-release reclaim unavailable", exc_info=True)
                return

            timer = threading.Timer(
                _ORPHAN_RECLAIM_DELAY_S,
                _reclaim_host_after_orphan_release,
                args=(trim_host_allocator, empty_pinned_host_cache),
            )
            timer.daemon = True
            timer.start()

        weakref.finalize(model, _on_finally_released)

    def _reclaim(self, model: Any, entry: "_Entry", *, guard_host_ram: bool = False) -> bool:
        """Free ``model``'s GPU residency: fully ``unload()`` an orphaned
        entry whose stale holder has (by now) actually released it, otherwise
        ``offload()`` to host RAM as before (a live holder may still need the
        weights - never unload out from under an active user).

        The refcount check mirrors ``ModelLifecycle._evict_entry``'s
        established convention (a cache-only value shows refcount==2 there:
        the local var + ``sys.getrefcount``'s own transient arg) with one more
        added for the local ``model`` parameter this method itself holds -
        measured empirically alongside the caller's own local reference during
        iteration. Never raises: a failed unload attempt falls back to the
        always-safe offload path.

        With ``guard_host_ram``, an offload that would need a host copy the box
        cannot afford first evicts idle cache entries; when that still leaves no
        room the model stays on the GPU and ``False`` is returned.
        """
        if entry.orphaned:
            refcount = sys.getrefcount(model)
            if refcount <= 3:
                try:
                    model.unload()
                    from src.platform.runtime.model_lifecycle.lifecycle import trim_host_allocator

                    trim_host_allocator()
                    logger.info(
                        "residency: orphaned %s (~%.1fGB) fully unloaded - stale holder had "
                        "released (refcount=%d)", type(model).__name__, entry.size_gb, refcount,
                    )
                    return True
                except Exception:  # pragma: no cover - best-effort eviction
                    logger.debug("residency: orphaned unload failed; falling back to offload", exc_info=True)
            else:
                logger.debug(
                    "residency: orphaned %s still referenced (refcount=%d); offloading, not unloading",
                    type(model).__name__, refcount,
                )
        if guard_host_ram and not _host_copy_affordable(entry.size_gb):
            return False
        model.offload()
        return True

    def resident_gb(self, device: str | torch.device | None = None, *, exclude: Iterable[Any] = ()) -> float:
        idx = device_index(device) if device is not None else None
        exclude_ids = {id(m) for m in exclude}
        with self._lock:
            self._prune_dead()
            return sum(
                e.size_gb for key, e in self._entries.items()
                if key not in exclude_ids and (idx is None or device_index(e.device) == idx)
            )

    def _prune_dead(self) -> None:
        """Drop entries whose model has already been garbage-collected.

        Must be called while holding ``self._lock``.
        """
        dead = [key for key, e in self._entries.items() if e.model_ref() is None]
        for key in dead:
            self._entries.pop(key, None)

    # -- eviction -----------------------------------------------------------

    def ensure_free(
        self,
        device: str | torch.device,
        need_gb: float,
        current_free_gb: float,
        *,
        exclude: Iterable[Any] = (),
    ) -> list[Any]:
        """Offload LRU resident components on ``device`` until ``need_gb`` fits.

        ``current_free_gb`` is the VRAM free *now* (queried once by the caller);
        this method offloads registered components — least-recently-used first —
        until ``current_free_gb + freed_estimate >= need_gb`` or nothing evictable
        remains. Components in ``exclude`` are never offloaded. Returns the list of
        components it offloaded (already moved to CPU) so the caller can empty the
        CUDA cache once. Estimate-driven and GPU-free for testability.
        """
        idx = device_index(device)
        exclude_ids = {id(m) for m in exclude}
        offloaded: list[Any] = []
        if current_free_gb >= need_gb:
            return offloaded

        with self._lock:
            self._prune_dead()
            # Sort candidate KEYS only - deliberately not a parallel list of
            # (key, entry, model) tuples (measured: materializing model refs
            # into a comprehension/sorted() result inflates sys.getrefcount by
            # several - the sort's internal list, the generator's frame, the
            # tuple itself - none of which are a genuine external holder, which
            # would make _reclaim's orphaned-refcount check meaningless). Popping
            # the entry and dereferencing the weakref fresh, right before the
            # reclaim call, keeps the refcount check clean: only the reference
            # this loop body itself holds, matching ModelLifecycle.
            # _evict_entry's identical, verified convention.
            keys = sorted(
                (key for key, e in self._entries.items()
                 if device_index(e.device) == idx and key not in exclude_ids),
                key=lambda k: self._entries[k].last_used,
            )
        freed = 0.0
        for key in keys:
            if current_free_gb + freed >= need_gb:
                break
            with self._lock:
                entry = self._entries.pop(key, None)
                if entry is None:
                    continue
                model = entry.model_ref()
            if model is None:
                continue
            reclaimed = True
            try:
                reclaimed = self._reclaim(model, entry, guard_host_ram=True)
            except Exception:  # pragma: no cover - best-effort eviction
                logger.debug("residency: reclaim of %r failed", model, exc_info=True)
            if not reclaimed:
                with self._lock:
                    self._entries.setdefault(key, entry)
                del model
                continue
            offloaded.append(model)
            freed += entry.size_gb
            logger.debug(
                "residency: reclaimed %s (~%.1fGB) to free room (need %.1fGB, had %.1fGB free)",
                type(model).__name__, entry.size_gb, need_gb, current_free_gb,
            )
            del model
        return offloaded

    def offload_all(self, device: str | torch.device, *, exclude: Iterable[Any] = ()) -> "OffloadResult":
        """Offload EVERY resident component on ``device`` except ``exclude``.

        The correctness-first fallback for when the caller can't estimate its VRAM
        need (a NativeModel with no ``estimated_vram_gb``): rather than guess, free
        all foreign residents. ``exclude`` is the calling generation's OWN models,
        which must never be evicted out from under it.

        Returns an :class:`OffloadResult` — a ``list[Any]`` of what it offloaded
        (existing callers that only check truthiness/length/membership keep
        working unchanged) that also carries ``freed_gb``/``failed`` so a caller
        that needs to report "did this actually do anything" (e.g. the Clear VRAM
        admin action) doesn't have to re-derive it from CUDA's before/after
        allocated bytes.
        """
        idx = device_index(device)
        exclude_ids = {id(m) for m in exclude}
        offloaded: list[Any] = []
        freed_gb = 0.0
        failed: list[Any] = []
        with self._lock:
            self._prune_dead()
            # See ensure_free's identical comment: keys only, entry popped and
            # the weakref dereferenced fresh right before _reclaim, so its
            # orphaned-refcount check sees only this loop body's own reference.
            keys = [
                key for key, e in self._entries.items()
                if device_index(e.device) == idx and key not in exclude_ids
            ]
            for key in keys:
                entry = self._entries.pop(key, None)
                if entry is None:
                    continue
                model = entry.model_ref()
                if model is None:
                    continue
                try:
                    self._reclaim(model, entry)
                except Exception:  # pragma: no cover - best-effort eviction
                    logger.warning("residency: reclaim of %r failed; leaving it resident", model, exc_info=True)
                    failed.append(model)
                    del model
                    continue
                offloaded.append(model)
                freed_gb += entry.size_gb
                del model
        # Always log what happened, including the zero case - a silent no-op
        # here is exactly what makes "Clear VRAM ran but nothing changed"
        # unobservable from the logs.
        if offloaded:
            logger.info(
                "residency: offloaded %d component(s) on %s (~%.1fGB)%s",
                len(offloaded), device, freed_gb,
                f"; {len(failed)} failed" if failed else "",
            )
        elif failed:
            logger.info("residency: nothing offloaded on %s (%d failed)", device, len(failed))
        else:
            logger.info("residency: nothing resident to offload on %s", device)
        return OffloadResult(offloaded, freed_gb=freed_gb, failed=failed)

    def resident_sizes(self, device: str | torch.device, *, exclude_ids: Iterable[int] = ()) -> dict[int, float]:
        idx = device_index(device)
        skip = set(exclude_ids)
        with self._lock:
            self._prune_dead()
            return {
                key: e.size_gb for key, e in self._entries.items()
                if device_index(e.device) == idx and key not in skip
            }

    def orphaned_ids(self, device: str | torch.device) -> set[int]:
        idx = device_index(device)
        with self._lock:
            self._prune_dead()
            return {key for key, e in self._entries.items() if e.orphaned and device_index(e.device) == idx}

    def offload_entry(self, key: int) -> bool | None:
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return None
            model = entry.model_ref()
            if model is None:
                return None
            try:
                self._reclaim(model, entry)
            except Exception:
                logger.warning("residency: reclaim of %r failed; leaving it resident", model, exc_info=True)
                return False
            del model
            return True

    def forget(self, key: int) -> None:
        with self._lock:
            self._entries.pop(key, None)

    def clear(self) -> None:
        """Drop all tracking (does not move anything). For tests."""
        with self._lock:
            self._entries.clear()


# Process-wide singleton (mirrors ModelLifecycle's module-level default).
_registry: GpuResidencyRegistry | None = None


def get_residency_registry() -> GpuResidencyRegistry:
    global _registry
    if _registry is None:
        _registry = GpuResidencyRegistry()
    return _registry


class ClearVramMode(StrEnum):
    OFFLOAD = "offload"
    OFFLOAD_OR_UNLOAD = "offload_or_unload"
    UNLOAD = "unload"


@dataclass
class ClearVramResult:
    mode: ClearVramMode
    offloaded_count: int = 0
    offloaded_gb: float = 0.0
    unloaded_count: int = 0
    unloaded_gb: float = 0.0
    failed_count: int = 0
    failed_gb: float = 0.0
    swept_count: int = 0

    @property
    def freed_gb(self) -> float:
        return self.offloaded_gb + self.unloaded_gb

    def record(self, outcome: str, size_gb: float) -> None:
        setattr(self, f"{outcome}_count", getattr(self, f"{outcome}_count") + 1)
        setattr(self, f"{outcome}_gb", getattr(self, f"{outcome}_gb") + size_gb)


def _ram_has_room(size_gb: float) -> bool:
    from src.platform.runtime.model_lifecycle.lifecycle import host_ram_reserve_gb

    try:
        mem = get_system_memory()
    except Exception:
        logger.debug("clear_vram: system RAM read failed; treating RAM as full", exc_info=True)
        return False
    reserve_gb = host_ram_reserve_gb(mem.total_gb)
    room = mem.available_gb - size_gb >= reserve_gb
    logger.debug(
        "clear_vram: %.2fGB component, %.2fGB RAM available, %.2fGB reserve -> %s",
        size_gb, mem.available_gb, reserve_gb, "offload" if room else "unload",
    )
    return room


def _host_copy_affordable(size_gb: float) -> bool:
    if _ram_has_room(size_gb):
        return True
    _make_room_in_ram(size_gb)
    if _ram_has_room(size_gb):
        return True
    from src.platform.runtime.model_lifecycle.lifecycle import host_ram_reserve_gb

    try:
        mem = get_system_memory()
        available_gb, reserve_gb = mem.available_gb, host_ram_reserve_gb(mem.total_gb)
    except Exception:
        available_gb = reserve_gb = float("nan")
    logger.info(
        "residency: ~%.1fGB component kept on GPU, no host RAM for a copy (%.1fGB available, %.1fGB reserve)",
        size_gb, available_gb, reserve_gb,
    )
    return False


def _keeps_in_ram(mode: ClearVramMode, size_gb: float) -> bool:
    if mode is ClearVramMode.OFFLOAD:
        return True
    if mode is ClearVramMode.UNLOAD:
        return False
    return _ram_has_room(size_gb)


def _sweep_candidates(lifecycle: Any, skip_ids: set[int]) -> dict[int, Any]:
    found: dict[int, Any] = {}
    for value in lifecycle.cached_values():
        if id(value) in skip_ids or id(getattr(value, "module", None)) in skip_ids:
            continue
        model_device = getattr(value, "device", None)
        if model_device is None or not str(model_device).startswith("cuda"):
            continue
        if not callable(getattr(value, "offload", None)):
            continue
        found[id(value)] = value
    return found


def _offload_swept(value: Any) -> bool:
    try:
        value.offload()
    except Exception:
        logger.warning("clear_vram: lifecycle-cache offload failed for %r", value, exc_info=True)
        return False
    return True


def clear_vram(
    device: str | torch.device,
    lifecycle: Any = None,
    mode: ClearVramMode = ClearVramMode.OFFLOAD_OR_UNLOAD,
) -> ClearVramResult:
    manager = get_residency_registry()
    leased_ids = {id(v) for v in lifecycle.leased_values()} if lifecycle is not None else set()
    tracked = manager.resident_sizes(device, exclude_ids=leased_ids)
    swept = _sweep_candidates(lifecycle, leased_ids | set(tracked)) if lifecycle is not None else {}
    candidates = sorted(
        [(size_gb, key, False) for key, size_gb in tracked.items()]
        + [(float(getattr(v, "estimated_vram_gb", None) or 0.0), key, True) for key, v in swept.items()],
        key=lambda candidate: candidate[0],
        reverse=True,
    )

    result = ClearVramResult(mode)
    for size_gb, key, from_sweep in candidates:
        if _keeps_in_ram(mode, size_gb):
            done = _offload_swept(swept.pop(key)) if from_sweep else manager.offload_entry(key)
            if done is None:
                continue
            outcome = "offloaded" if done else "failed"
        else:
            if from_sweep:
                del swept[key]
            done = lifecycle is not None and lifecycle.evict_value(key) is True
            if done and not from_sweep:
                manager.forget(key)
            if not done:
                logger.warning("clear_vram: a ~%.2fGB component could not be unloaded; leaving it resident", size_gb)
            outcome = "unloaded" if done else "failed"
        result.record(outcome, size_gb)
        if done and from_sweep:
            result.swept_count += 1

    logger.info(
        "clear_vram (%s) on %s: offloaded %d (~%.2fGB), unloaded %d (~%.2fGB), failed %d (~%.2fGB)",
        mode.value, device, result.offloaded_count, result.offloaded_gb,
        result.unloaded_count, result.unloaded_gb, result.failed_count, result.failed_gb,
    )
    return result


def free_vram_gb(device: str | torch.device) -> float | None:
    """Free VRAM (GB) on ``device``, or ``None`` when it can't be queried.

    Subject to the ``POTIONUI_VRAM_CAP_GB`` rig-simulation cap (see
    ``src.platform.runtime.vram_cap``) - a no-op when that env var is unset.
    """
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None
    try:
        free, total = torch.cuda.mem_get_info(device_index(device))
        free, _total = apply_vram_cap_bytes(free, total)
        return free / _BYTES_PER_GB
    except Exception:  # pragma: no cover - device query is best-effort
        logger.debug("residency: mem_get_info failed", exc_info=True)
        return None


def effective_free_vram_gb(device: str | torch.device) -> float | None:
    """Free VRAM (GB) on ``device`` as it will be immediately after an
    ``empty_cache()`` — i.e. what's ACTUALLY available for a new resident
    component, not just what ``mem_get_info`` reports right now.

    ``torch.cuda.mem_get_info`` reports the device's raw free memory, but our
    own caching allocator can be holding a large "reserved but not currently
    allocated" pool left over from a just-finished phase (e.g. a decode's
    activation buffers) that hasn't been handed back to the driver yet —
    ``mem_get_info`` counts that pool as used, even though nothing is
    actually using it and a subsequent ``move_to()``/``cudaMalloc`` would
    happily reuse or reclaim it. A fits-check that only asks
    ``mem_get_info`` therefore under-reports free VRAM right after a
    memory-heavy phase — exactly the shape of the
    ``dit_restore.skip reason=insufficient_free_vram`` firing with
    free_gb=16.956/need_gb=24.297 right after decode, on a card that had
    enough room once the idle caching-allocator pool was counted.

    Effective free = raw free (``mem_get_info``) + (this process's reserved -
    allocated) — the idle, giveable-back slice of OUR OWN caching allocator
    pool. Never raises; returns ``None`` on any failure or when CUDA/the
    device isn't available (mirrors :func:`free_vram_gb`).
    """
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None
    try:
        idx = device_index(device)
        free, total = torch.cuda.mem_get_info(idx)
        free, _total = apply_vram_cap_bytes(free, total)
        reserved = torch.cuda.memory_reserved(idx)
        allocated = torch.cuda.memory_allocated(idx)
        idle = max(0, reserved - allocated)
        return (free + idle) / _BYTES_PER_GB
    except Exception:  # pragma: no cover - device query is best-effort
        logger.debug("residency: effective_free_vram_gb query failed", exc_info=True)
        return None


def total_vram_gb(device: str | torch.device) -> float | None:
    """Total VRAM (GB) on ``device``, or ``None`` when it can't be queried.

    Deterministic (unlike free VRAM) — use for decisions that must be stable
    across runs, e.g. the fp8 quantise-at-load gate: gating on load-moment
    free VRAM made the same checkpoint quantise or not depending on what else
    happened to sit on the GPU, which also poisoned the MODELS cache (the
    fingerprint doesn't encode the weather-dependent decision)."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None
    try:
        free, total = torch.cuda.mem_get_info(device_index(device))
        _free, total = apply_vram_cap_bytes(free, total)
        return total / _BYTES_PER_GB
    except Exception:  # pragma: no cover - device query is best-effort
        logger.debug("residency: mem_get_info failed", exc_info=True)
        return None


# Multiplier on the text encoder's weight size to reserve for its (fp32)
# activation transients when EVICTING to make room (the pessimistic path).
_TE_ACTIVATION_FACTOR = 1.5

_TE_FRAGMENTATION_BASE = 1.10
_TE_FRAGMENTATION_PER_GB = 0.02
_TE_FRAGMENTATION_CAP = 1.3
_TE_HOST_MARGIN_GB = 1.0


def te_working_need_gb(working_gb: float) -> float:
    return working_gb * min(_TE_FRAGMENTATION_BASE + _TE_FRAGMENTATION_PER_GB * working_gb, _TE_FRAGMENTATION_CAP)


def minimum_inference_memory_gb() -> float:
    """VRAM (GB) kept free on top of the resident weights — ComfyUI's
    ``minimum_inference_memory`` analog. Env-overridable via
    ``NATIVE_MIN_INFERENCE_MEMORY_GB`` because the production server sometimes
    shares ``cuda:0`` with a large already-resident model and needs a bigger
    reserve to leave headroom for its inference."""
    return float(runtime_flag("native_min_inference_memory_gb"))


def run_text_encode(
    encoder: Any,
    device: str | torch.device,
    encode_fn: "Callable[[], Any]",
    *,
    reserve_gb: float | None = None,
    cache_key: str | None = None,
) -> Any:
    """Encode ``encode_fn()`` on ``device``, memoising the result by ``cache_key``.

    Thin caching wrapper over :func:`_run_text_encode_uncached` (the residency
    machinery that moves ``encoder`` to the GPU, encodes, and moves it back). When
    ``cache_key`` is provided and the process-global :class:`PromptEmbedCache` has
    a matching entry, the cached CPU embeddings are materialised on ``device`` and
    returned **without touching the encoder at all** — the whole GPU co-reside /
    evict dance is skipped, which is the point of the cache in a seed-iterate loop.
    On a miss the uncached path runs and its output is stored as detached CPU
    clones. ``cache_key=None`` (the default) bypasses the cache entirely — the
    contract callers use for image-conditioned encodes or encoders with no stable
    fingerprint (see :func:`prompt_embed_key`).
    """
    if cache_key is not None:
        from src.platform.runtime.native.text_encoders.embed_cache import get_prompt_embed_cache
        from src.platform.observability.profiling import get_profiler

        cache = get_prompt_embed_cache()
        cached = cache.get_on_device(cache_key, str(device))
        if cached is not None:
            get_profiler().mark("te.encode", device=str(device), path="embed-cache-hit")
            return cached
        result = _run_text_encode_uncached(encoder, device, encode_fn, reserve_gb=reserve_gb)
        cache.put(cache_key, result)
        return result
    return _run_text_encode_uncached(encoder, device, encode_fn, reserve_gb=reserve_gb)


def run_text_encode_batch(
    encoder: Any,
    device: str | torch.device,
    encode_fns: "list[Callable[[], Any]]",
    *,
    reserve_gb: float | None = None,
    cache_keys: "list[str | None] | None" = None,
    encoder_provider: "Callable[[], Any] | None" = None,
    working_gb_for: "Callable[[Any, list[int]], float] | None" = None,
) -> list:
    """Run N independent ``encode_fns`` under at most ONE GPU-resident window.

    The multi-request analog of :func:`run_text_encode`: a storyboard's
    worth of prompts each need ``encoder`` on the GPU, but calling
    :func:`run_text_encode` once per request pays for a full co-reside/evict
    placement decision AND a CPU<->GPU move N times, when the encoder itself
    only needs to be resident once for however many requests actually miss the
    embed cache. This is the LOW-RISK batching variant: still one
    ``encode_fns[i]()`` call per request (no padding/attention-mask batched
    forward) — only the *placement cadence* changes.

    Per-item cache semantics are byte-identical to calling
    ``run_text_encode(encoder, device, encode_fns[i], cache_key=cache_keys[i])``
    for each ``i`` in isolation: a ``None`` key is always a miss and is never
    stored; a hit is served straight from :class:`PromptEmbedCache` and its
    ``encode_fns[i]`` is never called, so an all-hit batch touches the encoder
    (and the GPU) not at all. Only the misses are executed, in order, inside
    ONE shared window.

    ``cache_keys=None`` (the default) treats every item as uncacheable, mirroring
    ``run_text_encode(cache_key=None)``.

    ``encoder_provider``, when given, is a zero-arg callable resolving the real
    encoder — called AT MOST once, and only once at least one item actually
    misses the embed cache. ``encoder`` itself is then ignored (may be
    ``None``). This lets a caller whose encoder is a deferred acquisition
    (e.g. a MODELS-cache load kept behind a thunk so an all-hit batch never
    triggers it) pass that thunk through here instead of resolving eagerly
    just to build this call's argument list. ``encoder_provider=None`` (the
    default) is byte-identical to today: ``encoder`` is used as-is.
    """
    from src.platform.runtime.native.text_encoders.embed_cache import get_prompt_embed_cache
    from src.platform.observability.profiling import get_profiler

    n = len(encode_fns)
    if cache_keys is None:
        cache_keys = [None] * n
    elif len(cache_keys) != n:
        raise ValueError("cache_keys must be the same length as encode_fns")

    cache = get_prompt_embed_cache()
    results: list = [None] * n
    miss_indices: list[int] = []
    for i, key in enumerate(cache_keys):
        cached = cache.get_on_device(key, str(device)) if key is not None else None
        if cached is not None:
            results[i] = cached
        else:
            miss_indices.append(i)

    if not miss_indices:
        if n:
            get_profiler().mark("te.encode", device=str(device), path="embed-cache-hit", count=n)
        return results

    if encoder_provider is not None:
        encoder = encoder_provider()

    def _run_misses() -> list:
        return [encode_fns[i]() for i in miss_indices]

    working_gb = 0.0 if working_gb_for is None else max(0.0, float(working_gb_for(encoder, miss_indices)))
    miss_results = _run_text_encode_uncached(
        encoder, device, _run_misses, reserve_gb=reserve_gb, count=len(miss_indices), working_gb=working_gb,
    )
    for idx, result in zip(miss_indices, miss_results):
        results[idx] = result
        key = cache_keys[idx]
        if key is not None:
            cache.put(key, result)
    return results


def _run_text_encode_uncached(
    encoder: Any,
    device: str | torch.device,
    encode_fn: "Callable[[], Any]",
    *,
    reserve_gb: float | None = None,
    count: int | None = None,
    working_gb: float = 0.0,
) -> Any:
    """Run ``encode_fn()`` with ``encoder`` on ``device`` instead of the CPU.

    The native text encoders are loaded on the CPU; without this, every prompt
    encode would run a multi-billion-parameter transformer on the CPU in fp32 — a
    big chunk of a native generation's first pass. This moves the encoder to the
    GPU for the encode, using ComfyUI's ``load_models_gpu`` policy: **co-reside
    first, evict only on pressure.**

      1. If the encoder's weights + a ``minimum_inference_memory`` reserve already
         fit in the **live** free VRAM (``mem_get_info`` — accounts for memory a
         co-tenant process holds, not just our tracked models), run it *beside*
         whatever is resident. This avoids a ~15GB DiT offload→reload ping-pong
         (measured ~15s on a 5090) when the ~4GB TE fits next to a resident 24.5GB
         DiT — which it does on a 32GB card.
      2. Only if it doesn't fit (or the co-resident attempt OOMs) do we offload
         LRU-resident components (the DiT) to RAM and retry on the GPU, whole if
         it now fits, streamed with partial residency (torn down right after the
         encode) if it does not.
      3. If it STILL doesn't fit, fall back to a CPU encode — slow but correct,
         never a crash.

    On success (paths 1 and 2, whole move) the encoder is left GPU-resident and registered
    with the coordinator — never moved back to CPU here. A same-checkpoint
    reuse (the next generation, or a retry within one batch window) then skips
    the CPU<->GPU round trip entirely; a later phase that needs the VRAM back
    (DiT placement making room) reclaims it itself via ``ensure_free``/
    ``offload_all`` — see ``NativeGenerator._own_models``, which deliberately
    excludes the TE so it stays LRU-evictable there. Only the CPU-fallback
    path (3) explicitly moves the encoder back off the GPU, since it never
    successfully ran there.

    Takes ``encode_fn`` (not a context manager) so it can retry the encode after
    freeing VRAM. On a CPU / no-CUDA device it just calls ``encode_fn()``.

    ``encoder.to(device)`` is trusted to move the wrapper's own weights, but a
    wrapper's ``.to()`` is caller-authored and may not cascade to every part it
    holds (a composite, a part with no override, ...). To make the "resident on
    GPU" contract hold regardless, every real ``nn.Module`` discovered via the
    same walk :func:`module_size_gb` uses (``_iter_real_modules``) is also moved
    directly and in place — a no-op when the wrapper's own ``.to()`` already got
    it, a safety net when it didn't. The ``te.encode`` mark also carries
    ``weights_gb`` (:func:`_weights_gb_by_device` — a full per-device byte
    census taken *during* the encode, not the device the caller merely asked
    for). A single-sentinel device check can't catch a PARTIAL move (a small
    embedding/norm lands on the GPU while the bulk of a large composite stays
    on CPU — reads as "moved" while still running slow and VRAM-light); the
    census can't hide that, since the CPU share would carry the bulk of the
    bytes.

    Every ``te.encode`` mark also carries ``free_gb`` (the live
    :func:`free_vram_gb` reading the co-residency/after-evict gate just read)
    and ``needed_gb`` (``size_gb + reserve``, the threshold it was compared
    against) — the numbers that actually drove which ``path`` fired, not just
    the outcome. Without them, an unexpected ``after-evict`` (the DiT
    ping-pong the co-resident path exists to avoid) could only be explained by
    re-deriving ``free_vram_gb`` from other marks after the fact; a co-tenant
    process quietly eating VRAM between generations is otherwise invisible.
    Both are ``None`` on the no-CUDA-at-all ``cpu-fallback`` mark below (no
    placement gate runs there — there is nothing to report), not a fake
    ``0.0``/silent omission.
    """
    from src.platform.observability.profiling import get_profiler

    # `count` is only set by run_text_encode_batch's shared window -- omitted
    # entirely (not a fake 0/1) for every existing single-item call site, so
    # their `te.encode` marks keep their exact historical field set.
    count_fields = {} if count is None else {"count": count}

    dev = str(device)
    if not dev.startswith("cuda") or not torch.cuda.is_available():
        # No placement decision runs here (no CUDA to place on), so neither
        # number that drives the OTHER paths' choice is available -- explicit
        # None, not a fake 0.0/omission, so a reader can tell "not applicable"
        # apart from "forgot to wire it up".
        get_profiler().mark(
            "te.encode", device="cpu", size_gb=module_size_gb(encoder), path="cpu-fallback",
            free_gb=None, needed_gb=None, **count_fields,
        )
        return encode_fn()

    manager = get_residency_registry()
    size_gb = module_size_gb(encoder)
    reserve = minimum_inference_memory_gb() if reserve_gb is None else reserve_gb
    weights_gb: dict[str, float] = {}
    settings = text_encoder_placement_settings()

    def _move(target: str) -> None:
        encoder.to(target)
        # Belt-and-suspenders: .to() on nn.Module is already a no-op when a
        # tensor is already on `target`, so re-issuing it on every real module
        # discovered underneath the wrapper is cheap and closes the gap if the
        # wrapper's own .to() didn't cascade to one of its parts.
        for real in _iter_real_modules(encoder):
            real.to(target)

    def _attempt_on_gpu() -> Any:
        nonlocal weights_gb
        _move(dev)
        # Register with the coordinator for as long as the weights are up:
        # other components (the DiT) tracked here must see this encoder's
        # real VRAM footprint, or a concurrent eviction decision would
        # under-count what's resident. Deliberately left registered after a
        # successful encode too (no offload-back-to-cpu here) -- the whole
        # point of leaving the TE co-resident: a same-checkpoint reuse (next
        # generation, or a same-window retry) skips the CPU<->GPU round trip
        # entirely, and a later phase that needs the VRAM back reclaims it
        # itself via ensure_free/offload_all (the TE is deliberately excluded
        # from every family's "own models" set -- see NativeGenerator.
        # _own_models -- specifically so it stays LRU-evictable there).
        manager.note_resident(encoder, dev, size_gb)
        weights_gb = _weights_gb_by_device(encoder)
        return encode_fn()

    # 1) Co-residency: weights + reserve already fit -> no eviction, no ping-pong.
    working_need = te_working_need_gb(working_gb)
    headroom = max(reserve, working_need)
    free = free_vram_gb(dev)
    needed_gb = size_gb + headroom
    if free is None or (settings.mode != "stream" and free >= needed_gb):
        try:
            result = _attempt_on_gpu()
            get_profiler().mark(
                "te.encode", device=dev, size_gb=size_gb, path="co-resident",
                weights_gb=weights_gb, free_gb=free, needed_gb=needed_gb, **count_fields,
            )
            return result
        except RuntimeError as exc:
            if not retry_after_cuda_oom(exc):
                raise
            logger.warning("residency: co-resident TE encode OOM'd; freeing VRAM and retrying")
            torch.cuda.empty_cache()

    # 2) Make room (offload LRU-resident components), then retry on the GPU.
    free = free_vram_gb(dev) or 0.0
    manager.ensure_free(dev, size_gb * _TE_ACTIVATION_FACTOR + headroom, free, exclude=[encoder])
    torch.cuda.empty_cache()
    if settings.mode != "gpu":
        te_plan, footprint, live_free = _plan_encode_after_evict(
            encoder, dev, settings, size_gb, headroom, fit_headroom_gb=working_need,
        )
        if te_plan is not None and te_plan.streamed and footprint is not None:
            if not driver_oom_retries() and not _working_memory_fits_streamed(
                encoder, dev, footprint, live_free, working_need,
            ):
                return _encode_on_cpu_instead(
                    encoder, dev, encode_fn, working_gb,
                    size_gb=size_gb, free_gb=live_free, needed_gb=needed_gb, count_fields=count_fields,
                )
            return _run_streamed_encode(
                encoder, dev, encode_fn, te_plan, footprint,
                size_gb=size_gb, free_gb=live_free, needed_gb=needed_gb,
                count_fields=count_fields,
            )
    try:
        result = _attempt_on_gpu()
        get_profiler().mark(
            "te.encode", device=dev, size_gb=size_gb, path="after-evict",
            weights_gb=weights_gb, free_gb=free, needed_gb=needed_gb, **count_fields,
        )
        return result
    except RuntimeError as exc:
        if not retry_after_cuda_oom(exc):
            raise
        logger.warning("residency: TE encode still OOM after eviction; encoding on CPU")
        try:
            _move("cpu")
        finally:
            manager.note_offloaded(encoder)
            torch.cuda.empty_cache()
        get_profiler().mark(
            "te.encode", device="cpu", size_gb=size_gb, path="cpu-fallback",
            weights_gb=_weights_gb_by_device(encoder), free_gb=free, needed_gb=needed_gb, **count_fields,
        )
        return encode_fn()


def _plan_encode_after_evict(
    encoder: Any,
    device: str,
    settings: TextEncoderPlacementSettings,
    size_gb: float,
    reserve_gb: float,
    *,
    fit_headroom_gb: float = 0.0,
) -> tuple[ComponentPlacement | None, TextEncoderFootprint | None, float | None]:
    footprint = text_encoder_footprint(encoder)
    if footprint is None:
        return None, None, None
    live_free = free_vram_gb(device)
    if live_free is None:
        return None, footprint, None
    plan = plan_text_encoder_placement(
        live_free + encoder_gb_on_device(encoder, device), size_gb,
        device=device,
        mode=settings.mode,
        dequant_peak_gb=footprint.dequant_peak_gb,
        working_headroom_gb=reserve_gb,
        fit_headroom_gb=fit_headroom_gb,
        resident_cap_gb=settings.vram_budget_gb,
    )
    return plan, footprint, live_free


class TextEncodeWorkingMemoryError(HostMemoryExhaustedError):
    def __init__(self, message: str, *, working_gb: float, room_gb: float) -> None:
        super().__init__(message)
        self.working_gb = working_gb
        self.room_gb = room_gb


def _working_memory_fits_streamed(
    encoder: Any,
    device: str,
    footprint: TextEncoderFootprint,
    live_free: float | None,
    working_gb: float,
) -> bool:
    if working_gb <= 0.0 or live_free is None:
        return True
    room_gb = live_free + encoder_gb_on_device(encoder, device) - footprint.dequant_peak_gb - _fixed_gb(encoder)
    return room_gb >= working_gb


def _host_room_gb() -> float | None:
    from src.platform.runtime.model_lifecycle.lifecycle import host_ram_reserve_gb

    try:
        mem = get_system_memory()
    except Exception:
        logger.debug("residency: system RAM read failed before a CPU text encode", exc_info=True)
        return None
    return max(0.0, mem.available_gb - host_ram_reserve_gb(mem.total_gb))


def _make_room_in_ram(needed_gb: float) -> None:
    from src.platform.runtime.model_lifecycle.lifecycle import get_model_lifecycle

    lifecycle = get_model_lifecycle()
    if lifecycle is not None:
        with lifecycle._lock:
            lifecycle._make_room_for_ram(needed_gb)


def _encode_on_cpu_instead(
    encoder: Any,
    device: str,
    encode_fn: "Callable[[], Any]",
    working_gb: float,
    *,
    size_gb: float,
    free_gb: float | None,
    needed_gb: float,
    count_fields: dict[str, Any],
) -> Any:
    from src.platform.observability.profiling import get_profiler

    on_device_gb = encoder_gb_on_device(encoder, device)
    host_need_gb = working_gb + on_device_gb + _TE_HOST_MARGIN_GB
    room_gb = _host_room_gb()
    if room_gb is not None and room_gb < host_need_gb:
        _make_room_in_ram(host_need_gb)
        room_gb = _host_room_gb()
    if room_gb is not None and room_gb < host_need_gb:
        raise TextEncodeWorkingMemoryError(
            f"The text encoder needs about {working_gb:.1f} GB of working memory for this request: more than "
            f"{device} can hold even with every weight streamed, and with its weights more than the {room_gb:.1f} GB "
            "of RAM left for encoding it on the CPU. Send it less: fewer or smaller reference images, or a shorter "
            "prompt",
            working_gb=working_gb, room_gb=room_gb,
        )
    if on_device_gb > 0.0:
        encoder.to("cpu")
        for real in _iter_real_modules(encoder):
            real.to("cpu")
        get_residency_registry().note_offloaded(encoder)
        torch.cuda.empty_cache()
    logger.warning(
        "residency: the text encoder needs about %.1f GB of working memory for %d request(s), more than %s can "
        "hold even with every weight streamed, and a driver out-of-memory error would leave this process unable "
        "to use the GPU: encoding on the CPU instead, which takes minutes to tens of minutes",
        working_gb, count_fields.get("count", 1), device,
    )
    get_profiler().mark(
        "te.encode", device="cpu", size_gb=size_gb, path="cpu-fallback",
        weights_gb=_weights_gb_by_device(encoder), free_gb=free_gb, needed_gb=needed_gb, **count_fields,
    )
    return encode_fn()


def _fixed_gb(encoder: Any) -> float:
    from .partial import plan_residency_split

    fixed = sum(plan_residency_split(module, 0.0, stream_nvfp4=True).fixed_bytes for module in text_encoder_modules(encoder))
    return fixed / _BYTES_PER_GB


def _teardown_quietly(streaming: Any) -> None:
    try:
        streaming.teardown()
    except Exception:
        logger.warning("residency: streamed TE teardown failed", exc_info=True)


def _run_streamed_encode(
    encoder: Any,
    device: str,
    encode_fn: "Callable[[], Any]",
    te_plan: ComponentPlacement,
    footprint: TextEncoderFootprint,
    *,
    size_gb: float,
    free_gb: float | None,
    needed_gb: float,
    count_fields: dict[str, Any],
) -> Any:
    from src.platform.observability.profiling import get_profiler
    from src.platform.runtime.native.engine import TextEncoderStreaming

    manager = get_residency_registry()
    manager.note_offloaded(encoder)
    first_budget = te_plan.stream_budget_gb or 0.0
    budgets = [first_budget, 0.0] if first_budget > 0.0 else [0.0]
    for budget in budgets:
        streaming = TextEncoderStreaming(encoder)
        try:
            streaming.apply(device, budget)
            census = _weights_gb_by_device(encoder)
            result = encode_fn()
        except RuntimeError as exc:
            _teardown_quietly(streaming)
            if not retry_after_cuda_oom(exc):
                raise
            logger.warning(
                "residency: streamed TE encode OOM'd at a %.1fGB resident budget; %s",
                budget, "streaming every leaf" if budget > 0.0 else "encoding on CPU",
            )
            torch.cuda.empty_cache()
            continue
        except HostMemoryExhaustedError as exc:
            logger.warning("residency: streamed TE encode refused (%s); encoding on CPU", exc)
            _teardown_quietly(streaming)
            break
        except BaseException:
            _teardown_quietly(streaming)
            raise
        streaming.teardown()
        get_profiler().mark(
            "te.encode", device=device, size_gb=size_gb, path="streamed",
            weights_gb=census, free_gb=free_gb, needed_gb=needed_gb,
            budget_gb=budget, resident_gb=streaming.resident_gb, streamed_gb=streaming.streamed_gb,
            dequant_peak_gb=footprint.dequant_peak_gb, **count_fields,
        )
        return result
    get_profiler().mark(
        "te.encode", device="cpu", size_gb=size_gb, path="cpu-fallback",
        weights_gb=_weights_gb_by_device(encoder), free_gb=free_gb, needed_gb=needed_gb, **count_fields,
    )
    return encode_fn()
