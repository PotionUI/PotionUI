from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from src.platform.observability.profiling import get_profiler
from src.platform.runtime.model_lifecycle.lifecycle import IDLE_EVICTED, IDLE_KEPT, IDLE_UNCHANGED
from src.pipelines.contracts import logger


def te_ram_gb(te_native_model: Any) -> float:
    module = getattr(te_native_model, "module", None)
    if module is None or not hasattr(module, "parameters"):
        return 0.0
    try:
        return sum(p.numel() * p.element_size() for p in module.parameters()) / (1 << 30)
    except Exception:
        return 0.0


@dataclass(frozen=True)
class IdleTeRelease:
    freed_ram_gb: float = 0.0
    kept_in_ram_gb: float = 0.0


def release_idle_te(bundle: Any, models: Any, log_prefix: str) -> IdleTeRelease:
    key = getattr(bundle, "te_cache_key", None)
    if not key or models is None:
        return IdleTeRelease()
    release = getattr(models, "release_idle", None)
    evict = getattr(models, "evict_dead_weight", None)
    if not callable(release) and not callable(evict):
        return IdleTeRelease()
    te_gb = te_ram_gb(getattr(bundle, "te", None))
    try:
        if callable(release):
            outcome = release(key)
        else:
            outcome = IDLE_EVICTED if evict(key) else IDLE_UNCHANGED
    except Exception:
        logger.debug("[%s] TE release failed for key=%r", log_prefix, key, exc_info=True)
        return IdleTeRelease()
    evicted = outcome == IDLE_EVICTED
    kept = outcome == IDLE_KEPT
    get_profiler().mark(
        "ltx_generator.te_evicted", pipe=log_prefix, key=key,
        unloaded=evicted, kept_in_ram=kept, te_gb=round(te_gb, 2) if evicted or kept else 0.0,
    )
    if evicted:
        logger.debug("[%s] evicted idle TE cache entry key=%r (~%.2fGB)", log_prefix, key, te_gb)
    elif kept:
        logger.debug("[%s] moved idle TE key=%r (~%.2fGB) to RAM and kept it cached", log_prefix, key, te_gb)
    return IdleTeRelease(freed_ram_gb=te_gb if evicted else 0.0, kept_in_ram_gb=te_gb if kept else 0.0)
