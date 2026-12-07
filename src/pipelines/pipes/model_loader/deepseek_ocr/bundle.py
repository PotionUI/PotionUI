from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from src.pipelines.pipes._shared.generation.weak_model_ref import WeakModelRef
from src.platform.runtime.native.engine import NativeModel

logger = logging.getLogger(__name__)


@dataclass
class DeepseekOcrModelBundle:
    model: NativeModel = field(default=WeakModelRef())
    cache_key: Optional[str] = None
    vram_cap_gb: Optional[float] = None

    @property
    def spec(self):
        return self.model.spec

    @property
    def tokenizer(self) -> Any:
        model = self.model
        return getattr(model, "tokenizer", None) if model is not None else None

    def unload(self) -> None:
        model = self.model
        if model is None:
            return
        try:
            model.unload()
        except Exception:
            logger.debug("DeepSeek-OCR bundle eviction failed", exc_info=True)
