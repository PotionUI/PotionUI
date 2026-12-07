# Derived from:
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c modeling_unlimitedsvg.py (Copyright (c) 2026 Baidu, MIT),
#     itself from deepseek-ai/DeepSeek-OCR modeling_deepseekocr.py (Copyright (c) 2023 DeepSeek, MIT)
# Re-expressed against this tree; local changes and the full provenance row: vendor/NOTICE.md.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ...base import NativeArchModule
from .clip import ClipEncoder
from .config import DEFAULT_QUERY_ROWS, IMAGE_TOKEN_ID, DeepseekOcrConfig
from .lm import ATTENTION_EAGER, ATTENTION_SDPA, KVCache, LanguageModel
from .projector import LinearProjector, assemble_global_view
from .sam import SamEncoder

__all__ = ["DeepseekOcrModel", "OcrCore", "VisionFeatures"]


@dataclass
class VisionFeatures:
    sam: torch.Tensor
    clip: torch.Tensor
    projected: torch.Tensor
    tokens: torch.Tensor


class OcrCore(LanguageModel):
    def __init__(self, cfg: DeepseekOcrConfig, operations, device=None, dtype=None) -> None:
        super().__init__(cfg.lm, operations, device=device, dtype=dtype)
        self.sam_model = SamEncoder(cfg.sam, operations, device=device, dtype=dtype)
        self.vision_model = ClipEncoder(cfg.clip, operations, device=device, dtype=dtype)
        self.projector = LinearProjector(cfg.projector_input, cfg.lm.hidden_size, operations, device=device, dtype=dtype)
        self.image_newline = nn.Parameter(torch.empty(cfg.lm.hidden_size, device=device, dtype=dtype))
        self.view_seperator = nn.Parameter(torch.empty(cfg.lm.hidden_size, device=device, dtype=dtype))


class DeepseekOcrModel(NativeArchModule):
    def __init__(self, cfg: DeepseekOcrConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.attention_impl = ATTENTION_EAGER
        self.model = OcrCore(cfg, operations, device=device, dtype=dtype)
        self.lm_head = operations.Linear(cfg.lm.hidden_size, cfg.lm.vocab_size, bias=False, device=device, dtype=dtype)

    @classmethod
    def from_config(cls, config: dict[str, Any], operations: Any) -> "DeepseekOcrModel":
        return cls(DeepseekOcrConfig.from_detect_config(config), operations)

    def post_load(self) -> None:
        self.model.recompute_inv_freq()

    def set_attention(self, impl: str) -> None:
        if impl not in (ATTENTION_SDPA, ATTENTION_EAGER):
            raise ValueError(f"unknown LM attention {impl!r}; expected {ATTENTION_SDPA!r} or {ATTENTION_EAGER!r}")
        self.attention_impl = impl

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lm_head.weight.dtype

    @torch.inference_mode()
    def vision_features(self, pixels: torch.Tensor, query_rows: int | None = DEFAULT_QUERY_ROWS) -> VisionFeatures:
        if pixels.ndim != 4 or pixels.shape[0] != 1 or pixels.shape[1] != 3:
            raise ValueError(f"expected one RGB image shaped [1, 3, H, W], got {tuple(pixels.shape)}")
        if pixels.shape[-1] != pixels.shape[-2] or pixels.shape[-1] % self.cfg.sam.stride:
            raise ValueError(
                f"the image must be square and a multiple of {self.cfg.sam.stride} pixels, got {tuple(pixels.shape[-2:])}"
            )
        core = self.model
        pixels = pixels.to(device=self.device, dtype=self.dtype)
        sam = core.sam_model(pixels, query_rows)
        clip = core.vision_model(sam)
        projected = core.projector(clip[:, 1:], sam)
        tokens = assemble_global_view(projected[0], core.image_newline, core.view_seperator)
        return VisionFeatures(sam=sam, clip=clip, projected=projected, tokens=tokens)

    def encode_image(self, pixels: torch.Tensor, query_rows: int | None = DEFAULT_QUERY_ROWS) -> torch.Tensor:
        return self.vision_features(pixels, query_rows).tokens

    @torch.inference_mode()
    def embed_prompt(self, input_ids: torch.Tensor, image_tokens: torch.Tensor | None) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"expected one prompt shaped [1, L], got {tuple(input_ids.shape)}")
        input_ids = input_ids.to(self.device)
        slots = input_ids[0] == IMAGE_TOKEN_ID
        embeddings = self.model.embed_tokens(input_ids.masked_fill(slots[None], 0))
        count = int(slots.sum())
        provided = 0 if image_tokens is None else int(image_tokens.shape[0])
        if count != provided:
            raise ValueError(f"the prompt has {count} image slots but {provided} image tokens were given")
        if count:
            embeddings[0, slots] = image_tokens.to(device=embeddings.device, dtype=embeddings.dtype)
        return embeddings

    def new_cache(self, max_len: int, device=None) -> KVCache:
        return self.model.new_cache(max_len, device=device, dtype=self.dtype)

    @torch.inference_mode()
    def forward_embeddings(self, embeddings: torch.Tensor, cache: KVCache) -> torch.Tensor:
        return self.model.forward_embeddings(embeddings, cache, self.attention_impl)

    @torch.inference_mode()
    def step(self, token_ids: torch.Tensor, cache: KVCache) -> torch.Tensor:
        embeddings = self.model.embed_tokens(token_ids.to(self.device).view(1, -1))
        return self.model.forward_embeddings(embeddings, cache, self.attention_impl)

    @torch.inference_mode()
    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden).float()
