# Derived from: src/ideogram4/pipeline_ideogram4_6.py and src/ideogram4/constants.py (ideogram-oss/ideogram4.6, Apache-2.0) - Ideogram 4.6 chat template per mode and the 13 tapped Qwen3-VL layers concatenated per hidden unit
from __future__ import annotations

import torch

from .base import NativeTextEncoder
from .qwen3 import Qwen3Model
from .tokenization import _load_tokenizer

IDEOGRAM4_TAPS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
IDEOGRAM4_MAX_TOKENS = 2048
GENERATE_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
EDIT_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n"


class Ideogram4Tokenizer:
    def __init__(self) -> None:
        self._tok = _load_tokenizer("qwen3_tokenizer", "Qwen2Tokenizer")

    def ids(self, prompt: str, *, edit: bool = False) -> list[int]:
        template = EDIT_TEMPLATE if edit else GENERATE_TEMPLATE
        return list(self._tok(template.format(prompt))["input_ids"])


class Ideogram4TextEncoder(NativeTextEncoder):
    role = "ideogram4"

    def __init__(self, module: Qwen3Model, tokenizer, variant: str = "qwen3vl_8b",
                 device: str | torch.device = "cpu") -> None:
        self.module = module
        self.tokenizer = tokenizer
        self.variant = variant
        self._device = torch.device(device)

    @torch.inference_mode()
    def encode(self, texts: list[str], edit: bool = False) -> dict[str, torch.Tensor]:
        if len(texts) != 1:
            raise ValueError(f"Ideogram4TextEncoder encodes one prompt per call, got {len(texts)}")
        ids = self.tokenizer.ids(texts[0], edit=edit)
        if len(ids) > IDEOGRAM4_MAX_TOKENS:
            raise ValueError(
                f"the prompt is {len(ids)} tokens long; Ideogram reads at most {IDEOGRAM4_MAX_TOKENS}. Shorten it."
            )
        token_ids = torch.tensor([ids], dtype=torch.long, device=self._device)
        mask = torch.ones_like(token_ids)
        stacked = self.module(token_ids, attention_mask=mask, layers_to_extract=IDEOGRAM4_TAPS, capture="output")
        batch, taps, length, hidden = stacked.shape
        context = stacked.permute(0, 2, 3, 1).reshape(batch, length, hidden * taps)
        return {"context": context.to(torch.bfloat16)}
