from __future__ import annotations

import pytest
import torch

from src.platform.runtime.native.base import load_into_module
from src.platform.runtime.native.kernels import pick_operations
from src.platform.runtime.native.text_encoders.ideogram4 import (
    EDIT_TEMPLATE,
    GENERATE_TEMPLATE,
    IDEOGRAM4_MAX_TOKENS,
    IDEOGRAM4_TAPS,
    Ideogram4TextEncoder,
    Ideogram4Tokenizer,
)
from src.platform.runtime.native.text_encoders.loader import _SPECS, _make_encoder
from src.platform.runtime.native.text_encoders.qwen3 import Qwen3Model

_TINY_CFG = {
    "hidden_size": 16, "num_layers": 36, "vocab_size": 151936,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
    "intermediate_size": 32,
}


def _tiny_module() -> Qwen3Model:
    module = Qwen3Model.from_config(_TINY_CFG, pick_operations(torch.float32, torch.float32))
    torch.manual_seed(0)
    sd = {}
    for key, value in module.state_dict().items():
        if key.endswith("norm.weight"):
            sd[key] = torch.ones_like(value)
        elif value.is_floating_point():
            sd[key] = torch.randn_like(value) * 0.02
        else:
            sd[key] = value.clone()
    load_into_module(module, sd, _SPECS["qwen3"])
    return module.eval()


class _FixedTokenizer:
    def __init__(self, ids):
        self.calls = []
        self._ids = ids

    def ids(self, prompt, *, edit=False):
        self.calls.append((prompt, edit))
        return list(self._ids)


def test_the_taps_are_ideograms_thirteen_layers():
    assert IDEOGRAM4_TAPS == (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)


def test_features_are_the_layer_outputs_interleaved_per_hidden_unit():
    module = _tiny_module()
    encoder = Ideogram4TextEncoder(module, _FixedTokenizer([5, 6, 7, 8]))
    context = encoder.encode(["a cat"])["context"]
    assert context.shape == (1, 4, 16 * 13)
    assert context.dtype == torch.bfloat16
    with torch.no_grad():
        stacked = module(torch.tensor([[5, 6, 7, 8]]), attention_mask=torch.ones(1, 4, dtype=torch.long),
                         layers_to_extract=IDEOGRAM4_TAPS, capture="output")
    for hidden in (0, 7, 15):
        for tap in (0, 6, 12):
            torch.testing.assert_close(context[0, 2, hidden * 13 + tap], stacked[0, tap, 2, hidden].to(torch.bfloat16))


def test_the_edit_flag_reaches_the_tokenizer():
    tokenizer = _FixedTokenizer([1, 2])
    encoder = Ideogram4TextEncoder(_tiny_module(), tokenizer)
    encoder.encode(["x"], edit=True)
    encoder.encode(["x"])
    assert tokenizer.calls == [("x", True), ("x", False)]


def test_an_overlong_prompt_is_refused_with_its_length():
    encoder = Ideogram4TextEncoder(_tiny_module(), _FixedTokenizer([1] * (IDEOGRAM4_MAX_TOKENS + 1)))
    with pytest.raises(ValueError, match=str(IDEOGRAM4_MAX_TOKENS + 1)):
        encoder.encode(["x"])


def test_templates_follow_ideograms_pipeline():
    assert GENERATE_TEMPLATE.format("hi") == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    assert EDIT_TEMPLATE.format("hi") == "<|im_start|>user\nhi<|im_end|>\n"
    tokenizer = Ideogram4Tokenizer()
    generate = tokenizer.ids('{"a": "b"}')
    edit = tokenizer.ids('{"a": "b"}', edit=True)
    assert generate[: len(edit)] == edit
    assert len(generate) > len(edit)
    assert edit[0] == 151644


def test_the_loader_routes_the_ideogram_variant_to_its_encoder():
    module = _tiny_module()
    encoder = _make_encoder("qwen3vl", "qwen3vl_8b", module, "cpu", te_variant="ideogram4")
    assert isinstance(encoder, Ideogram4TextEncoder)
    assert type(_make_encoder("qwen3vl", "qwen3vl_8b", module, "cpu")).__name__ == "QwenImage21TextEncoder"
