from __future__ import annotations

import torch

from src.platform.runtime.native.arch.ideogram4.config import Ideogram4Config
from src.platform.runtime.native.arch.ideogram4.model import Ideogram4DiT
from src.platform.runtime.native.kernels import pick_operations
from src.platform.runtime.native.lora import map_lora_keys
from src.platform.runtime.native.lora.key_mapping import _select_key_map

DIM = 16
RANK = 4
CFG = Ideogram4Config(
    hidden_size=DIM, num_heads=2, num_layers=2, ffn_dim=24, adaln_dim=8, llm_features_dim=12,
    in_channels=128, ref_channels=512, mrope_section=(1, 1, 1),
)


def _build() -> Ideogram4DiT:
    module = Ideogram4DiT(CFG, operations=pick_operations(torch.float32, torch.float32))
    with torch.no_grad():
        for param in module.parameters():
            param.copy_(torch.randn_like(param) * 0.02)
    return module.eval()


def _pair(stem, out, inf, up, down, seed):
    gen = torch.Generator().manual_seed(seed)
    return {
        f"{stem}.{up}.weight": torch.randn(out, RANK, generator=gen) * 0.1,
        f"{stem}.{down}.weight": torch.randn(RANK, inf, generator=gen) * 0.1,
    }


def test_the_ideogram_module_gets_its_own_key_map():
    km = _select_key_map(_build())
    assert km["diffusion_model.layers.0.attention.qkv"] == ("layers.0.attention.qkv.weight", None)
    assert km["transformer.layers.1.attention.to_k"] == ("layers.1.attention.qkv.weight", (0, DIM, DIM))
    assert km["layers.1.attention.to_out.0"] == ("layers.1.attention.o.weight", None)


def test_comfy_and_ai_toolkit_keys_map_one_to_one():
    sd = {}
    sd.update(_pair("diffusion_model.layers.0.attention.qkv", 3 * DIM, DIM, "lora_up", "lora_down", 1))
    sd.update(_pair("diffusion_model.layers.0.attention.o", DIM, DIM, "lora_up", "lora_down", 2))
    sd.update(_pair("diffusion_model.layers.1.feed_forward.w2", DIM, CFG.ffn_dim, "lora_up", "lora_down", 3))
    sd.update(_pair("diffusion_model.layers.1.adaln_modulation", 4 * DIM, CFG.adaln_dim, "lora_up", "lora_down", 4))
    mapped, unmatched = map_lora_keys(sd, _build())
    assert unmatched == []
    assert set(mapped) == {
        "layers.0.attention.qkv.weight", "layers.0.attention.o.weight",
        "layers.1.feed_forward.w2.weight", "layers.1.adaln_modulation.weight",
    }


def test_diffusers_split_attention_lands_on_qkv_row_slices():
    sd = {}
    for seed, part in enumerate(("to_q", "to_k", "to_v"), start=1):
        sd.update(_pair(f"transformer.layers.1.attention.{part}", DIM, DIM, "lora_B", "lora_A", seed))
    sd.update(_pair("transformer.layers.1.attention.to_out.0", DIM, DIM, "lora_B", "lora_A", 9))
    mapped, unmatched = map_lora_keys(sd, _build())
    assert unmatched == []
    assert sorted(d.target_slice for d in mapped["layers.1.attention.qkv.weight"]) == [
        (0, 0, DIM), (0, DIM, DIM), (0, 2 * DIM, DIM),
    ]
    assert [d.target_slice for d in mapped["layers.1.attention.o.weight"]] == [None]
