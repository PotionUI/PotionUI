from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.platform.runtime.native.arch.ideogram4.model import (
    IMAGE_POSITION_OFFSET,
    Ideogram4DiT,
    build_positions,
    convert_ideogram4_state_dict,
    image_latent,
    image_tokens,
    reference_tokens,
    rope_freqs,
)
from src.platform.runtime.native.base import load_into_module
from src.platform.runtime.native.detect.registry import match_model_spec
from src.platform.runtime.native.errors import NativeEngineUnsupportedError
from src.platform.runtime.native.kernels import pick_operations

_FIXTURE = Path(__file__).parent / "fixtures" / "ideogram46_reference.py"

DIM, HEADS, LAYERS, FFN, ADALN, LLM = 64, 2, 2, 96, 16, 48
SECTION = (2, 2, 2)


def _config(reference_input=True):
    return {
        "image_model": "ideogram4", "hidden_size": DIM, "num_layers": LAYERS, "num_attention_heads": HEADS,
        "attention_head_dim": DIM // HEADS, "intermediate_size": FFN, "adaln_dim": ADALN,
        "llm_features_dim": LLM, "in_channels": 128, "reference_input": reference_input,
        "ref_channels": 512 if reference_input else None, "role": "cond", "mrope_section": SECTION,
    }


def _load_reference_module():
    spec = importlib.util.spec_from_file_location("ideogram46_reference", str(_FIXTURE))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def reference():
    return _load_reference_module()


@pytest.fixture(scope="module")
def oracle(reference):
    cfg = reference.Ideogram4_6Config(
        emb_dim=DIM, num_layers=LAYERS, num_heads=HEADS, intermediate_size=FFN, adanln_dim=ADALN,
        in_channels=128, ref_in_channels=512, llm_features_dim=LLM, mrope_section=SECTION,
    )
    torch.manual_seed(0)
    model = reference.Ideogram4_6Transformer(cfg)
    for name, param in model.named_parameters():
        param.data = torch.randn_like(param) * 0.1
        if "norm" in name:
            param.data += 1.0
    return model.eval()


@pytest.fixture(scope="module")
def ours(oracle):
    config = _config()
    model = Ideogram4DiT.from_config(config, pick_operations(torch.float32, torch.float32))
    load_into_module(model, convert_ideogram4_state_dict(oracle.state_dict()), match_model_spec(config))
    return model.eval()


def _normalise(reference, raw, shift, scale):
    s = shift.view(2, 2, 32).permute(2, 0, 1)
    c = scale.view(2, 2, 32).permute(2, 0, 1)
    tiles = (1, raw.shape[2] // 2, raw.shape[3] // 2)
    return F.pixel_unshuffle((raw - s.repeat(tiles)) / c.repeat(tiles), 2)


def _oracle_velocity(reference, oracle, x, context, sigma, ref_tokens=(), grids=()):
    _, _, grid_h, grid_w = x.shape
    text = context.shape[1]
    positions, segments, indicator, cond_len = reference.build_inputs(text, list(grids), grid_h, grid_w)
    total = positions.shape[1]
    llm = torch.zeros(1, total, LLM)
    llm[0, :text] = context[0]
    noise = torch.zeros(1, total, 128)
    noise[0, cond_len:] = image_tokens(x)[0]
    refs = torch.zeros(1, total, 512)
    if ref_tokens:
        refs[0, text:cond_len] = torch.cat(ref_tokens)
    with torch.no_grad():
        out = oracle(llm_features=llm, x=noise, ref_latents=refs, t=1 - sigma,
                     position_ids=positions, segment_ids=segments, indicator=indicator)
    return -image_latent(out[:, cond_len:], grid_h, grid_w)


@pytest.mark.parametrize("grid_h,grid_w,text", [(3, 4, 5), (4, 2, 1), (1, 6, 9)])
def test_text_to_image_matches_ideograms_transformer(reference, oracle, ours, grid_h, grid_w, text):
    generator = torch.Generator().manual_seed(grid_h * 10 + grid_w)
    x = torch.randn(1, 128, grid_h, grid_w, generator=generator)
    context = torch.randn(1, text, LLM, generator=generator)
    sigma = torch.tensor([0.37])
    expected = _oracle_velocity(reference, oracle, x, context, sigma)
    with torch.no_grad():
        actual = ours(x, sigma, context)
    assert actual.shape == (1, 128, grid_h, grid_w)
    assert expected.abs().mean() > 1e-2
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_edit_with_two_references_matches_ideograms_transformer(reference, oracle, ours):
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(1, 128, 3, 4, generator=generator)
    context = torch.randn(1, 5, LLM, generator=generator)
    shift = torch.randn(128, generator=generator) * 0.1
    scale = torch.rand(128, generator=generator) + 1.0
    raws = [torch.randn(1, 32, 8, 12, generator=generator), torch.randn(1, 32, 4, 8, generator=generator)]
    tokens, grids, packed = [], [], []
    for raw in raws:
        token, grid = reference.encode_reference_latent(raw, shift, scale)
        tokens.append(token)
        grids.append(grid)
        packed.append(_normalise(reference, raw, shift, scale))
    sigma = torch.tensor([0.61])
    expected = _oracle_velocity(reference, oracle, x, context, sigma, tokens, grids)
    with torch.no_grad():
        actual = ours(x, sigma, context, ref_latents=packed)
        plain = ours(x, sigma, context)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert (actual - plain).abs().max() > 1e-3


def test_reference_tokens_equal_ideograms_patching(reference):
    generator = torch.Generator().manual_seed(2)
    raw = torch.randn(1, 32, 8, 16, generator=generator)
    shift, scale = torch.zeros(128), torch.ones(128)
    expected, expected_grid = reference.encode_reference_latent(raw, shift, scale)
    actual, grid = reference_tokens(F.pixel_unshuffle(raw, 2))
    assert grid == expected_grid == (2, 4)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_image_tokens_invert_ideograms_decode_packing(reference):
    raw = torch.randn(1, 32, 6, 8, generator=torch.Generator().manual_seed(3))
    packed = F.pixel_unshuffle(raw, 2)
    tokens = image_tokens(packed)
    unpacked = reference.decode_latent(tokens, 3, 4, torch.zeros(128), torch.ones(128))
    torch.testing.assert_close(unpacked, raw, atol=0, rtol=0)
    torch.testing.assert_close(image_latent(tokens, 3, 4), packed, atol=0, rtol=0)


def test_positions_match_ideograms_layout(reference):
    grids = [(2, 3), (4, 1)]
    expected, _, _, _ = reference.build_inputs(7, grids, 2, 2)
    torch.testing.assert_close(build_positions(7, grids, 2, 2), expected[0], atol=0, rtol=0)
    positions = build_positions(3, [], 2, 2)
    assert positions[:3].tolist() == [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
    assert positions[3:].tolist() == [[IMAGE_POSITION_OFFSET, IMAGE_POSITION_OFFSET + r, IMAGE_POSITION_OFFSET + c]
                                       for r in range(2) for c in range(2)]
    second_start = expected[0, 7 + 6]
    assert second_start.tolist() == [7 + 1 + 3, 7 + 1 + 3, 7 + 1 + 3]


def test_rope_keeps_neighbouring_image_positions_apart_in_float32():
    positions = torch.tensor([[IMAGE_POSITION_OFFSET, IMAGE_POSITION_OFFSET, IMAGE_POSITION_OFFSET + 62],
                              [IMAGE_POSITION_OFFSET, IMAGE_POSITION_OFFSET, IMAGE_POSITION_OFFSET + 63]])
    freqs = rope_freqs(positions, 256, 5_000_000.0, (24, 20, 20))
    assert freqs.dtype == torch.float32
    assert not torch.equal(freqs[0, 0], freqs[0, 1])
    bf16_positions = positions.to(torch.bfloat16).to(torch.float32)
    assert torch.equal(bf16_positions[0], bf16_positions[1])


def test_the_final_layer_applies_silu_to_the_already_activated_conditioning(ours):
    final = ours.final_layer
    conditioning = torch.randn(1, 1, ADALN)
    hidden = torch.randn(1, 3, DIM)
    expected = final.linear(F.layer_norm(hidden, (DIM,), eps=1e-6) * (1 + final.adaln_modulation(F.silu(conditioning))))
    single = final.linear(F.layer_norm(hidden, (DIM,), eps=1e-6) * (1 + final.adaln_modulation(conditioning)))
    with torch.no_grad():
        torch.testing.assert_close(final(hidden, conditioning), expected)
        assert (final(hidden, conditioning) - single).abs().max() > 1e-4


def test_the_text_projection_runs_once_per_context_and_is_dropped_on_release(ours):
    generator = torch.Generator().manual_seed(4)
    x = torch.randn(1, 128, 2, 2, generator=generator)
    context = torch.randn(1, 3, LLM, generator=generator)
    calls = []
    hook = ours.llm_cond_proj.register_forward_hook(lambda *args: calls.append(1))
    try:
        with torch.no_grad():
            ours(x, torch.tensor([0.9]), context)
            ours(x, torch.tensor([0.5]), context)
            ours(x, torch.tensor([0.5]), context.clone())
    finally:
        hook.remove()
    assert len(calls) == 2
    assert ours.release_derived_caches() > 0
    assert ours._text_cache is None and ours._rope_cache is None


def test_an_ideogram_40_model_refuses_reference_latents():
    model = Ideogram4DiT.from_config(_config(reference_input=False), pick_operations(torch.float32, torch.float32))
    assert not hasattr(model, "ref_latent_proj")
    for param in model.parameters():
        param.data = torch.randn_like(param) * 0.1
    with pytest.raises(NativeEngineUnsupportedError, match="4.0"):
        model(torch.randn(1, 128, 2, 2), torch.tensor([0.5]), torch.randn(1, 2, LLM),
              ref_latents=[torch.randn(1, 128, 2, 2)])


def test_the_diffusers_layout_is_fused_into_the_comfy_layout():
    q, k, v, o = (torch.full((4, 4), float(i)) for i in range(4))
    sd = {
        "layers.0.attention.to_q.weight": q, "layers.0.attention.to_k.weight": k,
        "layers.0.attention.to_v.weight": v, "layers.0.attention.to_out.0.weight": o,
        "input_proj.weight": torch.zeros(4, 4),
    }
    out = convert_ideogram4_state_dict(sd)
    assert set(out) == {"layers.0.attention.qkv.weight", "layers.0.attention.o.weight", "input_proj.weight"}
    torch.testing.assert_close(out["layers.0.attention.qkv.weight"], torch.cat([q, k, v]))
    torch.testing.assert_close(out["layers.0.attention.o.weight"], o)


def test_a_comfy_file_with_attention_hints_loads(oracle):
    config = _config()
    sd = dict(oracle.state_dict())
    sd["layers.0.attention.comfy_attention.config"] = torch.zeros(4, dtype=torch.uint8)
    model = Ideogram4DiT.from_config(config, pick_operations(torch.float32, torch.float32))
    load_into_module(model, convert_ideogram4_state_dict(sd), match_model_spec(config))


def test_split_quantised_qkv_is_refused():
    sd = {f"layers.0.attention.{name}.weight": torch.zeros(4, 4, dtype=torch.int8) for name in ("to_q", "to_k", "to_v")}
    with pytest.raises(NativeEngineUnsupportedError, match="separate quantised"):
        convert_ideogram4_state_dict(sd)
