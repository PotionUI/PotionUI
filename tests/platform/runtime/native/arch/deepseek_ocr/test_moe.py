from __future__ import annotations

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from src.platform.runtime.native.arch.deepseek_ocr.config import LmConfig
from src.platform.runtime.native.arch.deepseek_ocr.lm import MoE
from src.platform.runtime.native.kernels import disable_weight_init

from ._tiny import unique_storage_bytes


def _moe(cfg: LmConfig, seed: int = 0, dtype: torch.dtype = torch.float32) -> MoE:
    module = MoE(cfg, disable_weight_init, dtype=dtype)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_((0.3 * torch.randn(parameter.shape, generator=generator)).to(dtype))
    return module.eval()


def _expert(mlp, x):
    return F.linear(F.silu(F.linear(x, mlp.gate_proj.weight)) * F.linear(x, mlp.up_proj.weight), mlp.down_proj.weight)


def _dense_reference(module: MoE, cfg: LmConfig, x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(-1, x.shape[-1])
    scores = F.linear(flat, module.gate.weight).softmax(dim=-1)
    out = torch.zeros_like(flat)
    for row in range(flat.shape[0]):
        top = scores[row].argsort(descending=True)[: cfg.num_experts_per_tok]
        weights = scores[row, top]
        if cfg.norm_topk_prob:
            weights = weights / weights.sum()
        for expert, weight in zip(top.tolist(), weights * cfg.routed_scaling_factor):
            out[row] += weight * _expert(module.experts[expert], flat[row])
    if module.shared_experts is not None:
        out = out + _expert(module.shared_experts, flat)
    return out.view(x.shape)


CFG = LmConfig(
    hidden_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, intermediate_size=40,
    moe_intermediate_size=16, n_routed_experts=8, n_shared_experts=2, num_experts_per_tok=3,
    vocab_size=64, max_position_embeddings=64,
)


@pytest.mark.parametrize("cfg", [
    CFG,
    replace(CFG, norm_topk_prob=True, routed_scaling_factor=2.5),
    replace(CFG, n_shared_experts=0),
    replace(CFG, num_experts_per_tok=1),
])
def test_moe_matches_a_dense_top_k_reference(cfg):
    module = _moe(cfg)
    x = torch.randn(2, 7, cfg.hidden_size, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(module(x), _dense_reference(module, cfg, x), atol=1e-5, rtol=1e-5)


def test_gate_selects_the_highest_softmax_scores():
    module = _moe(CFG)
    x = torch.randn(11, CFG.hidden_size, generator=torch.Generator().manual_seed(2))
    indices, weights = module.gate(x)
    scores = F.linear(x, module.gate.weight).softmax(dim=-1)
    expected = scores.topk(CFG.num_experts_per_tok, dim=-1)
    assert indices.shape == (11, CFG.num_experts_per_tok)
    assert weights.dtype == torch.float32
    for row in range(11):
        assert set(indices[row].tolist()) == set(expected.indices[row].tolist())
    torch.testing.assert_close(weights.sort(dim=-1).values, expected.values.sort(dim=-1).values)


def test_routing_dispatches_each_token_to_its_own_experts():
    module = _moe(replace(CFG, n_shared_experts=0))
    calls: dict[int, int] = {}
    for index, expert in enumerate(module.experts):
        expert.register_forward_hook(lambda m, args, out, index=index: calls.__setitem__(index, calls.get(index, 0) + args[0].shape[0]))
    x = torch.randn(5, CFG.hidden_size, generator=torch.Generator().manual_seed(3))
    indices, _ = module.gate(x)
    module(x)
    expected = torch.bincount(indices.reshape(-1), minlength=CFG.n_routed_experts)
    assert sum(calls.values()) == 5 * CFG.num_experts_per_tok
    for index, count in enumerate(expected.tolist()):
        assert calls.get(index, 0) == count


def test_single_token_routing_matches_the_batch():
    module = _moe(CFG)
    x = torch.randn(1, 6, CFG.hidden_size, generator=torch.Generator().manual_seed(4))
    batch = module(x)
    for position in range(6):
        torch.testing.assert_close(module(x[:, position:position + 1]), batch[:, position:position + 1], atol=1e-6, rtol=1e-5)


def test_bf16_gate_logits_are_computed_in_the_compute_dtype():
    module = _moe(CFG, dtype=torch.bfloat16)
    x = torch.randn(4, CFG.hidden_size, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    indices, weights = module.gate(x)
    logits = F.linear(x, module.gate.weight)
    assert logits.dtype == torch.bfloat16
    expected = logits.softmax(dim=-1, dtype=torch.float32).topk(CFG.num_experts_per_tok, dim=-1)
    for row in range(4):
        assert set(indices[row].tolist()) == set(expected.indices[row].tolist())
    assert module(x).dtype == torch.bfloat16


def test_packing_turns_expert_weights_into_views_of_one_stack():
    module = _moe(CFG)
    before = {k: v.clone() for k, v in module.state_dict().items()}
    assert not module.packed()
    assert module.pack_experts()
    assert module.packed()
    for stack, projection in zip(module.stacks, ("gate_proj", "up_proj", "down_proj")):
        for index, expert in enumerate(module.experts):
            assert getattr(expert, projection).weight.data_ptr() == stack[index].data_ptr()
    assert "stacks" not in dict(module.named_buffers())
    after = module.state_dict()
    assert set(after) == set(before)
    for key, value in before.items():
        assert torch.equal(after[key], value)


def test_single_token_path_is_bit_identical_to_the_routed_path():
    module = _moe(CFG)
    x = torch.randn(1, CFG.hidden_size, generator=torch.Generator().manual_seed(6))
    indices, weights = module.gate(x)
    routed = module.routed(x, indices, weights)
    module.pack_experts()
    assert torch.equal(module.single_token(x, indices, weights), routed)


def test_moving_a_packed_module_drops_the_stacks_and_keeps_one_copy():
    from src.platform.runtime.native.memory.residency import module_size_gb

    module = _moe(CFG)
    module.pack_experts()
    real = sum(p.numel() * p.element_size() for p in module.parameters())
    assert unique_storage_bytes(module, module.stacks) == real
    module.to(torch.float64)
    assert module.stacks is None
    real = sum(p.numel() * p.element_size() for p in module.parameters())
    assert unique_storage_bytes(module) == real
    assert module_size_gb(module) * 2 ** 30 == pytest.approx(real)
    x = torch.randn(1, 1, CFG.hidden_size, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    out = module(x)
    assert module.packed()
    assert module.stacks[0].dtype == torch.float64
    assert unique_storage_bytes(module, module.stacks) == real
    assert module_size_gb(module) * 2 ** 30 == pytest.approx(real)
    torch.testing.assert_close(out, _dense_reference(module, CFG, x), atol=1e-6, rtol=1e-6)


def test_released_caches_drop_the_stacks():
    module = _moe(CFG)
    module.pack_experts()
    from src.platform.runtime.native.base import release_derived_caches

    release_derived_caches(module)
    assert module.stacks is None


def test_experts_with_runtime_deltas_are_not_packed():
    module = _moe(CFG)
    module.experts[2].up_proj.lora_deltas = [object()]
    assert not module.pack_experts()
    assert module.stacks is None


def test_a_lora_added_after_packing_sends_tokens_through_the_dispatch_path():
    module = _moe(CFG)
    module.pack_experts()
    x = torch.randn(1, 1, CFG.hidden_size, generator=torch.Generator().manual_seed(8))
    module(x)
    calls = []
    module.experts[0].up_proj.lora_deltas = ["delta"]
    module.routed = lambda *args: calls.append(args) or torch.zeros(1, CFG.hidden_size)
    module(x)
    assert calls
    assert not module.packed()
    assert module.stacks is None


def test_a_replaced_expert_weight_invalidates_the_stacks():
    module = _moe(CFG)
    module.pack_experts()
    with torch.no_grad():
        module.experts[5].down_proj.weight.data = module.experts[5].down_proj.weight.data.clone() * 2
    assert not module.packed()
    x = torch.randn(1, 1, CFG.hidden_size, generator=torch.Generator().manual_seed(9))
    out = module(x)
    assert module.packed()
    torch.testing.assert_close(out, _dense_reference(module, CFG, x), atol=1e-5, rtol=1e-5)
