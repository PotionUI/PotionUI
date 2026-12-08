# Derived from:
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c modeling_deepseekv2.py (Copyright 2023 DeepSeek-AI and The HuggingFace Inc. team, Apache-2.0)
#   transformers 4.46.3 models/llama/modeling_llama.py LlamaAttention, LlamaRotaryEmbedding (Copyright 2022 EleutherAI and The HuggingFace Inc. team, Apache-2.0)
# Re-expressed against this tree; local changes and the full provenance row: vendor/NOTICE.md.

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...cancellation import raise_if_cancelled
from ...kernels import attention
from ...text_encoders._functional import GatedMLP, apply_rope_qk
from .config import LmConfig

__all__ = [
    "ATTENTION_EAGER",
    "ATTENTION_SDPA",
    "DecoderLayer",
    "KVCache",
    "LanguageModel",
    "MoE",
    "MoEGate",
    "ReferenceRMSNorm",
    "SelfAttention",
]

ATTENTION_SDPA = "sdpa"
ATTENTION_EAGER = "eager"
EXPERT_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


class ReferenceRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, device=None, dtype=None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wide = x.to(torch.float32)
        wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight.to(device=x.device, dtype=x.dtype) * wide.to(x.dtype)


@dataclass
class KVCache:
    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    max_len: int
    filled: int = 0

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (*self.keys, *self.values))


def _eager_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    scores = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(q.shape[-1])
    if causal:
        length = q.shape[-2]
        offset = k.shape[-2] - length
        blocked = torch.ones(length, k.shape[-2], dtype=torch.bool, device=q.device).triu(offset + 1)
        scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(weights, v)


class SelfAttention(nn.Module):
    def __init__(self, cfg: LmConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_proj = operations.Linear(cfg.hidden_size, self.heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.k_proj = operations.Linear(cfg.hidden_size, self.kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.v_proj = operations.Linear(cfg.hidden_size, self.kv_heads * self.head_dim, bias=False, device=device, dtype=dtype)
        self.o_proj = operations.Linear(self.heads * self.head_dim, cfg.hidden_size, bias=False, device=device, dtype=dtype)

    def project(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope_qk(q, k, cos[None, None], sin[None, None])
        return q, k, v

    def context(self, q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, causal: bool, impl: str) -> torch.Tensor:
        keys = keys.to(q.dtype)
        values = values.to(q.dtype)
        if impl == ATTENTION_EAGER:
            if self.kv_heads != self.heads:
                repeat = self.heads // self.kv_heads
                keys = keys.repeat_interleave(repeat, dim=1)
                values = values.repeat_interleave(repeat, dim=1)
            return _eager_attention(q, keys, values, causal)
        if causal and keys.shape[-2] != q.shape[-2]:
            raise ValueError("a multi-token SDPA step must start an empty cache")
        return attention(q, keys, values, heads=self.heads, kvheads=self.kv_heads, causal=causal, backend="sdpa")

    def merge(self, context: torch.Tensor) -> torch.Tensor:
        batch, _, length, _ = context.shape
        return self.o_proj(context.transpose(1, 2).reshape(batch, length, -1))

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache_k: torch.Tensor, cache_v: torch.Tensor,
        start: int, impl: str,
    ) -> torch.Tensor:
        q, k, v = self.project(x, cos, sin)
        stop = start + x.shape[1]
        cache_k[:, :, start:stop] = k.to(cache_k.dtype)
        cache_v[:, :, start:stop] = v.to(cache_v.dtype)
        return self.merge(self.context(q, cache_k[:, :, :stop], cache_v[:, :, :stop], x.shape[1] > 1, impl))


class MoEGate(nn.Module):
    def __init__(self, cfg: LmConfig, device=None, dtype=None) -> None:
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.scaling = cfg.routed_scaling_factor
        self.normalise = cfg.norm_topk_prob
        self.weight = nn.Parameter(torch.empty(cfg.n_routed_experts, cfg.hidden_size, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = F.linear(x, self.weight.to(device=x.device, dtype=x.dtype))
        scores = logits.softmax(dim=-1, dtype=torch.float32)
        weights, indices = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1 and self.normalise:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return indices, weights * self.scaling


class MoE(nn.Module):
    def __init__(self, cfg: LmConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.experts = nn.ModuleList([
            GatedMLP(cfg.hidden_size, cfg.moe_intermediate_size, operations, device=device, dtype=dtype)
            for _ in range(cfg.n_routed_experts)
        ])
        self.gate = MoEGate(cfg, device=device, dtype=dtype)
        self.shared_experts = (
            GatedMLP(cfg.hidden_size, cfg.moe_intermediate_size * cfg.n_shared_experts, operations, device=device, dtype=dtype)
            if cfg.n_shared_experts else None
        )
        self.stacks: tuple[torch.Tensor, ...] | None = None

    def _apply(self, fn, recurse=True):
        self.release_derived_caches()
        return super()._apply(fn, recurse)

    def release_derived_caches(self) -> int:
        self.stacks = None
        return 0

    def expert_weights(self, projection: str) -> list[torch.Tensor]:
        return [getattr(expert, projection).weight for expert in self.experts]

    def _plain_experts(self) -> bool:
        for expert in self.experts:
            for projection in EXPERT_PROJECTIONS:
                linear = getattr(expert, projection)
                if getattr(linear, "comfy_cast_weights", False) or getattr(linear, "lora_deltas", None):
                    return False
                owned = {name for name, value in linear._parameters.items() if value is not None}
                if owned != {"weight"} or not linear.weight.is_floating_point():
                    return False
        return True

    def _aliases(self, stacks: tuple[torch.Tensor, ...]) -> bool:
        if len(stacks) != len(EXPERT_PROJECTIONS):
            return False
        for projection, stack in zip(EXPERT_PROJECTIONS, stacks):
            weights = self.expert_weights(projection)
            if stack.shape[0] != len(weights) or not stack.is_contiguous():
                return False
            step = stack.stride(0) * stack.element_size()
            for index, weight in enumerate(weights):
                if (
                    weight.device != stack.device or weight.dtype != stack.dtype or weight.shape != stack.shape[1:]
                    or not weight.is_contiguous() or weight.data_ptr() != stack.data_ptr() + index * step
                ):
                    return False
        return True

    def packed(self) -> bool:
        return self.stacks is not None and self._plain_experts() and self._aliases(self.stacks)

    def adopt_stacks(self, stacks: tuple[torch.Tensor, ...]) -> None:
        self.stacks = tuple(stacks)

    @torch.no_grad()
    def pack_experts(self) -> bool:
        if not self._plain_experts():
            self.stacks = None
            return False
        if self.stacks is not None and self._aliases(self.stacks):
            return True
        self.stacks = None
        first = self.experts[0].gate_proj.weight
        if first.device.type == "meta":
            return False
        for projection in EXPERT_PROJECTIONS:
            if {(w.device, w.dtype, w.shape) for w in self.expert_weights(projection)} != {
                (first.device, first.dtype, getattr(self.experts[0], projection).weight.shape)
            }:
                return False
        stacks = []
        for projection in EXPERT_PROJECTIONS:
            weights = self.expert_weights(projection)
            stack = torch.stack([w.data for w in weights])
            for index, weight in enumerate(weights):
                weight.data = stack[index]
            stacks.append(stack)
        self.stacks = tuple(stacks)
        if first.device.type == "cuda":
            torch.cuda.empty_cache()
        return True

    def single_token(self, x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        picked = indices[0]
        gate, up, down = (stack[picked] for stack in self.stacks)
        outputs = [
            F.linear(F.silu(F.linear(x, gate[slot])) * F.linear(x, up[slot]), down[slot])
            for slot in range(picked.shape[0])
        ]
        mixed = torch.stack(outputs, dim=1).to(weights.dtype).mul_(weights.unsqueeze(-1)).sum(dim=1)
        return mixed.to(x.dtype)

    def routed(self, x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        top_k = indices.shape[-1]
        flat = indices.reshape(-1)
        order = flat.argsort()
        counts = torch.bincount(flat, minlength=len(self.experts)).tolist()
        sorted_tokens = x[order // top_k]
        outputs = []
        begin = 0
        for expert_index, count in enumerate(counts):
            if not count:
                continue
            outputs.append(self.experts[expert_index](sorted_tokens[begin:begin + count]))
            begin += count
        gathered = torch.cat(outputs, dim=0) if outputs else sorted_tokens.new_empty(0, x.shape[-1])
        unsorted = torch.empty_like(gathered)
        unsorted[order] = gathered
        mixed = unsorted.view(*indices.shape, -1).to(weights.dtype).mul_(weights.unsqueeze(-1)).sum(dim=1)
        return mixed.to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        indices, weights = self.gate(flat)
        if flat.shape[0] == 1 and self.pack_experts() and self.stacks[0].device == flat.device:
            out = self.single_token(flat, indices, weights).view(shape)
        else:
            out = self.routed(flat, indices, weights).view(shape)
        if self.shared_experts is not None:
            out = out + self.shared_experts(x)
        return out


class DecoderLayer(nn.Module):
    def __init__(self, cfg: LmConfig, index: int, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.self_attn = SelfAttention(cfg, operations, device=device, dtype=dtype)
        self.mlp = (
            MoE(cfg, operations, device=device, dtype=dtype) if cfg.is_moe_layer(index)
            else GatedMLP(cfg.hidden_size, cfg.intermediate_size, operations, device=device, dtype=dtype)
        )
        self.input_layernorm = ReferenceRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device, dtype=dtype)
        self.post_attention_layernorm = ReferenceRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device, dtype=dtype)

    def forward(self, x, cos, sin, cache_k, cache_v, start: int, impl: str) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache_k, cache_v, start, impl)
        return x + self.mlp(self.post_attention_layernorm(x))


class LanguageModel(nn.Module):
    def __init__(self, cfg: LmConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = operations.Embedding(cfg.vocab_size, cfg.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            [DecoderLayer(cfg, i, operations, device=device, dtype=dtype) for i in range(cfg.num_hidden_layers)]
        )
        self.norm = ReferenceRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, device=device, dtype=dtype)
        self.register_buffer("inv_freq", self._inv_freq(device), persistent=False)

    def _inv_freq(self, device=None) -> torch.Tensor:
        dim = self.cfg.head_dim
        exponents = torch.arange(0, dim, 2, dtype=torch.int64, device="cpu").to(torch.float32) / dim
        inv_freq = 1.0 / (self.cfg.rope_theta ** exponents)
        return inv_freq if device is None or torch.device(device).type == "meta" else inv_freq.to(device)

    def recompute_inv_freq(self) -> None:
        self.inv_freq = self._inv_freq(self.embed_tokens.weight.device)

    def _apply(self, fn, recurse=True):
        module = super()._apply(fn, recurse)
        self.recompute_inv_freq()
        return module

    def rope(self, start: int, length: int, dtype: torch.dtype, device: torch.device):
        return self.rope_at(torch.arange(start, start + length, device=device, dtype=torch.float32), dtype)

    def rope_at(self, positions: torch.Tensor, dtype: torch.dtype):
        freqs = torch.outer(positions.to(torch.float32), self.inv_freq.to(positions.device))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def new_cache(self, max_len: int, batch: int = 1, device=None, dtype: torch.dtype = torch.bfloat16) -> KVCache:
        if max_len > self.cfg.max_position_embeddings:
            raise ValueError(
                f"a {max_len}-token cache exceeds the model's {self.cfg.max_position_embeddings} positions"
            )
        device = device if device is not None else self.embed_tokens.weight.device
        shape = (batch, self.cfg.num_key_value_heads, max_len, self.cfg.head_dim)
        keys = [torch.empty(shape, device=device, dtype=dtype) for _ in range(self.cfg.num_hidden_layers)]
        values = [torch.empty(shape, device=device, dtype=dtype) for _ in range(self.cfg.num_hidden_layers)]
        return KVCache(keys=keys, values=values, max_len=max_len)

    def forward_embeddings(self, embeddings: torch.Tensor, cache: KVCache, impl: str = ATTENTION_SDPA) -> torch.Tensor:
        start = cache.filled
        length = embeddings.shape[1]
        if start + length > cache.max_len:
            raise ValueError(f"{start + length} positions overflow the {cache.max_len}-token KV cache")
        cos, sin = self.rope(start, length, embeddings.dtype, embeddings.device)
        x = embeddings
        for index, layer in enumerate(self.layers):
            raise_if_cancelled(index)
            x = layer(x, cos, sin, cache.keys[index], cache.values[index], start, impl)
        cache.filled = start + length
        return self.norm(x)
