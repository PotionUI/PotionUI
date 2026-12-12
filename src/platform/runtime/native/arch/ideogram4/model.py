# Derived from: src/ideogram4/modeling_ideogram4_6.py and src/ideogram4/pipeline_ideogram4_6.py (ideogram-oss/ideogram4.6, Apache-2.0) - Ideogram 4.6 transformer block, interleaved MRoPE, scalar time embedding, packed text/reference/image layout and reference positions
from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ...base import NativeArchModule
from ...cancellation import raise_if_cancelled
from ...errors import NativeEngineUnsupportedError
from ...kernels import attention as _attention
from .config import Ideogram4Config

logger = logging.getLogger(__name__)

PATCH = 2
REFERENCE_PATCH = 4
IMAGE_POSITION_OFFSET = 65536
TIME_SCALE = 1e4
LLM_NORM_EPS = 1e-6
FINAL_NORM_EPS = 1e-6
QK_NORM_EPS = 1e-5
_SPLIT_QKV = ("to_q", "to_k", "to_v")
_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_DROPPED_KEYS = frozenset({"rotary_emb.inv_freq"})
_DROPPED_SUFFIXES = (".comfy_attention.config",)


def convert_ideogram4_state_dict(sd: dict[str, Tensor]) -> dict[str, Tensor]:
    out = {
        key: value
        for key, value in sd.items()
        if key not in _DROPPED_KEYS and not key.endswith(_DROPPED_SUFFIXES)
    }
    suffix = ".attention.to_q.weight"
    for base in sorted(key[: -len(suffix)] for key in out if key.endswith(suffix)):
        parts = [out.pop(f"{base}.attention.{name}.weight") for name in _SPLIT_QKV]
        if any(part.dtype not in _FLOAT_DTYPES for part in parts) or f"{base}.attention.to_q.weight_scale" in out:
            raise NativeEngineUnsupportedError(
                "Ideogram checkpoints with separate quantised q/k/v projections are not supported: "
                "use the ComfyUI int8 ConvRot or bf16 file"
            )
        out[f"{base}.attention.qkv.weight"] = torch.cat(parts, dim=0)
    for key in [key for key in out if ".attention.to_out.0." in key]:
        out[key.replace(".attention.to_out.0.", ".attention.o.")] = out.pop(key)
    return out


def image_tokens(latent: Tensor) -> Tensor:
    batch, channels, grid_h, grid_w = latent.shape
    ae_channels = channels // (PATCH * PATCH)
    tokens = latent.reshape(batch, ae_channels, PATCH, PATCH, grid_h, grid_w).permute(0, 4, 5, 2, 3, 1)
    return tokens.reshape(batch, grid_h * grid_w, channels)


def image_latent(tokens: Tensor, grid_h: int, grid_w: int) -> Tensor:
    batch, _, channels = tokens.shape
    ae_channels = channels // (PATCH * PATCH)
    latent = tokens.reshape(batch, grid_h, grid_w, PATCH, PATCH, ae_channels).permute(0, 5, 3, 4, 1, 2)
    return latent.reshape(batch, channels, grid_h, grid_w)


def reference_tokens(latent: Tensor) -> tuple[Tensor, tuple[int, int]]:
    if latent.ndim != 4 or latent.shape[0] != 1 or latent.shape[-1] % PATCH or latent.shape[-2] % PATCH:
        raise ValueError(f"a reference latent must be [1, C, H, W] with even H and W, got {tuple(latent.shape)}")
    unpacked = F.pixel_shuffle(latent, PATCH)
    _, channels, height, width = unpacked.shape
    grid_h, grid_w = height // REFERENCE_PATCH, width // REFERENCE_PATCH
    tokens = unpacked.reshape(1, channels, grid_h, REFERENCE_PATCH, grid_w, REFERENCE_PATCH)
    tokens = tokens.permute(0, 2, 4, 3, 5, 1).reshape(grid_h * grid_w, channels * REFERENCE_PATCH * REFERENCE_PATCH)
    return tokens, (grid_h, grid_w)


def grid_positions(grid_h: int, grid_w: int) -> Tensor:
    rows = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
    cols = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
    return torch.stack([torch.zeros_like(rows), rows, cols], dim=1)


def reference_positions(grids: Sequence[tuple[int, int]], start: int) -> Tensor:
    blocks = []
    next_start = 0
    for grid_h, grid_w in grids:
        offset = next_start + 1
        blocks.append(grid_positions(grid_h, grid_w) + offset)
        next_start = offset + max(grid_h, grid_w)
    positions = torch.cat(blocks, dim=0)
    return positions - int(positions.min()) + start


def build_positions(text_len: int, reference_grids: Sequence[tuple[int, int]], grid_h: int, grid_w: int) -> Tensor:
    text = torch.arange(text_len).view(-1, 1).expand(text_len, 3)
    parts = [text]
    if reference_grids:
        parts.append(reference_positions(reference_grids, text_len))
    parts.append(grid_positions(grid_h, grid_w) + IMAGE_POSITION_OFFSET)
    return torch.cat(parts, dim=0)


def rope_freqs(positions: Tensor, head_dim: int, theta: float, mrope_section: Sequence[int]) -> Tensor:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim))
    with torch.autocast(device_type=positions.device.type, enabled=False):
        freqs = positions.t().to(torch.float32).unsqueeze(-1) * inv_freq
    table = freqs[0].clone()
    for axis in (1, 2):
        index = slice(axis, mrope_section[axis] * 3, 3)
        table[..., index] = freqs[axis][..., index]
    return torch.cat((table.sin(), table.cos()), dim=-1).unsqueeze(0)


def time_features(t: Tensor, dim: int) -> Tensor:
    scaled = TIME_SCALE * t.to(torch.float32)
    half = dim // 2
    step = math.log(TIME_SCALE) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -step)
    phase = scaled.unsqueeze(-1) * freq
    return torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)


class _Table(nn.Module):
    def __init__(self, rows: int, dim: int, dtype=None, device=None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(rows, dim, dtype=dtype, device=device))


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, dtype=None, device=None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim, dtype=dtype, device=device))

    def args(self) -> dict:
        return {"norm": "rms", "eps": self.eps, "weight": self.weight}


class _Attention(nn.Module):
    def __init__(self, cfg: Ideogram4Config, operations, dtype=None, device=None) -> None:
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        dim = cfg.hidden_size
        self.heads = cfg.num_heads
        self.qkv = operations.Linear(dim, 3 * dim, bias=False, **kw)
        self.norm_q = _RMSNorm(cfg.head_dim, QK_NORM_EPS, **kw)
        self.norm_k = _RMSNorm(cfg.head_dim, QK_NORM_EPS, **kw)
        self.o = operations.Linear(dim, dim, bias=False, **kw)
        self.operations = operations

    def forward(self, x: Tensor, freqs: Tensor) -> Tensor:
        ops = self.operations
        q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, -1)).unbind(-3)
        q = ops.qk_norm_rope(q, freqs=freqs, layout="rotate_half", **self.norm_q.args())
        k = ops.qk_norm_rope(k, freqs=freqs, layout="rotate_half", **self.norm_k.args())
        out = _attention(q.transpose(1, 2).to(v.dtype), k.transpose(1, 2).to(v.dtype), v.transpose(1, 2), heads=self.heads)
        return self.o(out.transpose(1, 2).flatten(2))


class _FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int, operations, dtype=None, device=None) -> None:
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        self.w1 = operations.Linear(dim, hidden, bias=False, **kw)
        self.w2 = operations.Linear(hidden, dim, bias=False, **kw)
        self.w3 = operations.Linear(dim, hidden, bias=False, **kw)
        self.operations = operations

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(self.operations.act_gate(self.w1(x), mode="swiglu_split", up=self.w3(x)))


class Ideogram4Block(nn.Module):
    def __init__(self, cfg: Ideogram4Config, operations, dtype=None, device=None) -> None:
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        dim = cfg.hidden_size
        self.attention = _Attention(cfg, operations, **kw)
        self.feed_forward = _FeedForward(dim, cfg.ffn_dim, operations, **kw)
        self.attention_norm1 = _RMSNorm(dim, cfg.norm_eps, **kw)
        self.attention_norm2 = _RMSNorm(dim, cfg.norm_eps, **kw)
        self.ffn_norm1 = _RMSNorm(dim, cfg.norm_eps, **kw)
        self.ffn_norm2 = _RMSNorm(dim, cfg.norm_eps, **kw)
        self.adaln_modulation = operations.Linear(cfg.adaln_dim, 4 * dim, bias=True, **kw)
        self.operations = operations

    def forward(self, x: Tensor, freqs: Tensor, conditioning: Tensor) -> Tensor:
        ops = self.operations
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaln_modulation(conditioning).chunk(4, dim=-1)
        attended = self.attention(ops.norm_modulate(x, scale=scale_msa, **self.attention_norm1.args()), freqs)
        x = ops.gated_residual(x, attended, gate_msa, gate_fn="tanh", **self.attention_norm2.args())
        fed = self.feed_forward(ops.norm_modulate(x, scale=scale_mlp, **self.ffn_norm1.args()))
        return ops.gated_residual(x, fed, gate_mlp, gate_fn="tanh", **self.ffn_norm2.args())


class _TimeEmbedding(nn.Module):
    def __init__(self, dim: int, operations, dtype=None, device=None) -> None:
        super().__init__()
        self.dim = dim
        self.mlp_in = operations.Linear(dim, dim, bias=True, dtype=dtype, device=device)
        self.mlp_out = operations.Linear(dim, dim, bias=True, dtype=dtype, device=device)

    def forward(self, t: Tensor, dtype: torch.dtype) -> Tensor:
        return self.mlp_out(F.silu(self.mlp_in(time_features(t, self.dim).to(dtype))))


class _FinalLayer(nn.Module):
    def __init__(self, dim: int, out_channels: int, adaln_dim: int, operations, dtype=None, device=None) -> None:
        super().__init__()
        self.dim = dim
        self.adaln_modulation = operations.Linear(adaln_dim, dim, bias=True, dtype=dtype, device=device)
        self.linear = operations.Linear(dim, out_channels, bias=True, dtype=dtype, device=device)

    def forward(self, x: Tensor, conditioning: Tensor) -> Tensor:
        scale = 1.0 + self.adaln_modulation(F.silu(conditioning))
        return self.linear(F.layer_norm(x, (self.dim,), eps=FINAL_NORM_EPS) * scale)


class Ideogram4DiT(NativeArchModule):
    def __init__(self, cfg: Ideogram4Config, operations, dtype=None, device=None) -> None:
        super().__init__()
        kw = {"dtype": dtype, "device": device}
        dim = cfg.hidden_size
        self.cfg = cfg
        self.operations = operations
        self.patch_size = 1
        self.params = SimpleNamespace(in_channels=cfg.in_channels)
        self.input_proj = operations.Linear(cfg.in_channels, dim, bias=True, **kw)
        self.llm_cond_norm = _RMSNorm(cfg.llm_features_dim, LLM_NORM_EPS, **kw)
        self.llm_cond_proj = operations.Linear(cfg.llm_features_dim, dim, bias=True, **kw)
        self.t_embedding = _TimeEmbedding(dim, operations, **kw)
        self.adaln_proj = operations.Linear(dim, cfg.adaln_dim, bias=True, **kw)
        self.embed_image_indicator = _Table(2, dim, **kw)
        if cfg.reference_input:
            self.ref_latent_proj = operations.Linear(cfg.ref_channels, dim, bias=True, **kw)
            self.reference_latent_indicator = _Table(2, dim, **kw)
        self.layers = nn.ModuleList([Ideogram4Block(cfg, operations, **kw) for _ in range(cfg.num_layers)])
        self.final_layer = _FinalLayer(dim, cfg.in_channels, cfg.adaln_dim, operations, **kw)
        self._text_cache: tuple[Any, ...] | None = None
        self._reference_cache: tuple[Any, ...] | None = None
        self._rope_cache: tuple[Any, ...] | None = None

    @classmethod
    def from_config(cls, config: dict[str, Any], operations: Any) -> "Ideogram4DiT":
        return cls(Ideogram4Config.from_detect_config(config), operations=operations)

    def post_load(self) -> None:
        return None

    def release_derived_caches(self) -> int:
        released = 0
        for cached in (self._text_cache, self._reference_cache, self._rope_cache):
            if cached is not None and torch.is_tensor(cached[-1]):
                released += cached[-1].numel() * cached[-1].element_size()
        self._text_cache = None
        self._reference_cache = None
        self._rope_cache = None
        return released

    def _apply(self, fn, recurse: bool = True):
        self.release_derived_caches()
        return super()._apply(fn, recurse=recurse)

    def _text_states(self, context: Tensor, device: torch.device, dtype: torch.dtype) -> Tensor:
        cached = self._text_cache
        if cached is not None and cached[0] is context and cached[1] == (device, dtype):
            return cached[2]
        features = context.to(device=device, dtype=dtype)
        weight = self.llm_cond_norm.weight.to(device=device, dtype=dtype)
        states = self.llm_cond_proj(F.rms_norm(features, (features.shape[-1],), weight, LLM_NORM_EPS))
        self._text_cache = (context, (device, dtype), states)
        return states

    def _reference_states(
        self, ref_latents: Sequence[Tensor] | None, device: torch.device, dtype: torch.dtype,
    ) -> tuple[Tensor | None, tuple[tuple[int, int], ...]]:
        if not ref_latents:
            return None, ()
        if not self.cfg.reference_input:
            raise NativeEngineUnsupportedError(
                "this Ideogram checkpoint has no reference-image weights (Ideogram 4.0); edits need Ideogram 4.6"
            )
        cached = self._reference_cache
        if cached is not None and cached[0] is ref_latents and cached[1] == (device, dtype):
            return cached[3], cached[2]
        pieces = [reference_tokens(latent.to(device=device)) for latent in ref_latents]
        grids = tuple(grid for _, grid in pieces)
        tokens = torch.cat([token for token, _ in pieces], dim=0).to(dtype)
        states = self.ref_latent_proj(tokens).unsqueeze(0)
        self._reference_cache = (ref_latents, (device, dtype), grids, states)
        return states, grids

    def _rope(self, text_len: int, grids, grid_h: int, grid_w: int, device, dtype) -> Tensor:
        key = (text_len, grids, grid_h, grid_w, device, dtype)
        cached = self._rope_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        positions = build_positions(text_len, grids, grid_h, grid_w).to(device)
        freqs = rope_freqs(positions, self.cfg.head_dim, self.cfg.rope_theta, self.cfg.mrope_section).to(dtype)
        self._rope_cache = (key, freqs)
        return freqs

    def _rows(self, dtype: torch.dtype, device) -> tuple[Tensor, Tensor | None]:
        image_rows = self.embed_image_indicator.weight.to(device=device, dtype=dtype)
        reference = getattr(self, "reference_latent_indicator", None)
        reference_rows = None if reference is None else reference.weight.to(device=device, dtype=dtype)
        return image_rows, reference_rows

    def forward(
        self,
        x: Tensor,
        timestep: Tensor,
        context: Tensor,
        y: Tensor | None = None,
        guidance: Tensor | None = None,
        attention_mask: Tensor | None = None,
        ref_latents: Sequence[Tensor] | None = None,
        **kwargs: Any,
    ) -> Tensor:
        cfg = self.cfg
        if x.ndim != 4 or x.shape[1] != cfg.in_channels:
            raise ValueError(f"x must be [B, {cfg.in_channels}, H, W], got {tuple(x.shape)}")
        if context.ndim != 3 or context.shape[-1] != cfg.llm_features_dim:
            raise ValueError(f"context must be [B, S, {cfg.llm_features_dim}], got {tuple(context.shape)}")
        batch, _, grid_h, grid_w = x.shape
        if context.shape[0] not in (1, batch):
            raise ValueError("context batch must be 1 or match the latent batch")
        dtype = x.dtype
        device = x.device

        text = self._text_states(context, device, dtype)
        references, grids = self._reference_states(ref_latents, device, dtype)
        image = self.input_proj(image_tokens(x))

        t = (1.0 - timestep.reshape(-1).to(device=device, dtype=torch.float32)).to(dtype).float()
        t = t.expand(batch) if t.numel() == 1 else t
        conditioning = F.silu(self.adaln_proj(self.t_embedding(t, dtype))).unsqueeze(1)

        image_rows, reference_rows = self._rows(dtype, device)
        text = text + image_rows[0]
        image = image + image_rows[1]
        if reference_rows is not None:
            text = text + reference_rows[0]
            image = image + reference_rows[0]
        parts = [text.expand(batch, -1, -1)]
        if references is not None:
            references = references + image_rows[0] + reference_rows[1]
            parts.append(references.expand(batch, -1, -1))
        parts.append(image)
        hidden = torch.cat(parts, dim=1)

        freqs = self._rope(text.shape[1], grids, grid_h, grid_w, device, dtype)
        for index, layer in enumerate(self.layers):
            raise_if_cancelled(index)
            hidden = layer(hidden, freqs, conditioning)

        out = self.final_layer(hidden[:, -grid_h * grid_w:], conditioning)
        return -image_latent(out, grid_h, grid_w).to(dtype)
