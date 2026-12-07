# Derived from:
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c deepencoder.py (Copyright (c) 2026 Baidu, MIT),
#     itself from deepseek-ai/DeepSeek-OCR deepencoder.py (Copyright (c) 2023 DeepSeek, MIT), CLIP-L vision tower
# Re-expressed against this tree; local changes and the full provenance row: vendor/NOTICE.md.

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...cancellation import raise_if_cancelled
from ...kernels import attention
from .config import ClipConfig
from .positions import resize_class_pos_table

__all__ = ["ClipEmbeddings", "ClipEncoder", "ClipLayer"]


def _wide_layer_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    weight = norm.weight.to(device=x.device, dtype=torch.float32)
    bias = norm.bias.to(device=x.device, dtype=torch.float32)
    return F.layer_norm(x.to(torch.float32), norm.normalized_shape, weight, bias, norm.eps)


def quick_gelu(x: torch.Tensor) -> torch.Tensor:
    wide = x.to(torch.float32)
    return (wide * torch.sigmoid(1.702 * wide)).to(x.dtype)


class ClipAttention(nn.Module):
    def __init__(self, cfg: ClipConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.head_dim
        self.qkv_proj = operations.Linear(cfg.width, cfg.width * 3, bias=True, device=device, dtype=dtype)
        self.out_proj = operations.Linear(cfg.width, cfg.width, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        qkv = self.qkv_proj(x).view(batch, tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        out = attention(qkv[0], qkv[1], qkv[2], backend="sdpa")
        return self.out_proj(out.permute(0, 2, 1, 3).reshape(batch, tokens, -1))


class ClipMlp(nn.Module):
    def __init__(self, cfg: ClipConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.fc1 = operations.Linear(cfg.width, cfg.mlp_dim, bias=True, device=device, dtype=dtype)
        self.fc2 = operations.Linear(cfg.mlp_dim, cfg.width, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(quick_gelu(self.fc1(x)))


class ClipLayer(nn.Module):
    def __init__(self, cfg: ClipConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.self_attn = ClipAttention(cfg, operations, device=device, dtype=dtype)
        self.mlp = ClipMlp(cfg, operations, device=device, dtype=dtype)
        self.layer_norm1 = operations.LayerNorm(cfg.width, eps=cfg.norm_eps, device=device, dtype=dtype)
        self.layer_norm2 = operations.LayerNorm(cfg.width, eps=cfg.norm_eps, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
        x = x + self.self_attn(_wide_layer_norm(self.layer_norm1, x).to(compute_dtype))
        return x + self.mlp(_wide_layer_norm(self.layer_norm2, x).to(compute_dtype))


class ClipEmbeddings(nn.Module):
    def __init__(self, cfg: ClipConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.class_embedding = nn.Parameter(torch.empty(cfg.width, device=device, dtype=dtype))
        self.patch_embedding = operations.Conv2d(
            3, cfg.width, kernel_size=cfg.patch_size, stride=cfg.patch_size, bias=False, device=device, dtype=dtype,
        )
        self.position_embedding = operations.Embedding(cfg.num_positions, cfg.width, device=device, dtype=dtype)

    def forward(self, patch_embeds: torch.Tensor) -> torch.Tensor:
        batch = patch_embeds.shape[0]
        patches = patch_embeds.flatten(2).transpose(1, 2)
        cls = self.class_embedding.to(patches.dtype).expand(batch, 1, -1)
        embeddings = torch.cat([cls, patches], dim=1)
        table = self.position_embedding.weight.to(device=patches.device, dtype=patches.dtype)
        return embeddings + resize_class_pos_table(table, embeddings.shape[1] - 1).unsqueeze(0)


class ClipEncoder(nn.Module):
    def __init__(self, cfg: ClipConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.embeddings = ClipEmbeddings(cfg, operations, device=device, dtype=dtype)
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(
            [ClipLayer(cfg, operations, device=device, dtype=dtype) for _ in range(cfg.layers)]
        )
        self.pre_layrnorm = operations.LayerNorm(cfg.width, eps=cfg.pre_norm_eps, device=device, dtype=dtype)

    def forward(self, sam_features: torch.Tensor) -> torch.Tensor:
        compute_dtype = sam_features.dtype
        x = _wide_layer_norm(self.pre_layrnorm, self.embeddings(sam_features))
        for index, layer in enumerate(self.transformer.layers):
            raise_if_cancelled(index)
            x = layer(x, compute_dtype)
        return x
