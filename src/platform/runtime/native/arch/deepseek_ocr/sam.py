# Derived from:
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c deepencoder.py (Copyright (c) 2026 Baidu, MIT),
#     itself from deepseek-ai/DeepSeek-OCR deepencoder.py (Copyright (c) 2023 DeepSeek, MIT), SAM ViT-B encoder
#   facebookresearch/segment-anything segment_anything/modeling/image_encoder.py (Copyright (c) Meta Platforms, Inc. and affiliates, Apache-2.0), itself from detectron2 ViTDet
# Re-expressed against this tree; local changes and the full provenance row: vendor/NOTICE.md.

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...cancellation import raise_if_cancelled
from ...kernels import attention
from .config import SamConfig
from .positions import rel_pos_table, resize_abs_grid

__all__ = ["LayerNorm2d", "SamAttention", "SamBlock", "SamEncoder", "window_partition", "window_unpartition"]


def window_partition(x: torch.Tensor, window: int) -> tuple[torch.Tensor, tuple[int, int]]:
    batch, height, width, channels = x.shape
    pad_h = (window - height % window) % window
    pad_w = (window - width % window) % window
    if pad_h or pad_w:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    padded_h, padded_w = height + pad_h, width + pad_w
    x = x.view(batch, padded_h // window, window, padded_w // window, window, channels)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window, window, channels)
    return windows, (padded_h, padded_w)


def window_unpartition(
    windows: torch.Tensor, window: int, padded: tuple[int, int], size: tuple[int, int],
) -> torch.Tensor:
    padded_h, padded_w = padded
    height, width = size
    batch = windows.shape[0] // (padded_h * padded_w // window // window)
    x = windows.view(batch, padded_h // window, padded_w // window, window, window, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(batch, padded_h, padded_w, -1)
    if padded_h > height or padded_w > width:
        x = x[:, :height, :width, :].contiguous()
    return x


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6, device=None, dtype=None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(channels, device=device, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        centred = x - x.mean(1, keepdim=True)
        wide = centred.to(torch.float32)
        normed = wide / torch.sqrt(wide.pow(2).mean(1, keepdim=True) + self.eps)
        weight = self.weight.to(device=x.device, dtype=torch.float32)[:, None, None]
        bias = self.bias.to(device=x.device, dtype=torch.float32)[:, None, None]
        return (weight * normed + bias).to(x.dtype)


class SamAttention(nn.Module):
    def __init__(self, dim: int, heads: int, rel_size: int, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = operations.Linear(dim, dim * 3, bias=True, device=device, dtype=dtype)
        self.proj = operations.Linear(dim, dim, bias=True, device=device, dtype=dtype)
        self.rel_pos_h = nn.Parameter(torch.empty(2 * rel_size - 1, self.head_dim, device=device, dtype=dtype))
        self.rel_pos_w = nn.Parameter(torch.empty(2 * rel_size - 1, self.head_dim, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor, query_rows: int | None = None) -> torch.Tensor:
        batch, height, width, _ = x.shape
        tokens = height * width
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        table_h = rel_pos_table(height, height, self.rel_pos_h.to(q.dtype))
        table_w = rel_pos_table(width, width, self.rel_pos_w.to(q.dtype))
        rows = height if not query_rows else max(1, min(height, int(query_rows)))
        out = q.new_empty(q.shape) if rows < height else None
        for start in range(0, height, rows):
            stop = min(height, start + rows)
            span = stop - start
            chunk = q[:, :, start * width:stop * width]
            grid = chunk.reshape(batch * self.heads, span, width, self.head_dim)
            rel_h = torch.einsum("bhwc,hkc->bhwk", grid, table_h[start:stop])
            rel_w = torch.einsum("bhwc,wkc->bhwk", grid, table_w)
            bias = (
                rel_h.reshape(batch, self.heads, span * width, height, 1)
                + rel_w.reshape(batch, self.heads, span * width, 1, width)
            ).view(batch, self.heads, span * width, tokens)
            del rel_h, rel_w
            result = attention(chunk, k, v, mask=bias, backend="sdpa")
            del bias
            if out is None:
                out = result
            else:
                out[:, :, start * width:stop * width] = result
            del result
        x = out.view(batch, self.heads, height, width, -1).permute(0, 2, 3, 1, 4).reshape(batch, height, width, -1)
        return self.proj(x)


class SamMlp(nn.Module):
    def __init__(self, dim: int, hidden: int, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.lin1 = operations.Linear(dim, hidden, bias=True, device=device, dtype=dtype)
        self.lin2 = operations.Linear(hidden, dim, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(F.gelu(self.lin1(x)))


class SamBlock(nn.Module):
    def __init__(self, cfg: SamConfig, window: int, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.window = window
        self.norm1 = operations.LayerNorm(cfg.width, eps=cfg.norm_eps, device=device, dtype=dtype)
        self.attn = SamAttention(
            cfg.width, cfg.heads, window if window else cfg.pretrain_grid, operations, device=device, dtype=dtype,
        )
        self.norm2 = operations.LayerNorm(cfg.width, eps=cfg.norm_eps, device=device, dtype=dtype)
        self.mlp = SamMlp(cfg.width, cfg.mlp_dim, operations, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, query_rows: int | None = None) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window:
            height, width = x.shape[1], x.shape[2]
            windows, padded = window_partition(x, self.window)
            x = window_unpartition(self.attn(windows), self.window, padded, (height, width))
        else:
            x = self.attn(x, query_rows)
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, cfg: SamConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.proj = operations.Conv2d(
            3, cfg.width, kernel_size=cfg.patch_size, stride=cfg.patch_size, bias=True, device=device, dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)


class SamEncoder(nn.Module):
    def __init__(self, cfg: SamConfig, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg, operations, device=device, dtype=dtype)
        grid = cfg.pretrain_grid
        self.pos_embed = nn.Parameter(torch.empty(1, grid, grid, cfg.width, device=device, dtype=dtype))
        self.blocks = nn.ModuleList([
            SamBlock(cfg, 0 if i in cfg.global_attn_indexes else cfg.window_size, operations, device=device, dtype=dtype)
            for i in range(cfg.depth)
        ])
        self.neck = nn.Sequential(
            operations.Conv2d(cfg.width, cfg.out_chans, kernel_size=1, bias=False, device=device, dtype=dtype),
            LayerNorm2d(cfg.out_chans, device=device, dtype=dtype),
            operations.Conv2d(cfg.out_chans, cfg.out_chans, kernel_size=3, padding=1, bias=False, device=device, dtype=dtype),
            LayerNorm2d(cfg.out_chans, device=device, dtype=dtype),
        )
        channels = (cfg.out_chans, *cfg.downsample_channels)
        for index, (source, target) in enumerate(zip(channels, channels[1:])):
            self.add_module(
                f"net_{index + 2}",
                operations.Conv2d(source, target, kernel_size=3, stride=2, padding=1, bias=False, device=device, dtype=dtype),
            )

    def downsamplers(self) -> list[nn.Module]:
        return [getattr(self, f"net_{index + 2}") for index in range(len(self.cfg.downsample_channels))]

    def forward(self, pixels: torch.Tensor, query_rows: int | None = None) -> torch.Tensor:
        x = self.patch_embed(pixels)
        pos = self.pos_embed.to(x.dtype).permute(0, 3, 1, 2)
        x = x + resize_abs_grid(pos, x.shape[1]).permute(0, 2, 3, 1)
        for index, block in enumerate(self.blocks):
            raise_if_cancelled(index)
            x = block(x, query_rows)
        x = self.neck(x.permute(0, 3, 1, 2))
        for downsample in self.downsamplers():
            x = downsample(x)
        return x
