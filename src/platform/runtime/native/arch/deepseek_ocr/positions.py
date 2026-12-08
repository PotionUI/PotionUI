# Derived from:
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c deepencoder.py (Copyright (c) 2026 Baidu, MIT),
#     itself from deepseek-ai/DeepSeek-OCR deepencoder.py (Copyright (c) 2023 DeepSeek, MIT), get_rel_pos / get_abs_pos helpers
#   facebookresearch/segment-anything segment_anything/modeling/image_encoder.py (Copyright (c) Meta Platforms, Inc. and affiliates, Apache-2.0), itself from detectron2 ViTDet
# Re-expressed against this tree; local changes and the full provenance row: vendor/NOTICE.md.

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["rel_pos_table", "resize_abs_grid", "resize_class_pos_table", "resize_rel_pos"]


def resize_rel_pos(rel_pos: torch.Tensor, length: int) -> torch.Tensor:
    if rel_pos.shape[0] == length:
        return rel_pos
    resized = F.interpolate(
        rel_pos.to(torch.float32).reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
        size=length,
        mode="linear",
    ).to(rel_pos.dtype)
    return resized.reshape(-1, length).permute(1, 0)


def rel_pos_table(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    table = resize_rel_pos(rel_pos, int(2 * max(q_size, k_size) - 1))
    q_coords = torch.arange(q_size, device=rel_pos.device)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size, device=rel_pos.device)[None, :] * max(q_size / k_size, 1.0)
    relative = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return table[relative.long()]


def resize_abs_grid(grid: torch.Tensor, size: int) -> torch.Tensor:
    if grid.shape[-1] == size and grid.shape[-2] == size:
        return grid
    return F.interpolate(
        grid.to(torch.float32), size=(size, size), mode="bicubic", antialias=True, align_corners=False,
    ).to(grid.dtype)


def resize_class_pos_table(table: torch.Tensor, tokens: int) -> torch.Tensor:
    width = table.shape[-1]
    source = int(round((table.shape[0] - 1) ** 0.5))
    target = int(tokens ** 0.5)
    if source == target:
        return table
    grid = table[1:].reshape(1, source, source, width).permute(0, 3, 1, 2)
    resized = resize_abs_grid(grid, target).permute(0, 2, 3, 1).reshape(target * target, width)
    return torch.cat([table[:1], resized], dim=0)
