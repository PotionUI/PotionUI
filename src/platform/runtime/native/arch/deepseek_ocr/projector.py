from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["LinearProjector", "assemble_global_view"]


class LinearProjector(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, operations, device=None, dtype=None) -> None:
        super().__init__()
        self.layers = operations.Linear(input_dim, output_dim, bias=True, device=device, dtype=dtype)

    def forward(self, clip_tokens: torch.Tensor, sam_features: torch.Tensor) -> torch.Tensor:
        sam_tokens = sam_features.flatten(2).permute(0, 2, 1)
        features = torch.cat((clip_tokens.to(sam_tokens.dtype), sam_tokens), dim=-1)
        return self.layers(features)


def assemble_global_view(
    projected: torch.Tensor, image_newline: torch.Tensor, view_separator: torch.Tensor,
) -> torch.Tensor:
    tokens, width = projected.shape[-2], projected.shape[-1]
    side = int(round(tokens ** 0.5))
    if side * side != tokens:
        raise ValueError(f"{tokens} projected tokens do not form a square grid")
    grid = projected.reshape(side, side, width)
    newline = image_newline.to(dtype=grid.dtype, device=grid.device)[None, None, :].expand(side, 1, width)
    rows = torch.cat([grid, newline], dim=1).reshape(-1, width)
    separator = view_separator.to(dtype=grid.dtype, device=grid.device)[None, :]
    return torch.cat([rows, separator], dim=0)
