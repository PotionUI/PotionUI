from __future__ import annotations

import numpy as np
import pytest
import torch

from src.platform.runtime.native.arch.deepseek_ocr.positions import (
    rel_pos_table,
    resize_abs_grid,
    resize_class_pos_table,
    resize_rel_pos,
)


def _linear_reference(values: np.ndarray, length: int) -> np.ndarray:
    source = values.shape[0]
    scale = source / length
    out = np.empty((length,) + values.shape[1:], dtype=np.float64)
    for index in range(length):
        position = max(scale * (index + 0.5) - 0.5, 0.0)
        low = int(position)
        high = low + 1 if low < source - 1 else low
        weight = position - low
        out[index] = (1 - weight) * values[low] + weight * values[high]
    return out


def _cubic(x: float, a: float = -0.5) -> float:
    x = abs(x)
    if x < 1:
        return ((a + 2) * x - (a + 3)) * x * x + 1
    if x < 2:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def _antialiased_bicubic_weights(source: int, target: int) -> np.ndarray:
    scale = source / target
    support = 2.0 * scale if scale >= 1 else 2.0
    inverse = 1.0 / scale if scale >= 1 else 1.0
    matrix = np.zeros((target, source), dtype=np.float64)
    for index in range(target):
        centre = scale * (index + 0.5)
        low = max(int(centre - support + 0.5), 0)
        high = min(int(centre + support + 0.5), source)
        weights = np.array([_cubic((j + low - centre + 0.5) * inverse) for j in range(high - low)])
        matrix[index, low:high] = weights / weights.sum()
    return matrix


def _bicubic_reference(grid: np.ndarray, size: int) -> np.ndarray:
    rows = _antialiased_bicubic_weights(grid.shape[-2], size)
    cols = _antialiased_bicubic_weights(grid.shape[-1], size)
    return np.einsum("ih,...hw,jw->...ij", rows, grid, cols)


def test_linear_rel_pos_resize_matches_hand_values():
    rel_pos = torch.tensor([[0.0], [1.0], [2.0]])
    resized = resize_rel_pos(rel_pos, 5)
    torch.testing.assert_close(resized[:, 0], torch.tensor([0.0, 0.4, 1.0, 1.6, 2.0]))


@pytest.mark.parametrize("source, target", [(127, 255), (27, 27), (15, 31), (9, 4)])
def test_linear_rel_pos_resize_matches_reference(source, target):
    generator = torch.Generator().manual_seed(source)
    rel_pos = torch.randn(source, 6, generator=generator, dtype=torch.float32)
    expected = _linear_reference(rel_pos.double().numpy(), target)
    torch.testing.assert_close(resize_rel_pos(rel_pos, target).double(), torch.from_numpy(expected), atol=5e-5, rtol=1e-4)


def test_linear_resize_keeps_the_table_dtype():
    rel_pos = torch.randn(127, 64).to(torch.bfloat16)
    assert resize_rel_pos(rel_pos, 255).dtype == torch.bfloat16
    assert resize_rel_pos(rel_pos, 127) is rel_pos


def test_rel_pos_table_indexes_relative_offsets():
    rel_pos = torch.arange(5, dtype=torch.float32)[:, None]
    table = rel_pos_table(3, 3, rel_pos)[..., 0]
    torch.testing.assert_close(table, torch.tensor([[2.0, 1.0, 0.0], [3.0, 2.0, 1.0], [4.0, 3.0, 2.0]]))


def test_rel_pos_table_interpolates_for_a_larger_grid():
    rel_pos = torch.randn(15, 4)
    table = rel_pos_table(16, 16, rel_pos)
    resized = resize_rel_pos(rel_pos, 31)
    assert table.shape == (16, 16, 4)
    torch.testing.assert_close(table[0, 0], resized[15])
    torch.testing.assert_close(table[15, 0], resized[30])
    torch.testing.assert_close(table[0, 15], resized[0])


def test_bicubic_hand_value_at_a_doubled_grid():
    grid = torch.tensor([[[[0.0, 0.0], [0.0, 1.0]]]])
    resized = resize_abs_grid(grid, 4)[0, 0]
    assert resized[0, 0].item() == pytest.approx((9 / 102) ** 2, rel=1e-5)
    assert resized[1, 1].item() == pytest.approx((29 / 140) ** 2, rel=1e-5)
    assert resized[3, 3].item() == pytest.approx((111 / 102) ** 2, rel=1e-5)
    assert resized[0, 3].item() == pytest.approx(-9 / 102 * 111 / 102, rel=1e-5)


@pytest.mark.parametrize("source, target", [(64, 128), (16, 32), (8, 16), (16, 16), (16, 12)])
def test_antialiased_bicubic_matches_reference(source, target):
    generator = torch.Generator().manual_seed(target)
    grid = torch.randn(1, 3, source, source, generator=generator)
    expected = _bicubic_reference(grid.double().numpy(), target)
    torch.testing.assert_close(resize_abs_grid(grid, target).double(), torch.from_numpy(expected), atol=1e-5, rtol=1e-5)


def test_class_token_row_is_kept_out_of_the_bicubic_resize():
    generator = torch.Generator().manual_seed(7)
    table = torch.randn(257, 8, generator=generator)
    resized = resize_class_pos_table(table, 1024)
    assert resized.shape == (1025, 8)
    torch.testing.assert_close(resized[0], table[0])
    grid = table[1:].reshape(16, 16, 8).permute(2, 0, 1).double().numpy()
    expected = _bicubic_reference(grid, 32).transpose(1, 2, 0).reshape(1024, 8)
    torch.testing.assert_close(resized[1:].double(), torch.from_numpy(expected), atol=1e-5, rtol=1e-5)
    assert resize_class_pos_table(table, 256) is table
