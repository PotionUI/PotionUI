# Derived from: src/ideogram4/pipeline_ideogram4_6.py (ideogram-oss/ideogram4.6, Apache-2.0) - Ideogram 4.6 size limits, reference snapping and the reference token budget
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from PIL import Image

OUTPUT_GRID = 16
REFERENCE_GRID = 32
MIN_SIDE = 256
MAX_SIDE = 8192
MAX_PIXELS = 4096 * 4096
MAX_ASPECT = 6.0
MAX_REFERENCE_PIXELS = 4096 * 4096
MAX_REFERENCE_TOKENS = 20480
MAX_REFERENCES = 10
DEFAULT_SIZE = (1024, 1024)
AUTO_RESOLUTION = "auto"


def as_rgb(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = (np.clip(array.astype(np.float32), 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(array[..., :3])


def check_size(name: str, width: int, height: int) -> None:
    if (
        min(width, height) < MIN_SIDE
        or max(width, height) > MAX_SIDE
        or width * height > MAX_PIXELS
        or max(width, height) > MAX_ASPECT * min(width, height)
    ):
        raise ValueError(
            f"{name} is {width}x{height}; Ideogram 4.6 needs each side from {MIN_SIDE} to {MAX_SIDE} pixels, "
            f"at most 4096x4096 pixels in total and an aspect ratio of at most 6:1"
        )


def snap_reference_size(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, (MAX_REFERENCE_PIXELS / float(width * height)) ** 0.5)
    new_width = max(REFERENCE_GRID, int(width * scale) // REFERENCE_GRID * REFERENCE_GRID)
    new_height = max(REFERENCE_GRID, int(height * scale) // REFERENCE_GRID * REFERENCE_GRID)
    return new_width, new_height


def reference_tokens(width: int, height: int) -> int:
    return (width // REFERENCE_GRID) * (height // REFERENCE_GRID)


def plan_references(images: Sequence[Image.Image]) -> list[tuple[int, int]]:
    if len(images) > MAX_REFERENCES:
        raise ValueError(f"Ideogram 4.6 takes at most {MAX_REFERENCES} reference images here, got {len(images)}")
    sizes = [snap_reference_size(*image.size) for image in images]
    for number, ((width, height), image) in enumerate(zip(sizes, images), start=1):
        check_size(f"Image {number} ({image.size[0]}x{image.size[1]} before resizing)", width, height)
    tokens = sum(reference_tokens(width, height) for width, height in sizes)
    if tokens > MAX_REFERENCE_TOKENS:
        raise ValueError(
            f"the reference images need {tokens} tokens at sizes {sizes}; Ideogram 4.6 reads at most "
            f"{MAX_REFERENCE_TOKENS}. Use fewer or smaller images."
        )
    return sizes


def resize_reference(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return image if image.size == size else image.resize(size, Image.Resampling.BICUBIC)


def resolve_output_size(resolution: str, references: Sequence[Image.Image]) -> tuple[tuple[int, int], tuple[int, int] | None]:
    if str(resolution).strip().lower() != AUTO_RESOLUTION:
        width, height = (int(part) for part in str(resolution).lower().split("x"))
        return (width, height), None
    if not references:
        return DEFAULT_SIZE, None
    return snap_reference_size(*references[0].size), references[0].size
