from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from PIL import Image, ImageChops, ImageFilter, ImageOps

Color = Tuple[int, int, int]

MAX_SCALE = 8
PALETTE_SAMPLE = 512
INTERIOR_SPREAD = 12
MIN_SHARE = 0.002
MERGE_DISTANCE = 40.0
FLAT_TOLERANCE = 24.0
FLAT_SHARE = 0.97


def flatten(image: Image.Image) -> Image.Image:
    upright = ImageOps.exif_transpose(image)
    if upright.mode in ("RGBA", "LA", "PA") or "transparency" in upright.info:
        rgba = upright.convert("RGBA")
        white = Image.new("RGB", rgba.size, (255, 255, 255))
        white.paste(rgba, mask=rgba.getchannel("A"))
        return white
    return upright.convert("RGB")


def upscale_factor(width: int, height: int, target: int) -> int:
    return max(1, min(MAX_SCALE, math.ceil(target / max(width, height, 1))))


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _segment_distance(point: Color, start: Color, end: Color) -> float:
    direction = [e - s for s, e in zip(start, end)]
    offset = [p - s for s, p in zip(start, point)]
    length = sum(v * v for v in direction) or 1
    t = max(0.0, min(1.0, sum(d * o for d, o in zip(direction, offset)) / length))
    return _distance(point, [s + t * d for s, d in zip(start, direction)])


def _sample(image: Image.Image) -> Image.Image:
    sample = image.convert("RGB")
    if max(sample.size) > PALETTE_SAMPLE:
        sample.thumbnail((PALETTE_SAMPLE, PALETTE_SAMPLE), Image.Resampling.NEAREST)
    return sample


def _interior(sample: Image.Image) -> Image.Image:
    spread = ImageChops.subtract(sample.filter(ImageFilter.MaxFilter(3)), sample.filter(ImageFilter.MinFilter(3)))
    red, green, blue = spread.split()
    mask = ImageChops.lighter(ImageChops.lighter(red, green), blue).point(lambda value: 255 if value <= INTERIOR_SPREAD else 0)
    pixels = [color for color, keep in zip(sample.getdata(), mask.getdata()) if keep]
    if len(pixels) < sample.width * sample.height * MIN_SHARE:
        return sample
    strip = Image.new("RGB", (len(pixels), 1))
    strip.putdata(pixels)
    return strip


def flat_palette(image: Image.Image, most: int = 16) -> List[Color]:
    pixels = _interior(_sample(image))
    quantized = pixels.quantize(colors=max(2, most), method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    values = quantized.getpalette() or []
    total = pixels.width * pixels.height
    kept: List[Color] = []
    for count, index in sorted(quantized.getcolors() or [], reverse=True):
        color = tuple(values[index * 3:index * 3 + 3])
        if len(color) != 3 or count / total < MIN_SHARE:
            continue
        if any(_distance(color, other) < MERGE_DISTANCE for other in kept):
            continue
        kept.append(color)
    return kept or [(0, 0, 0)]


def flat_share(image: Image.Image, colors: Sequence[Color]) -> float:
    sample = _sample(image)
    pixels = sample.getcolors(sample.width * sample.height) or []
    total = sample.width * sample.height
    near = 0
    for count, color in pixels:
        nearest = min(_distance(color, other) for other in colors)
        if nearest <= FLAT_TOLERANCE or any(
            _segment_distance(color, first, second) <= FLAT_TOLERANCE / 2
            for i, first in enumerate(colors) for second in colors[i + 1:]
        ):
            near += count
    return near / total if total else 0.0


def is_flat(image: Image.Image, colors: Sequence[Color]) -> bool:
    return flat_share(image, colors) >= FLAT_SHARE


def snap_to_palette(image: Image.Image, colors: Sequence[Color]) -> Image.Image:
    flat = [channel for color in colors for channel in color]
    holder = Image.new("P", (1, 1))
    holder.putpalette(flat + flat[:3] * (256 - len(colors)))
    return image.convert("RGB").quantize(palette=holder, dither=Image.Dither.NONE).convert("RGB")


def upscale(image: Image.Image, factor: int) -> Image.Image:
    if factor <= 1:
        return image
    return image.resize((image.width * factor, image.height * factor), Image.Resampling.LANCZOS)
