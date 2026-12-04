# Derived from:
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c modeling_unlimitedsvg.py (Copyright (c) 2026 Baidu, MIT),
#     itself from deepseek-ai/DeepSeek-OCR modeling_deepseekocr.py (Copyright (c) 2023 DeepSeek, MIT), image transform
#   baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c README.md (preprocessing settings)
# Re-expressed against this tree; local changes and the full provenance row: vendor/NOTICE.md.

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageOps

from .config import IMAGE_MEAN, IMAGE_STD, PAD_FILL

__all__ = ["content_box", "eight_bit", "flatten_alpha", "pad_image", "pixel_values"]

_SIXTEEN_BIT_MODES = ("I;16", "I;16L", "I;16B", "I;16N")
_SIXTEEN_BIT_SCALE = 65535 / 255


def eight_bit(image: Image.Image) -> Image.Image:
    if image.mode not in _SIXTEEN_BIT_MODES:
        return image
    values = np.asarray(image).astype(np.float64)
    gray = Image.fromarray(np.clip(np.rint(values / _SIXTEEN_BIT_SCALE), 0, 255).astype(np.uint8), mode="L")
    transparency = image.info.get("transparency")
    if isinstance(transparency, int):
        gray.info["transparency"] = int(min(255, max(0, round(transparency / _SIXTEEN_BIT_SCALE))))
    return gray


def flatten_alpha(image: Image.Image) -> Image.Image:
    image = eight_bit(image)
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def pad_image(image: Image.Image, size: int) -> Image.Image:
    upright = ImageOps.exif_transpose(image)
    return ImageOps.pad(
        flatten_alpha(upright), (size, size), method=Image.Resampling.BICUBIC, color=(PAD_FILL,) * 3,
    )


def content_box(width: int, height: int, size: int) -> tuple[int, int, int, int]:
    if width <= 0 or height <= 0 or size <= 0:
        raise ValueError(f"cannot pad a {width}x{height} image onto a {size} px square")
    if width > height:
        fitted_width, fitted_height = size, round(height / width * size)
    elif width < height:
        fitted_width, fitted_height = round(width / height * size), size
    else:
        fitted_width = fitted_height = size
    if not fitted_width or not fitted_height:
        raise ValueError(f"a {width}x{height} image is too elongated to pad onto a {size} px square")
    return round((size - fitted_width) * 0.5), round((size - fitted_height) * 0.5), fitted_width, fitted_height


def pixel_values(image: Image.Image, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    if image.mode != "RGB":
        image = image.convert("RGB")
    array = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).to(torch.float32) / 255.0
    return ((array - IMAGE_MEAN) / IMAGE_STD).unsqueeze(0).to(dtype)
