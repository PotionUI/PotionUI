# Derived from: src/ideogram4/snapback.py (ideogram-oss/ideogram4.6, Apache-2.0) - diff_snapback restoring the pixels an edit did not change from the first reference image
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

CHANGE_THRESHOLD = 15.0
BLUR = 8.0
FEATHER = 60.0
MIN_RING_PIXELS = 50


def _to_lab(cv2: Any, rgb: np.ndarray) -> np.ndarray:
    return np.asarray(cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB))


def _from_lab(cv2: Any, lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8))


def diff_snapback(output: Image.Image, reference: Image.Image) -> Image.Image:
    import cv2

    out = np.asarray(output.convert("RGB"), np.float32)
    ref_image = reference.convert("RGB")
    if ref_image.size != output.size:
        ref_image = ref_image.resize(output.size, Image.Resampling.LANCZOS)
    ref = np.asarray(ref_image, np.float32)

    difference = cv2.GaussianBlur(np.abs(out - ref).mean(-1), (0, 0), BLUR)
    core = (difference >= CHANGE_THRESHOLD).astype(np.uint8)

    distance = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    alpha = np.clip(1.0 - distance / FEATHER, 0.0, 1.0)
    alpha = alpha * alpha * (3 - 2 * alpha)

    if core.any():
        size = 2 * max(int(round(FEATHER)), 1) + 1
        ring = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))).astype(bool)
        ring &= ~core.astype(bool)
        if ring.sum() > MIN_RING_PIXELS:
            out_lab = _to_lab(cv2, out.astype(np.uint8))
            ref_lab = _to_lab(cv2, ref.astype(np.uint8))
            for channel in range(3):
                out_lab[..., channel] += float(ref_lab[..., channel][ring].mean() - out_lab[..., channel][ring].mean())
            out = np.asarray(_from_lab(cv2, out_lab), np.float32)

    alpha = alpha[..., None]
    result = ref * (1 - alpha) + out * alpha
    return Image.fromarray(result.clip(0, 255).astype(np.uint8))
