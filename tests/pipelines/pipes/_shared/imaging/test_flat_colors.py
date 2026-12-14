from __future__ import annotations

import time

from PIL import Image, ImageDraw, ImageFilter

from src.pipelines.pipes._shared.imaging.flat_colors import (
    MAX_SCALE,
    flat_palette,
    flat_share,
    flatten,
    is_flat,
    snap_to_palette,
    upscale,
    upscale_factor,
)


def _logo(size=(267, 189), ink=(0, 0, 0), paper=(255, 255, 255)) -> Image.Image:
    image = Image.new("RGB", (size[0] * 4, size[1] * 4), paper)
    draw = ImageDraw.Draw(image)
    draw.ellipse((40, 40, size[0] * 4 - 40, size[1] * 4 - 40), outline=ink, width=60)
    draw.polygon([(300, 600), (520, 200), (700, 620)], fill=ink)
    return image.resize(size, Image.Resampling.LANCZOS)


def _gradient(size=(128, 96)) -> Image.Image:
    image = Image.new("RGB", size)
    image.putdata([(x * 2, y * 2, (x + y) % 256) for y in range(size[1]) for x in range(size[0])])
    return image


def test_an_anti_aliased_logo_keeps_only_its_two_colors():
    palette = flat_palette(_logo())
    assert len(palette) == 2
    assert {min(palette, key=sum), max(palette, key=sum)} == set(palette)
    assert sum(min(palette, key=sum)) < 30 and sum(max(palette, key=sum)) > 735


def test_colored_shapes_keep_each_color_and_drop_the_blends():
    image = Image.new("RGB", (800, 480), (244, 233, 208))
    draw = ImageDraw.Draw(image)
    draw.ellipse((80, 80, 400, 400), fill=(192, 57, 43))
    draw.rectangle((440, 120, 720, 360), fill=(44, 62, 80))
    small = image.resize((200, 120), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(0.6))
    palette = flat_palette(small)
    assert len(palette) == 3
    for color in ((244, 233, 208), (192, 57, 43), (44, 62, 80)):
        assert min(sum(abs(a - b) for a, b in zip(color, kept)) for kept in palette) < 24


def test_the_limit_caps_the_palette():
    assert len(flat_palette(_gradient(), most=4)) <= 4


def test_a_logo_is_flat_and_a_gradient_is_not():
    logo = _logo()
    assert is_flat(logo, flat_palette(logo))
    gradient = _gradient()
    assert not is_flat(gradient, flat_palette(gradient))


def test_snapping_leaves_only_palette_colors():
    logo = upscale(_logo(), 4)
    palette = flat_palette(logo)
    snapped = snap_to_palette(logo, palette)
    assert {color for _, color in snapped.getcolors(1 << 20)} <= set(palette)


def test_transparency_is_flattened_onto_white():
    image = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    image.putpixel((1, 1), (10, 20, 30, 255))
    flat = flatten(image)
    assert flat.mode == "RGB"
    assert flat.getpixel((0, 0)) == (255, 255, 255)
    assert flat.getpixel((1, 1)) == (10, 20, 30)


def test_the_upscale_factor_reaches_the_target_within_bounds():
    assert upscale_factor(267, 189, 1024) == 4
    assert upscale_factor(2000, 100, 1024) == 1
    assert upscale_factor(8, 8, 1024) == MAX_SCALE
    assert upscale(Image.new("RGB", (3, 2)), 4).size == (12, 8)
    assert upscale(Image.new("RGB", (3, 2)), 1).size == (3, 2)


def test_judging_a_photo_stays_fast():
    photo = Image.effect_noise((256, 256), 64).convert("RGB")
    photo.putdata([(r, (r * 7 + i) % 256, (i * 13) % 256) for i, (r, _, _) in enumerate(photo.getdata())])
    palette = flat_palette(photo)
    started = time.perf_counter()
    share = flat_share(photo, palette)
    assert time.perf_counter() - started < 2.0
    assert share < 0.97


def test_the_flat_share_counts_palette_colors_and_the_blends_between_them():
    image = Image.new("RGB", (10, 1))
    image.putdata([(0, 0, 0)] * 4 + [(255, 255, 255)] * 3 + [(128, 128, 128)] * 2 + [(255, 0, 0)])
    assert flat_share(image, [(0, 0, 0), (255, 255, 255)]) == 0.9
