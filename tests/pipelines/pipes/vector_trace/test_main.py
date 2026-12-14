from __future__ import annotations

import re

import pytest
from PIL import Image, ImageDraw

from src.pipelines.contracts import IOType, PipeInput
from src.pipelines.outputs import GalleryGenerationOutput
from src.pipelines.pipes.vector_trace import main as trace_main
from src.pipelines.pipes.vector_trace.main import TooDetailedError, VectorTracePipe, trace_svg
from src.platform.filesystem.vector_formats import probe_svg
from src.platform.runtime.native.errors import SamplingCancelled

pytest.importorskip("vtracer")


def _logo(size=(267, 189)) -> Image.Image:
    image = Image.new("RGB", (size[0] * 4, size[1] * 4), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.ellipse((40, 40, size[0] * 4 - 40, size[1] * 4 - 40), outline=(0, 0, 0), width=60)
    draw.polygon([(300, 600), (520, 200), (700, 620)], fill=(200, 30, 30))
    return image.resize(size, Image.Resampling.LANCZOS)


def _run(images, config=None, is_cancelled=None):
    outputs = []
    result = VectorTracePipe(config or {}).process(PipeInput(input={"image": images}), outputs.append, is_cancelled)
    return result, outputs


def _fills(svg: str) -> set[str]:
    return set(re.findall(r'fill="(#[0-9A-Fa-f]{6})"', svg))


def test_declares_an_image_to_vector_pipe():
    assert [(s.name, s.io_type) for s in VectorTracePipe.inputs()] == [("image", IOType.IMAGE)]
    assert [(s.name, s.io_type) for s in VectorTracePipe.outputs()] == [("vector", IOType.VECTOR)]
    config = {spec.name: spec for spec in VectorTracePipe.configuration()}
    assert config["colors"].default == 16
    assert config["curves"].choices == ["spline", "polygon"]


def test_a_small_logo_is_traced_in_its_own_colors_and_size():
    svg, palette = trace_svg(_logo())
    assert len(palette) == 3
    assert len(_fills(svg)) == 3
    info = probe_svg(svg)
    assert (info.width, info.height) == (267, 189)
    assert info.view_box == (0, 0, 1068, 756)
    assert "<?xml" not in svg and "<!--" not in svg


def test_polygon_outlines_use_no_curves():
    svg, _ = trace_svg(_logo(), curves="polygon")
    assert " C" not in svg


def test_each_image_is_emitted_as_a_kept_vector():
    result, outputs = _run([_logo(), _logo((120, 120))])
    svgs = result.output["vector"]
    gallery = [o for o in outputs if isinstance(o, GalleryGenerationOutput)]
    assert [g.vectors[0].svg for g in gallery] == svgs
    assert [(g.vectors[0].width, g.vectors[0].height) for g in gallery] == [(267, 189), (120, 120)]
    assert all(g.vectors[0].temporary is False and g.images == [] for g in gallery)


def test_unknown_outlines_are_refused():
    with pytest.raises(ValueError, match="curves must be one of"):
        _run([_logo()], {"curves": "bezier"})


def test_no_image_is_refused():
    with pytest.raises(ValueError, match="needs an image"):
        _run([])


def test_cancellation_stops_before_tracing():
    with pytest.raises(SamplingCancelled):
        _run([_logo()], is_cancelled=lambda: True)


def _calls(monkeypatch):
    original = trace_main.trace_once
    seen = []

    def spy(image, colors, curves, speckle, corner_threshold):
        seen.append((colors, speckle))
        return original(image, colors, curves, speckle, corner_threshold)

    monkeypatch.setattr(trace_main, "trace_once", spy)
    return seen


def _dotted(size=(1024, 1024)) -> Image.Image:
    image = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((100, 100, 500, 500), fill=(0, 0, 0))
    for x in range(8, size[0], 16):
        for y in range(8, size[1], 16):
            draw.rectangle((x, y, x + 2, y + 2), fill=(0, 0, 0))
    return image


def test_a_drawing_over_the_size_limit_is_traced_again_with_fewer_colors_and_larger_speckles(monkeypatch):
    seen = _calls(monkeypatch)
    full, _ = trace_svg(_dotted(), colors=16, speckle=0)
    del seen[:]
    limit = len(full.encode("utf-8")) // 2
    svg, _ = trace_svg(_dotted(), colors=16, speckle=0, limit=limit)
    assert seen == [(16, 0), (8, 4)]
    assert len(svg.encode("utf-8")) <= limit
    assert (probe_svg(svg).width, probe_svg(svg).height) == (1024, 1024)


def test_a_drawing_that_never_fits_is_refused_with_advice(monkeypatch):
    seen = _calls(monkeypatch)
    with pytest.raises(TooDetailedError, match="too detailed"):
        trace_svg(_logo(), colors=16, speckle=2, limit=10)
    assert seen == [(16, 2), (8, 8), (4, 32), (2, 128)]
    monkeypatch.setattr(trace_main, "MAX_SVG_BYTES", 10)
    with pytest.raises(ValueError, match="image 1 cannot be traced"):
        _run([_logo()])


def test_cancellation_stops_between_simpler_passes(monkeypatch):
    seen = _calls(monkeypatch)
    with pytest.raises(SamplingCancelled):
        trace_svg(_logo(), limit=10, is_cancelled=lambda: True)
    assert len(seen) == 1


def test_a_large_image_is_traced_at_a_bounded_size_and_shown_at_its_own(monkeypatch):
    sizes = []
    original = trace_main.trace_once

    def spy(image, colors, curves, speckle, corner_threshold):
        sizes.append(image.size)
        return original(image, colors, curves, speckle, corner_threshold)

    monkeypatch.setattr(trace_main, "trace_once", spy)
    image = Image.new("RGB", (5000, 2500), (255, 255, 255))
    ImageDraw.Draw(image).rectangle((1000, 500, 4000, 2000), fill=(0, 0, 0))

    svg, _ = trace_svg(image)

    assert sizes == [(trace_main.MAX_TRACE_SIDE, trace_main.MAX_TRACE_SIDE // 2)]
    assert (probe_svg(svg).width, probe_svg(svg).height) == (5000, 2500)
