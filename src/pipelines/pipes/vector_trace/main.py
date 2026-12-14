from __future__ import annotations

import io
import logging
import time
from typing import Callable, List, Optional, Tuple

from PIL import Image

from src.pipelines.contracts import (
    BasePipe,
    IOType,
    PipeConfigSpec,
    PipeInput,
    PipeInputSpec,
    PipeOutput,
    PipeOutputSpec,
)
from src.pipelines.outputs import (
    GalleryGenerationOutput,
    Icon,
    Progress,
    ProgressGenerationOutput,
    VectorGenerationOutput,
)
from src.pipelines.pipes._shared.imaging.flat_colors import (
    Color,
    flat_palette,
    flatten,
    snap_to_palette,
    upscale,
    upscale_factor,
)
from src.platform.filesystem.vector_formats import MAX_SVG_BYTES, InvalidSvgError, fit_svg, probe_svg, sanitize_svg
from src.platform.runtime.native.errors import SamplingCancelled

logger = logging.getLogger(__name__)

TARGET_SIDE = 1024
MAX_TRACE_SIDE = 2048
MAX_COLORS = 64
CURVES = ("spline", "polygon")
SIMPLER_PASSES = 3
SPECKLE_GROWTH = 4


class TooDetailedError(ValueError):
    pass


def prepare(image: Image.Image, colors: int, target: int = TARGET_SIDE) -> Tuple[Image.Image, List[Color], int]:
    flat = flatten(image)
    palette = flat_palette(flat, colors)
    scale = upscale_factor(*flat.size, target=target)
    return snap_to_palette(upscale(flat, scale), palette), palette, scale


def trace_once(image: Image.Image, colors: int, curves: str, speckle: int,
               corner_threshold: int) -> Tuple[str, List[Color], int]:
    import vtracer

    prepared, palette, scale = prepare(image, colors)
    buffer = io.BytesIO()
    prepared.save(buffer, format="PNG")
    svg = vtracer.convert_raw_image_to_svg(
        buffer.getvalue(), img_format="png", colormode="color", hierarchical="stacked", mode=curves,
        filter_speckle=max(1, speckle * scale), color_precision=8, layer_difference=1,
        corner_threshold=corner_threshold, length_threshold=4.0, max_iterations=10, splice_threshold=45,
        path_precision=2,
    )
    return svg, palette, scale


def trace_svg(image: Image.Image, colors: int = 16, curves: str = "spline", speckle: int = 4,
              corner_threshold: int = 60, is_cancelled: Optional[Callable[[], bool]] = None,
              limit: Optional[int] = None) -> Tuple[str, List[Color]]:
    limit = MAX_SVG_BYTES if limit is None else limit
    image = flatten(image)
    width, height = image.size
    if max(width, height) > MAX_TRACE_SIDE:
        image = image.copy()
        image.thumbnail((MAX_TRACE_SIDE, MAX_TRACE_SIDE), Image.Resampling.LANCZOS)
    for simpler in range(SIMPLER_PASSES + 1):
        if simpler and is_cancelled is not None and is_cancelled():
            raise SamplingCancelled()
        coarser = max(1, speckle) * SPECKLE_GROWTH ** simpler if simpler else speckle
        svg, palette, _ = trace_once(image, max(2, colors >> simpler), curves, coarser, corner_threshold)
        if len(svg.encode("utf-8")) <= limit:
            if simpler:
                logger.info("vector_trace: the image was too detailed, kept %d colors after %d simpler pass(es)",
                            len(palette), simpler)
            return fit_svg(sanitize_svg(svg), float(width), float(height)), palette
    raise TooDetailedError(
        f"the image is too detailed to trace into an SVG under {limit // (1024 * 1024)} MiB, even with "
        f"{max(2, colors >> SIMPLER_PASSES)} colors; it is likely a photo, which Image to SVG handles better"
    )


class VectorTracePipe(BasePipe):
    name = "vector_trace"
    description = "Trace an image into an SVG with vtracer: exact outlines of flat colors, on the CPU, in well under a second"

    @classmethod
    def configuration(cls) -> List[PipeConfigSpec]:
        return [
            PipeConfigSpec("colors", int, 16,
                           "Most colors to keep. The palette is read from the image; anti-aliasing shades "
                           "between two kept colors and colors under 0.2% of the image are dropped",
                           required=False, min_value=2, max_value=MAX_COLORS),
            PipeConfigSpec("curves", str, "spline",
                           "spline fits smooth curves; polygon keeps straight segments, for pixel art and plans",
                           required=False, choices=list(CURVES)),
            PipeConfigSpec("speckle", int, 4,
                           "Shapes smaller than this many source pixels across are dropped as noise",
                           required=False, min_value=0, max_value=64),
            PipeConfigSpec("corner_threshold", int, 60,
                           "Angle in degrees under which a turn stays a sharp corner instead of a curve",
                           required=False, min_value=0, max_value=180),
        ]

    @classmethod
    def inputs(cls) -> List[PipeInputSpec]:
        return [PipeInputSpec("image", IOType.IMAGE, True, "Image(s) to trace", is_array=True)]

    @classmethod
    def outputs(cls) -> List[PipeOutputSpec]:
        return [PipeOutputSpec("vector", IOType.VECTOR, "Sanitized SVG documents, one per image", is_array=True)]

    def process(
        self,
        pipe_input: PipeInput,
        generation_outputs: callable,
        is_cancelled: Optional[Callable[[], bool]] = None,
    ) -> PipeOutput:
        is_cancelled = is_cancelled or (lambda: False)
        images = list(pipe_input.input.get("image") or [])
        if not images:
            raise ValueError("vector_trace needs an image to trace, but none was provided")
        colors = int(self.config.get("colors", 16))
        curves = str(self.config.get("curves") or "spline")
        if curves not in CURVES:
            raise ValueError(f"vector_trace: curves must be one of {', '.join(CURVES)}, not {curves!r}")
        speckle = int(self.config.get("speckle", 4))
        corner = int(self.config.get("corner_threshold", 60))
        svgs: List[str] = []
        for index, image in enumerate(images):
            if is_cancelled():
                raise SamplingCancelled()
            generation_outputs(ProgressGenerationOutput(
                state="Tracing the image", icon=Icon(name="sparkles", effect="pulse"),
                progress=Progress(index, len(images)),
            ))
            started = time.perf_counter()
            try:
                svg, palette = trace_svg(image, colors, curves, speckle, corner, is_cancelled)
            except TooDetailedError as exc:
                raise ValueError(f"vector_trace: image {index + 1} cannot be traced: {exc}") from exc
            except InvalidSvgError as exc:
                raise ValueError(f"vector_trace: image {index + 1} produced an SVG that cannot be kept: {exc}") from exc
            logger.info("vector_trace image %d: %d colors, %d bytes in %.0f ms",
                        index, len(palette), len(svg), (time.perf_counter() - started) * 1000)
            info = probe_svg(svg)
            svgs.append(svg)
            generation_outputs(GalleryGenerationOutput(images=[], vectors=[VectorGenerationOutput(
                svg=svg, temporary=False, width=info.width, height=info.height,
            )]))
        generation_outputs(ProgressGenerationOutput(
            state="Traced the image" if len(svgs) == 1 else f"Traced <<NUMBER:{len(svgs)}>> images",
            icon=Icon(name="check"),
        ))
        return PipeOutput(output={"vector": svgs})
