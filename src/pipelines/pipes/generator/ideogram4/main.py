from __future__ import annotations

from dataclasses import replace
from typing import Any, List, Optional, Tuple

import numpy as np
from PIL import Image

from src.pipelines.contracts import IOType, PipeConfigSpec, PipeInput, PipeInputSpec, PipeOutputSpec, logger
from src.pipelines.pipes._shared.generation.config_specs import (
    device_config_spec,
    preview_config_spec,
    seed_config_spec,
)
from src.pipelines.pipes._shared.generation.flow_generator_pipe import FlowMatchGeneratorPipe
from src.pipelines.pipes._shared.generation.generator_base import GeneratorContext
from src.pipelines.pipes.generator.ideogram4.engine import Ideogram4NativeGenerator
from src.pipelines.pipes.generator.ideogram4.references import (
    OUTPUT_GRID,
    as_rgb,
    check_size,
    plan_references,
    resize_reference,
    resolve_output_size,
)
from src.pipelines.pipes.generator.ideogram4.snapback import diff_snapback
from src.platform.runtime.native.errors import NativeEngineUnsupportedError

FAMILY = "ideogram4"
VARIANT = "ideogram46"
SCHEDULE = "ideogram_logit_normal"
SCHEDULE_OPTIONS = {"mu": 1.25, "std": 2.25, "alpha": 0.25}
SAMPLER = "euler"
STEPS = 12
V4_REFUSAL = (
    "this file is Ideogram 4.0 ({variant}), which needs its separate unconditional model and 20-48 guided steps; "
    "this preset runs Ideogram 4.6. Pick ideogram_4.6_int8_convrot or ideogram_4.6_bf16."
)


class GeneratorIdeogram4Pipe(FlowMatchGeneratorPipe):
    name = "generator"
    description = "Native Ideogram 4.6 generator: text to image, or an edit guided by reference images"
    family_tag = "GENERATOR IDEOGRAM"
    supports_shift = False

    def _generator_class(self):
        return Ideogram4NativeGenerator

    @classmethod
    def configuration(cls) -> List[PipeConfigSpec]:
        return [
            PipeConfigSpec("mode", str, "txt2img", "Generation mode", required=False, choices=["txt2img", "edit"]),
            PipeConfigSpec("steps", int, STEPS, "Denoising steps (the model is distilled for 12)", required=False,
                           min_value=1, max_value=48),
            PipeConfigSpec("sampler", str, SAMPLER, "Sampler (the distilled model samples with Euler)",
                           required=False, choices=[SAMPLER]),
            PipeConfigSpec("resolution", str, "1024x1024", "Resolution (WxH), or 'auto' for image 1's size",
                           required=False),
            PipeConfigSpec("quantity", int, 1, "Number of images", required=False, min_value=1, max_value=10),
            PipeConfigSpec("snapback", bool, True,
                           "Edit: restore the pixels the edit did not change from image 1", required=False),
            seed_config_spec(),
            device_config_spec(),
            preview_config_spec(),
        ]

    @classmethod
    def inputs(cls) -> List[PipeInputSpec]:
        return [
            PipeInputSpec("model", IOType.MODEL, True, "Ideogram 4.6 model bundle", is_array=False),
            PipeInputSpec("conditioning", IOType.CONDITIONING, True, "Encoded prompt conditioning (per image)",
                          is_array=True),
            PipeInputSpec("seed", IOType.SEED, False, "Random seeds", is_array=True),
            PipeInputSpec("reference_images", IOType.IMAGE, False, "Edit images in order; image 1 is edited",
                          is_array=True),
        ]

    @classmethod
    def outputs(cls) -> List[PipeOutputSpec]:
        return [PipeOutputSpec("image", IOType.IMAGE, "Generated images", is_array=True)]

    def build_context(self, pipe_input: PipeInput) -> GeneratorContext:
        references = [as_rgb(image) for image in (pipe_input.input.get("reference_images") or [])]
        mode = str(self.config.get("mode", "txt2img"))
        if mode == "edit" and not references:
            raise ValueError("Ideogram 4.6 edit needs at least one reference image")
        sizes = plan_references(references)
        (width, height), match_size = resolve_output_size(self.config.get("resolution", "1024x1024"), references)
        if width % OUTPUT_GRID or height % OUTPUT_GRID:
            raise ValueError(f"the output size {width}x{height} must be a multiple of {OUTPUT_GRID} on each side")
        check_size("The output image", width, height)
        self.config = {
            **self.config, "resolution": f"{width}x{height}", "sampler": SAMPLER, "guidance": 1.0,
            "steps": int(self.config.get("steps", STEPS)), "iterate_mode": False,
        }
        ctx = super().build_context(pipe_input)
        gen: Ideogram4NativeGenerator = ctx.extra["generator"]
        if gen.spec.family != FAMILY:
            raise NativeEngineUnsupportedError(
                f"this preset needs an Ideogram 4.6 DiT, but the selected file is a {gen.spec.family} model"
            )
        if gen.spec.variant != VARIANT:
            raise NativeEngineUnsupportedError(V4_REFUSAL.format(variant=gen.spec.variant))
        ctx.extra["step_cache_options"] = None
        ctx.extra["schedule_settings"] = {"schedule": SCHEDULE, "schedule_options": dict(SCHEDULE_OPTIONS)}
        ctx.extra["reference_images"] = references
        ctx.extra["match_size"] = match_size
        ctx.extra["reference_latents"] = [
            gen.encode_image(np.asarray(resize_reference(image, size))) for image, size in zip(references, sizes)
        ]
        return ctx

    def attach_conditioning(self, ctx: GeneratorContext, cond: dict,
                            uncond: Optional[dict]) -> Tuple[dict, Optional[dict]]:
        latents = ctx.extra.get("reference_latents") or []
        if not latents:
            return cond, None
        return {**cond, "ref_latents": list(latents)}, None

    def generate_one(self, ctx: GeneratorContext, index: int, seed: int, progress: Any):
        result = super().generate_one(ctx, index, seed, progress)
        image = finish_edit(
            result.image, ctx.extra.get("reference_images") or [], ctx.extra.get("match_size"),
            bool(self.config.get("snapback", True)),
        )
        if image is result.image:
            return result
        return replace(result, image=image, resolution=image.size)


def finish_edit(image: Image.Image, references: list, match_size: Optional[tuple[int, int]],
                snapback: bool) -> Image.Image:
    if match_size is not None and image.size != tuple(match_size):
        image = image.resize(tuple(match_size), Image.Resampling.BICUBIC)
    if snapback and references and image.size == references[0].size:
        try:
            return diff_snapback(image, references[0])
        except ImportError:
            logger.warning("[GENERATOR IDEOGRAM] OpenCV is unavailable; returning the edit without snapback")
    return image
