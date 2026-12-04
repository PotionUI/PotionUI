from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from src.features.presets import PresetTemplateLoader
from src.features.presets.processor import PresetProcessor
from src.pipelines.contracts import PipeInput
from src.pipelines.outputs import GalleryGenerationOutput
from src.pipelines.pipes.generator.deepseek_ocr.main import GeneratorDeepseekOcrPipe
from src.pipelines.pipes.media_loader.main import MediaLoaderPipe
from src.pipelines.pipes.model_loader.deepseek_ocr.main import ModelLoaderDeepseekOcrPipe
from src.pipelines.pipes.param_emitter.main import ParamEmitterPipe
from src.platform.filesystem.vector_formats import probe_svg
from src.platform.templating.processor import TemplateProcessor
from tests.pipelines.pipes.generator.deepseek_ocr.test_gpu_end_to_end import FIXTURES, WEIGHTS_ENV, _Models

from ._bound_form import bound_form_data

pytestmark = [pytest.mark.requires_gpu, pytest.mark.requires_models, pytest.mark.slow]

PIPES = {
    "media_loader": MediaLoaderPipe,
    "param_emitter": ParamEmitterPipe,
    "model_loader/deepseek_ocr": ModelLoaderDeepseekOcrPipe,
    "generator/deepseek_ocr": GeneratorDeepseekOcrPipe,
}


@pytest.fixture(scope="module")
def weights():
    path = os.environ.get(WEIGHTS_ENV)
    if not path or not Path(path).is_file():
        pytest.skip(f"set {WEIGHTS_ENV} to the Unlimited-SVG safetensors file")
    return path


@pytest.fixture(scope="module")
def template():
    loader = PresetTemplateLoader(["content/presets"])
    loader.load_presets()
    return next(p for p in loader.presets if "marketplace/UnlimitedSVG" in Path(p.path).as_posix())


@pytest.fixture(scope="module")
def models():
    held = _Models()
    yield held
    for model in held.held.values():
        model.unload()
    torch.cuda.empty_cache()


def _run(template, models, form):
    processor = PresetProcessor(
        template_processor=TemplateProcessor(settings=Mock()), settings=Mock(), preset_template_loader=Mock(),
    )
    form = bound_form_data(template, "vectorize", form)
    pipes = processor.process(template, {"prompts": [], "mode": "vectorize", "form_data": form})
    produced = {}
    outputs = []
    for pipe in pipes:
        config = {**pipe["config"], "device": "cuda"}
        inputs = {"MODELS": models}
        for wire in pipe.get("input") or []:
            inputs[wire["name"]] = produced[wire["provider"]][wire["output_var"]]
        produced[pipe["id"]] = PIPES[pipe["name"]](config).process(PipeInput(input=inputs), outputs.append).output
    return produced["generator"], [o for o in outputs if isinstance(o, GalleryGenerationOutput)]


def test_the_rendered_pipeline_vectorizes_an_image_file(template, models, weights):
    result, gallery = _run(template, models, {
        "source_image": str(FIXTURES / "flowchart.png"), "model": weights, "max_new_tokens": 1024,
    })
    [svg] = result["vector"]
    assert [g.vectors[0].svg for g in gallery] == [svg]
    assert probe_svg(svg).view_box == (0.0, 128.0, 1024.0, 768.0)


def test_the_photo_choice_samples_with_the_seed(template, models, weights):
    form = {
        "source_image": str(FIXTURES / "icon.png"), "model": weights, "max_new_tokens": 4096,
        "image_kind": "photo", "seed": 7,
    }
    first, _ = _run(template, models, form)
    again, _ = _run(template, models, form)
    assert first["seed"] == [7]
    assert first["vector"] == again["vector"]
    assert probe_svg(first["vector"][0]).view_box == (0.0, 0.0, 1024.0, 1024.0)
