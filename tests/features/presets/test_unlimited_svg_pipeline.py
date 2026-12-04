from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

from src.features.generation.engine import GenerationEngine
from src.features.presets import PresetTemplateLoader
from src.features.presets.processor import PresetProcessor
from src.pipelines.pipes.generator.deepseek_ocr import main as generator_main
from src.pipelines.pipes.generator.deepseek_ocr.main import GeneratorDeepseekOcrPipe
from src.pipelines.pipes.media_loader.main import MediaLoaderPipe
from src.pipelines.pipes.model_loader.deepseek_ocr import main as loader_main
from src.pipelines.pipes.model_loader.deepseek_ocr.main import ModelLoaderDeepseekOcrPipe
from src.pipelines.pipes.param_emitter.main import ParamEmitterPipe
from src.platform.filesystem.yaml_io import load_yaml_file
from src.platform.templating.processor import TemplateProcessor

from ._bound_form import bound_form_data

PRESET_DIR = Path("content/presets/marketplace/UnlimitedSVG")
MODEL = "models/diffusion_models/unlimited_svg_bf16.safetensors"

PIPE_CLASSES = {
    "media_loader": MediaLoaderPipe,
    "param_emitter": ParamEmitterPipe,
    "model_loader/deepseek_ocr": ModelLoaderDeepseekOcrPipe,
    "generator/deepseek_ocr": GeneratorDeepseekOcrPipe,
}


@pytest.fixture(scope="module")
def template():
    loader = PresetTemplateLoader(["content/presets"])
    loader.load_presets()
    found = next((p for p in loader.presets if "marketplace/UnlimitedSVG" in Path(p.path).as_posix()), None)
    if found is None:
        pytest.fail("marketplace/UnlimitedSVG preset not present")
    return found


def _process(template, form_over=None):
    processor = PresetProcessor(
        template_processor=TemplateProcessor(settings=Mock()), settings=Mock(), preset_template_loader=Mock(),
    )
    form_data = {"source_image": "/storage/uploads/chart.png", "model": MODEL}
    form_data.update(form_over or {})
    form_data = bound_form_data(template, "vectorize", form_data)
    return processor.process(template, {"prompts": [], "mode": "vectorize", "form_data": form_data})


def _pipe(pipes, pipe_id):
    return next(p for p in pipes if p.get("id") == pipe_id)


def _model_field():
    fields = load_yaml_file(PRESET_DIR / "modes/vectorize/tabs/generation.yml")["fields"]
    models = next(f for f in fields if f.get("label") == "Models")
    return next(f for f in models["children"] if f.get("name") == "model")


def test_pipe_order_and_wiring(template):
    pipes = _process(template)
    assert [p["name"] for p in pipes] == [
        "media_loader", "param_emitter", "model_loader/deepseek_ocr", "generator/deepseek_ocr",
    ]
    assert _pipe(pipes, "media_loader")["config"]["media"] == [{"type": "image", "path": "/storage/uploads/chart.png"}]
    assert _pipe(pipes, "model_loader")["config"]["model"]["file_path"] == MODEL
    inputs = {i["name"]: (i["provider"], i["output_var"]) for i in _pipe(pipes, "generator")["input"]}
    assert inputs == {"model": ("model_loader", "model"), "image": ("media_loader", "image")}


def test_photo_samples_at_the_photo_temperature(template):
    config = _pipe(_process(template, {"image_kind": "photo", "seed": 42}), "generator")["config"]
    assert float(config["temperature"]) == pytest.approx(0.6)
    assert int(config["seed"]) == 42
    tuned = _pipe(_process(template, {"image_kind": "photo", "photo_temperature": 0.75, "top_p": 0.9}), "generator")
    assert float(tuned["config"]["temperature"]) == pytest.approx(0.75)
    assert float(tuned["config"]["top_p"]) == pytest.approx(0.9)
    greedy = _pipe(_process(template, {"image_kind": "diagram", "photo_temperature": 0.75}), "generator")
    assert float(greedy["config"]["temperature"]) == 0.0


def test_param_emitter_records_the_sampling(template):
    parameters = dict((k, v) for k, v in _pipe(_process(template, {"image_kind": "photo"}), "param_emitter")["config"]["parameters"])
    assert parameters["model"] == MODEL
    assert parameters["image_kind"] == "photo"
    assert float(parameters["temperature"]) == pytest.approx(0.6)


def test_the_rendered_pipeline_validates(template):
    engine = GenerationEngine(
        gpu=Mock(), pipe_catalog=Mock(get_pipe=Mock(side_effect=PIPE_CLASSES.get)),
        settings=Mock(), system_monitor=Mock(), memory_advisor=Mock(), llm_service=Mock(), models=Mock(),
    )
    engine.validate_pipeline(_process(template, {"image_kind": "photo"}))


def test_the_token_budget_matches_the_generator():
    fields = load_yaml_file(PRESET_DIR / "modes/vectorize/tabs/generation.yml")["fields"]
    drawing = next(f for f in fields if f.get("label") == "Drawing")
    row = next(f for f in drawing["children"] if f.get("type") == "row")
    budget = next(f for f in row["children"] if f.get("name") == "max_new_tokens")
    assert budget["default"] == generator_main.DEFAULT_MAX_NEW_TOKENS
    assert budget["configuration"] == {"min": generator_main.MIN_NEW_TOKENS, "max": generator_main.MAX_NEW_TOKENS}


def test_the_model_picker_lists_only_the_family_the_loader_accepts():
    assert _model_field()["configuration"]["families"] == [loader_main.FAMILY]
