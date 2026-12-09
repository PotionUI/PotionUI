from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from src.pipelines.contracts import IOType, PipeInput
from src.pipelines.catalog import PipeCatalog
from src.pipelines.outputs import ModelsGenerationOutput
from src.pipelines.pipes.model_loader.deepseek_ocr.main import ModelLoaderDeepseekOcrPipe, placement_budget
from src.platform.runtime.native.arch.deepseek_ocr.tokenizer import DeepseekOcrTokenizer
from tests.fixtures.family_shape_fixtures import DEEPSEEK_OCR_SHAPES


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("deepseek_ocr") / "unlimited_svg_tiny.safetensors"
    generator = torch.Generator().manual_seed(0)
    save_file({key: 0.1 * torch.randn(shape, generator=generator) for key, shape in DEEPSEEK_OCR_SHAPES.items()}, str(path))
    return path


class _Models:
    def __init__(self):
        self.held = {}

    def acquire(self, key, fingerprint, loader, estimated_vram_gb=None):
        if key not in self.held:
            self.held[key] = loader()
        return self.held[key]


class _Gpu:
    def __init__(self, budget, cap):
        self.budget = budget
        self.cap = cap
        self.hints = []

    def get_vram_budget(self, max_vram_gb=None, safety_margin=0.85, reclaimable_gb=0.0):
        self.hints.append(max_vram_gb)
        return self.budget

    def get_configured_vram_cap(self, max_vram_gb=None):
        return self.cap


def _load(path, models=None, gpu=None, **config):
    models = models if models is not None else _Models()
    outputs = []
    pipe = ModelLoaderDeepseekOcrPipe(
        {"model": {"file_path": str(path), "name": "Unlimited-SVG"}, "device": "cpu", **config},
    )
    inputs = {"MODELS": models}
    if gpu is not None:
        inputs["GPU"] = gpu
    result = pipe.process(PipeInput(input=inputs), outputs.append)
    return result.output["model"], outputs


def test_catalog_discovers_the_loader_and_generator():
    catalog = PipeCatalog("src/pipelines/pipes", "pipes/custom")
    loader = catalog.get_pipe("model_loader/deepseek_ocr")
    generator = catalog.get_pipe("generator/deepseek_ocr")
    assert loader.__name__ == "ModelLoaderDeepseekOcrPipe" and loader.name == "model_loader"
    assert generator.__name__ == "GeneratorDeepseekOcrPipe" and generator.name == "generator"


def test_declares_a_model_output():
    outputs = {spec.name: spec for spec in ModelLoaderDeepseekOcrPipe.outputs()}
    assert outputs["model"].io_type == IOType.MODEL
    config = {spec.name: spec for spec in ModelLoaderDeepseekOcrPipe.configuration()}
    assert config["model"].required


def test_loads_a_bundle_with_the_vendored_tokenizer(checkpoint):
    models = _Models()
    bundle, outputs = _load(checkpoint, models)
    assert bundle.spec.family == "deepseek_ocr"
    assert isinstance(bundle.tokenizer, DeepseekOcrTokenizer)
    assert bundle.model.module.cfg.lm.num_hidden_layers == 3
    assert bundle.cache_key == f"native/dit/{checkpoint}"
    described = [o for o in outputs if isinstance(o, ModelsGenerationOutput)]
    assert described and described[0].models[0].type == "deepseek_ocr"
    assert described[0].models[0].name == "Unlimited-SVG"
    again, _ = _load(checkpoint, models)
    assert again.model is bundle.model
    del models
    assert bundle.model is None


def test_refuses_another_family(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.platform.runtime.native.engine import NativeEngineLoader

    path = tmp_path / "other.safetensors"
    path.write_bytes(b"")
    fake = SimpleNamespace(spec=SimpleNamespace(family="yue2", variant="yue2_3b"), module=object())
    monkeypatch.setattr(NativeEngineLoader, "load", lambda self, *args, **kwargs: fake)
    with pytest.raises(ValueError, match="is yue2/yue2_3b, not a DeepSeek-OCR checkpoint"):
        _load(path)


def test_the_loader_turns_off_load_time_fp8(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.platform.runtime.native.engine import NativeEngineLoader

    seen = {}
    path = tmp_path / "x.safetensors"
    path.write_bytes(b"")

    def load(self, *args, **kwargs):
        seen["fp8"] = self.fp8_quantize
        seen["vram_gb"] = self.vram_gb
        return SimpleNamespace(spec=SimpleNamespace(family="deepseek_ocr", variant="deepseek_ocr_3b"), tokenizer=object())

    monkeypatch.setattr(NativeEngineLoader, "load", load)
    _load(path)
    assert seen == {"fp8": "off", "vram_gb": None}


def test_the_loader_builds_standard_ops_where_a_vram_budget_would_cast_on_forward(tmp_path):
    from src.platform.runtime.native.engine import NativeEngineLoader
    from src.platform.runtime.native.kernels.casting import manual_cast

    path = tmp_path / "unlimited_svg_tiny_bf16.safetensors"
    generator = torch.Generator().manual_seed(0)
    save_file(
        {key: (0.1 * torch.randn(shape, generator=generator)).to(torch.bfloat16) for key, shape in DEEPSEEK_OCR_SHAPES.items()},
        str(path),
    )
    budgeted = NativeEngineLoader(device="cpu", vram_gb=0.01, fp8_quantize="off").load(path, "diffusion_model")
    assert isinstance(budgeted.module.lm_head, manual_cast.Linear)
    models = _Models()
    bundle, _ = _load(path, models)
    assert not isinstance(bundle.model.module.lm_head, manual_cast.Linear)


def _spy_loader(monkeypatch):
    from types import SimpleNamespace

    from src.platform.runtime.native.engine import NativeEngineLoader

    seen = {}

    def load(self, *args, **kwargs):
        seen["vram_gb"] = self.vram_gb
        return SimpleNamespace(spec=SimpleNamespace(family="deepseek_ocr", variant="deepseek_ocr_3b"), tokenizer=object())

    monkeypatch.setattr(NativeEngineLoader, "load", load)
    return seen


def test_a_budget_the_file_fits_builds_standard_ops_and_the_cap_reaches_the_bundle(tmp_path, monkeypatch):
    seen = _spy_loader(monkeypatch)
    path = tmp_path / "x.safetensors"
    path.write_bytes(b"0" * 1024)
    gpu = _Gpu(budget=20.0, cap=12.0)

    bundle, _ = _load(path, gpu=gpu, vram_limit_gb=12.0)

    assert seen["vram_gb"] is None
    assert gpu.hints == [12.0]
    assert bundle.vram_cap_gb == 12.0


def test_a_budget_the_file_does_not_fit_goes_to_placement(tmp_path, monkeypatch):
    seen = _spy_loader(monkeypatch)
    path = tmp_path / "x.safetensors"
    path.write_bytes(b"0" * (2 * 1024 * 1024))

    _load(path, gpu=_Gpu(budget=0.001, cap=None))

    assert seen["vram_gb"] == 0.001


def test_the_limit_alone_is_the_cap_without_a_gpu_service(tmp_path, monkeypatch):
    _spy_loader(monkeypatch)
    path = tmp_path / "x.safetensors"
    path.write_bytes(b"")

    bundle, _ = _load(path, vram_limit_gb=6.0)

    assert bundle.vram_cap_gb == 6.0


def test_declares_the_vram_limit_and_the_gpu_service():
    config = {spec.name for spec in ModelLoaderDeepseekOcrPipe.configuration()}
    inputs = {spec.name for spec in ModelLoaderDeepseekOcrPipe.inputs()}
    assert "vram_limit_gb" in config
    assert "GPU" in inputs


def test_refuses_a_missing_path():
    pipe = ModelLoaderDeepseekOcrPipe({"model": {}, "device": "cpu"})
    with pytest.raises(ValueError):
        pipe.process(PipeInput(input={}), lambda output: None)


@pytest.mark.parametrize("budget,weights_gb,expected", [
    (None, 6.0, None),
    (8.0, 6.0, None),
    (4.0, 6.0, 4.0),
    (4.0, None, 4.0),
    (None, None, None),
])
def test_placement_budget_passes_the_budget_through_when_the_weights_do_not_fit_or_are_unknown(
    budget, weights_gb, expected,
):
    assert placement_budget(budget, weights_gb) == expected
