from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from src.platform.runtime.model_headers.signatures import DEEPSEEK_OCR_SIGNATURE_KEYS, family_from_keys
from src.platform.runtime.native.arch.deepseek_ocr.ar_loop import GenerationParams, generate
from src.platform.runtime.native.arch.deepseek_ocr.lm import MoE
from src.platform.runtime.native.arch.deepseek_ocr.model import DeepseekOcrModel
from src.platform.runtime.native.detect import arch_registry
from src.platform.runtime.native.detect.unet_detect import detect_unet_config
from src.platform.runtime.native.engine import NativeEngineLoader
from src.platform.runtime.native.errors import NativeEngineUnsupportedError
from src.platform.runtime.native.kernels import disable_weight_init
from tests.fixtures.family_shape_fixtures import DEEPSEEK_OCR_SHAPES


def _meta(shapes):
    return {key: torch.empty(shape, device="meta") for key, shape in shapes.items()}


def _random(shapes, seed=0):
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for key, shape in shapes.items():
        if "norm" in key.rsplit(".", 2)[-2] or key.endswith(("neck.1.weight", "neck.3.weight")):
            state[key] = 1.0 + 0.1 * torch.randn(shape, generator=generator)
        else:
            state[key] = 0.2 * torch.randn(shape, generator=generator)
    return state


def test_native_detection_reads_the_fixture_as_deepseek_ocr():
    config = detect_unet_config(_meta(DEEPSEEK_OCR_SHAPES))
    assert config["image_model"] == "deepseek_ocr"
    assert config["lm"]["num_attention_heads"] == 2
    assert config["lm"]["num_experts_per_tok"] == 6
    assert config["sam"]["global_attn_indexes"] == (1, 3)
    spec = arch_registry.match(config)
    assert (spec.family, spec.variant) == ("deepseek_ocr", "deepseek_ocr_3b")
    assert spec.resolve_model_class() is DeepseekOcrModel


def test_the_fixture_mirrors_the_module_key_for_key():
    config = detect_unet_config(_meta(DEEPSEEK_OCR_SHAPES))
    with torch.device("meta"):
        model = DeepseekOcrModel.from_config(config, disable_weight_init)
    assert {key: tuple(value.shape) for key, value in model.state_dict().items()} == DEEPSEEK_OCR_SHAPES


@pytest.mark.parametrize("missing", DEEPSEEK_OCR_SIGNATURE_KEYS)
def test_header_detection_needs_every_signature_key(missing):
    shapes = {key: shape for key, shape in DEEPSEEK_OCR_SHAPES.items() if key != missing}
    match = family_from_keys(set(shapes), shapes.get)
    assert match is None or match.family != "deepseek_ocr"


@pytest.mark.parametrize("missing", DEEPSEEK_OCR_SIGNATURE_KEYS)
def test_the_engine_detector_needs_every_signature_key(missing):
    shapes = {key: shape for key, shape in DEEPSEEK_OCR_SHAPES.items() if key != missing}
    config = detect_unet_config(_meta(shapes))
    assert config is None or config.get("image_model") != "deepseek_ocr"


@pytest.mark.parametrize("missing", ["model.vision_model.transformer.", "model.sam_model.pos_embed", "model.layers.0.self_attn."])
def test_a_partial_checkpoint_is_refused_by_the_engine_detector(missing):
    shapes = {key: shape for key, shape in DEEPSEEK_OCR_SHAPES.items() if not key.startswith(missing)}
    with pytest.raises(NativeEngineUnsupportedError, match="DeepSeek-OCR"):
        detect_unet_config(_meta(shapes))


def test_the_engine_loads_and_runs_a_deepseek_ocr_file(tmp_path):
    path = tmp_path / "tiny_deepseek_ocr.safetensors"
    state = _random(DEEPSEEK_OCR_SHAPES)
    save_file(state, str(path))
    loaded = NativeEngineLoader(device="cpu").load(path, "diffusion_model")
    assert loaded.spec.family == "deepseek_ocr"
    module = loaded.module
    assert isinstance(module, DeepseekOcrModel)
    assert module.cfg.image_size == 2048
    moe = [layer.mlp for layer in module.model.layers if isinstance(layer.mlp, MoE)]
    assert moe and all(layer.stacks is None for layer in moe)
    module.to(torch.float32)
    torch.testing.assert_close(module.lm_head.weight, state["lm_head.weight"])
    result = generate(module, [0, 7, 9], None, GenerationParams(max_new_tokens=4, stop_ids=()))
    assert len(result.token_ids) == 4
    assert all(layer.packed() == layer._plain_experts() for layer in moe)
