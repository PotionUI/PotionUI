from __future__ import annotations

import pytest
import torch

from src.platform.runtime.native.arch.deepseek_ocr.load import DEEPSEEK_OCR_SPEC, build_from_state_dict, read_hf_config
from src.platform.runtime.native.errors import NativeEngineLoadIntegrityError

from ._tiny import TINY_HF_CONFIG, stack_tensors, tiny_model, tiny_state_dict, unique_storage_bytes


def test_exact_state_dict_loads_and_recomputes_rope():
    model = build_from_state_dict(tiny_state_dict(), TINY_HF_CONFIG)
    assert model.model.inv_freq.device.type == "cpu"
    expected = tiny_model()
    torch.testing.assert_close(model.model.inv_freq, expected.model.inv_freq)
    for name, tensor in model.state_dict().items():
        assert tensor.device.type != "meta", name


def test_loaded_model_matches_the_source_weights():
    source = tiny_model(seed=3)
    model = build_from_state_dict({k: v.clone() for k, v in source.state_dict().items()}, TINY_HF_CONFIG, image_size=64)
    pixels = torch.randn(1, 3, 64, 64)
    torch.testing.assert_close(model.encode_image(pixels), source.encode_image(pixels))


def test_reference_position_ids_buffer_is_tolerated():
    state_dict = tiny_state_dict()
    state_dict["model.vision_model.embeddings.position_ids"] = torch.arange(5)[None]
    build_from_state_dict(state_dict, TINY_HF_CONFIG)


def test_missing_weight_is_refused():
    state_dict = tiny_state_dict()
    del state_dict["model.layers.1.mlp.experts.3.up_proj.weight"]
    with pytest.raises(NativeEngineLoadIntegrityError) as caught:
        build_from_state_dict(state_dict, TINY_HF_CONFIG)
    assert caught.value.missing == ["model.layers.1.mlp.experts.3.up_proj.weight"]
    assert caught.value.unexpected == []


@pytest.mark.parametrize("key", [
    "model.sam_model.blocks.0.attn.rel_pos_t",
    "model.vision_model.post_layernorm.weight",
    "model.layers.1.mlp.gate.e_score_correction_bias",
    "lm_head.bias",
])
def test_unexpected_weight_is_refused(key):
    state_dict = tiny_state_dict()
    state_dict[key] = torch.zeros(4)
    with pytest.raises(NativeEngineLoadIntegrityError) as caught:
        build_from_state_dict(state_dict, TINY_HF_CONFIG)
    assert caught.value.unexpected == [key]


def test_spec_allowlists_the_position_ids_buffer_and_the_shared_sidecars():
    assert DEEPSEEK_OCR_SPEC.expected_missing_keys == set()
    assert DEEPSEEK_OCR_SPEC.key_is_expected_unexpected("model.vision_model.embeddings.position_ids")
    assert DEEPSEEK_OCR_SPEC.key_is_expected_unexpected("model_sampling.sigmas")
    assert not DEEPSEEK_OCR_SPEC.key_is_expected_unexpected("model.sam_model.pos_embed")
    assert DEEPSEEK_OCR_SPEC.resolve_model_class().__name__ == "DeepseekOcrModel"


def test_dtype_conversion_happens_before_assignment():
    model = build_from_state_dict(tiny_state_dict(), TINY_HF_CONFIG, dtype=torch.bfloat16)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}


def test_hf_config_is_read_beside_the_weights(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"")
    assert read_hf_config(weights) is None
    (tmp_path / "config.json").write_text(
        '{"model_type": "deepseek_vl_v2", "language_config": {"num_attention_heads": 10}}', encoding="utf-8",
    )
    assert read_hf_config(weights)["language_config"]["num_attention_heads"] == 10
    assert read_hf_config(tmp_path)["language_config"]["num_attention_heads"] == 10


def test_loader_stacks_a_copy_of_the_callers_experts_and_aliases_the_parameters():
    from src.platform.runtime.native.arch.deepseek_ocr.lm import MoE

    state_dict = tiny_state_dict()
    original = {key: value.data_ptr() for key, value in state_dict.items()}
    model = build_from_state_dict(state_dict, TINY_HF_CONFIG)
    assert {key: value.data_ptr() for key, value in state_dict.items()} == original
    moe_layers = [layer.mlp for layer in model.model.layers if isinstance(layer.mlp, MoE)]
    assert moe_layers
    for mlp in moe_layers:
        assert mlp.packed()
        for index, expert in enumerate(mlp.experts):
            assert expert.down_proj.weight.data_ptr() == mlp.stacks[2][index].data_ptr()
    real = sum(p.numel() * p.element_size() for p in model.parameters())
    assert unique_storage_bytes(model, stack_tensors(model)) == real


def test_consuming_load_replaces_expert_entries_with_stack_views():
    state_dict = tiny_state_dict()
    key = "model.layers.2.mlp.experts.4.gate_proj.weight"
    expected = state_dict[key].clone()
    model = build_from_state_dict(state_dict, TINY_HF_CONFIG, consume=True)
    assert state_dict[key].data_ptr() == model.model.layers[2].mlp.stacks[0][4].data_ptr()
    assert torch.equal(model.model.layers[2].mlp.experts[4].gate_proj.weight, expected)


def test_engine_style_load_keeps_no_second_copy_of_the_experts():
    from src.platform.runtime.native.arch.deepseek_ocr.config import DEEPSEEK_OCR
    from src.platform.runtime.native.arch.deepseek_ocr.detect import detect_deepseek_ocr_config
    from src.platform.runtime.native.arch.deepseek_ocr.model import DeepseekOcrModel
    from src.platform.runtime.native.base import load_into_module
    from src.platform.runtime.native.kernels import disable_weight_init

    state_dict = tiny_state_dict()
    config = detect_deepseek_ocr_config({k: tuple(v.shape) for k, v in state_dict.items()}, TINY_HF_CONFIG)
    assert config["arch_type"] == DEEPSEEK_OCR
    with torch.device("meta"):
        model = DeepseekOcrModel.from_config(config, disable_weight_init)
    load_into_module(model, state_dict, DEEPSEEK_OCR_SPEC)
    caller_bytes = sum(v.untyped_storage().nbytes() for v in state_dict.values())
    assert not stack_tensors(model)
    assert unique_storage_bytes(model, tuple(state_dict.values())) == caller_bytes


def test_foreign_config_json_is_ignored(tmp_path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"")
    (tmp_path / "config.json").write_text(
        '{"model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_attention_heads": 32}', encoding="utf-8",
    )
    assert read_hf_config(weights) is None
    (tmp_path / "config.json").write_text("{not json", encoding="utf-8")
    assert read_hf_config(weights) is None
