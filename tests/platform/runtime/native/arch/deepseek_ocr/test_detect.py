from __future__ import annotations

import pytest

from src.platform.runtime.native.arch.deepseek_ocr.config import DEEPSEEK_OCR, DeepseekOcrConfig
from src.platform.runtime.native.arch.deepseek_ocr.detect import (
    SIGNATURE_KEYS,
    detect_deepseek_ocr_config,
    is_deepseek_ocr_checkpoint,
    is_deepseek_ocr_hf_config,
)

from ._tiny import TINY_HF_CONFIG, tiny_config, tiny_state_dict


@pytest.fixture(scope="module")
def shapes() -> dict[str, tuple[int, ...]]:
    return {key: tuple(value.shape) for key, value in tiny_state_dict().items()}


def test_signature_keys_identify_the_checkpoint(shapes):
    assert is_deepseek_ocr_checkpoint(shapes)
    for key in SIGNATURE_KEYS:
        assert not is_deepseek_ocr_checkpoint(k for k in shapes if k != key)


def test_unrelated_key_space_is_not_detected():
    assert not is_deepseek_ocr_checkpoint(["model.layers.0.self_attn.q_proj.weight", "lm_head.weight"])
    with pytest.raises(ValueError, match="not a DeepSeek-OCR checkpoint"):
        detect_deepseek_ocr_config({"lm_head.weight": (8, 8)})


def test_detection_recovers_the_tiny_config(shapes):
    detected = detect_deepseek_ocr_config(shapes, TINY_HF_CONFIG)
    assert detected["arch_type"] == DEEPSEEK_OCR
    expected = tiny_config()
    built = DeepseekOcrConfig.from_detect_config({**detected, "image_size": expected.image_size})
    assert built.sam == expected.sam
    assert built.clip == expected.clip
    assert built.lm == expected.lm
    assert built.projector_input == expected.projector_input


def test_detection_reads_window_and_global_blocks_from_rel_pos_lengths(shapes):
    sam = detect_deepseek_ocr_config(shapes, TINY_HF_CONFIG)["sam"]
    assert sam["global_attn_indexes"] == (1, 3)
    assert sam["window_size"] == 3
    assert sam["heads"] == 2
    assert sam["image_size"] == 32


def test_detection_counts_dense_and_moe_layers(shapes):
    lm = detect_deepseek_ocr_config(shapes, TINY_HF_CONFIG)["lm"]
    assert lm["first_k_dense_replace"] == 1
    assert lm["n_routed_experts"] == 6
    assert lm["n_shared_experts"] == 1
    assert lm["num_experts_per_tok"] == 2
    assert lm["num_attention_heads"] == 4
    assert lm["num_key_value_heads"] == 4


def test_detection_defaults_without_a_config_use_128_wide_heads():
    shapes = {key: tuple(value.shape) for key, value in tiny_state_dict().items()}
    shapes["model.layers.0.self_attn.q_proj.weight"] = (1280, 64)
    shapes["model.layers.0.self_attn.k_proj.weight"] = (1280, 64)
    lm = detect_deepseek_ocr_config(shapes)["lm"]
    assert lm["num_attention_heads"] == 10
    assert lm["num_key_value_heads"] == 10
    assert lm["num_experts_per_tok"] == 6


@pytest.mark.parametrize("override, message", [
    ({"use_mla": True}, "use_mla"),
    ({"topk_method": "noaux_tc"}, "greedy"),
    ({"scoring_func": "sigmoid"}, "softmax"),
    ({"rope_scaling": {"type": "yarn", "factor": 4}}, "RoPE scaling"),
])
def test_unsupported_language_configs_are_refused(shapes, override, message):
    with pytest.raises(ValueError, match=message):
        detect_deepseek_ocr_config(shapes, {**TINY_HF_CONFIG, "language_config": {**TINY_HF_CONFIG["language_config"], **override}})


def test_dense_layer_after_a_moe_layer_is_refused(shapes):
    broken = dict(shapes)
    broken["model.layers.2.mlp.gate_proj.weight"] = broken.pop("model.layers.2.mlp.gate.weight")
    with pytest.raises(ValueError, match="dense LM layers"):
        detect_deepseek_ocr_config(broken, TINY_HF_CONFIG)


@pytest.mark.parametrize("missing", [
    "model.sam_model.pos_embed",
    "model.sam_model.blocks.0.attn.rel_pos_h",
    "model.sam_model.neck.",
    "model.vision_model.embeddings.position_embedding.weight",
    "model.layers.0.self_attn.q_proj.weight",
])
def test_a_checkpoint_missing_a_tensor_is_refused_as_a_value_error(shapes, missing):
    partial = {key: shape for key, shape in shapes.items() if not key.startswith(missing)}
    with pytest.raises(ValueError, match="DeepSeek-OCR"):
        detect_deepseek_ocr_config(partial, TINY_HF_CONFIG)


@pytest.mark.parametrize("override", [
    {"num_attention_heads": None},
    {"num_experts_per_tok": None},
    {"moe_layer_freq": 0},
    {"max_position_embeddings": float("inf")},
])
def test_a_config_with_an_unusable_value_is_refused_as_a_value_error(shapes, override):
    config = {**TINY_HF_CONFIG, "language_config": {**TINY_HF_CONFIG["language_config"], **override}}
    with pytest.raises(ValueError):
        detect_deepseek_ocr_config(shapes, config)


def test_config_validation_ties_the_projector_to_both_encoders():
    cfg = tiny_config()
    with pytest.raises(ValueError, match="projector input"):
        DeepseekOcrConfig(sam=cfg.sam, clip=cfg.clip, lm=cfg.lm, projector_input=128, image_size=64)
    with pytest.raises(ValueError, match="encoder stride"):
        cfg.with_image_size(72)
    assert cfg.query_grid == 4
    assert cfg.image_token_count == 21
    assert tiny_config(image_size=2048).with_image_size(2048).query_grid == 128


def test_unlimited_svg_geometry():
    cfg = DeepseekOcrConfig()
    assert cfg.query_grid == 32
    assert cfg.image_token_count == 1057
    assert cfg.lm.head_dim == 128
    assert cfg.lm.kv_cache_bytes(1) == 61440


@pytest.mark.parametrize("foreign", [
    {"language_config": {"num_attention_heads": 8}},
    {"model_type": "llama", "num_attention_heads": 8, "language_config": {"num_attention_heads": 8}},
    {"model_type": "deepseek_vl_v2", "num_attention_heads": 8},
    {"architectures": ["LlamaForCausalLM"], "language_config": {"num_attention_heads": 8}},
])
def test_foreign_configs_are_ignored(shapes, foreign):
    wide = dict(shapes)
    wide["model.layers.0.self_attn.q_proj.weight"] = (1280, 64)
    wide["model.layers.0.self_attn.k_proj.weight"] = (1280, 64)
    assert not is_deepseek_ocr_hf_config(foreign)
    lm = detect_deepseek_ocr_config(wide, foreign)["lm"]
    assert lm == detect_deepseek_ocr_config(wide)["lm"]
    assert lm["num_attention_heads"] == 10


def test_a_config_is_recognised_by_its_architecture(shapes):
    config = {"architectures": ["UnlimitedSVGForCausalLM"], "language_config": {"num_attention_heads": 4}}
    assert is_deepseek_ocr_hf_config(config)
    assert detect_deepseek_ocr_config(shapes, config)["lm"]["num_attention_heads"] == 4


@pytest.mark.parametrize("override, message", [
    ({"num_attention_heads": 5}, "multiple of 5 heads"),
    ({"num_attention_heads": 64}, "head width of 1 does not fit"),
    ({"hidden_size": 128}, "hidden_size=128"),
    ({"num_key_value_heads": 2}, "num_key_value_heads=2"),
    ({"n_routed_experts": 64}, "n_routed_experts=64"),
])
def test_configs_contradicting_the_weights_are_refused(shapes, override, message):
    config = {**TINY_HF_CONFIG, "language_config": {**TINY_HF_CONFIG["language_config"], **override}}
    with pytest.raises(ValueError, match=message):
        detect_deepseek_ocr_config(shapes, config)
