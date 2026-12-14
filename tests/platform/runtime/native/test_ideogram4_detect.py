from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.platform.runtime.model_headers.signatures import TRANSFORMER_EXTRACTABLE_FAMILIES, family_from_keys
from src.platform.runtime.native.arch.ideogram4.model import Ideogram4DiT, convert_ideogram4_state_dict
from src.platform.runtime.native.detect.registry import match_model_spec
from src.platform.runtime.native.detect.unet_detect import detect_unet_config
from src.platform.runtime.native.kernels import pick_operations

_FIXTURES = Path(__file__).parent / "arch" / "fixtures"
_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.int8, "U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn}
_V46_BF16 = "ideogram46_bf16.keys.txt"
_V4_INT8 = "ideogram4_int8_convrot.keys.txt"
_V4_FP8 = "ideogram4_fp8_scaled.keys.txt"
_V46_KEYS = {"ref_latent_proj.weight", "ref_latent_proj.bias", "reference_latent_indicator.weight"}
_SIDECARS = (".weight_scale", ".comfy_quant")

EXPECTED = {
    "image_model": "ideogram4", "hidden_size": 4608, "num_layers": 34, "num_attention_heads": 18,
    "attention_head_dim": 256, "intermediate_size": 12288, "adaln_dim": 512, "llm_features_dim": 53248,
    "in_channels": 128,
}


def _header(name):
    rows = {}
    for line in (_FIXTURES / name).read_text().splitlines():
        key, dtype, shape = line.split("\t")
        rows[key] = (dtype, tuple(int(d) for d in shape.split(",")) if shape else ())
    return rows


def _meta(rows):
    return {k: torch.empty(shape, dtype=_DTYPES[dtype], device="meta") for k, (dtype, shape) in rows.items()}


def _int8_46():
    rows = _header(_V4_INT8)
    full = _header(_V46_BF16)
    rows.update({key: full[key] for key in _V46_KEYS})
    return rows


def test_fixtures_are_the_real_headers():
    v46, v4_int8, v4_fp8 = _header(_V46_BF16), _header(_V4_INT8), _header(_V4_FP8)
    assert (len(v46), len(v4_int8), len(v4_fp8)) == (461, 866, 880)
    assert v46["ref_latent_proj.weight"] == ("BF16", (4608, 512))
    assert v46["reference_latent_indicator.weight"] == ("BF16", (2, 4608))
    assert v4_int8["layers.0.adaln_modulation.weight"] == ("I8", (18432, 512))
    assert set(v46) - _V46_KEYS == {k for k in v4_int8 if not k.endswith(_SIDECARS)}


@pytest.mark.parametrize("rows", [_header(_V46_BF16), _int8_46()], ids=["bf16", "int8"])
def test_ideogram_46_is_detected_with_its_reference_input(rows):
    config = detect_unet_config(_meta(rows))
    assert config == {**EXPECTED, "reference_input": True, "ref_channels": 512, "role": "cond"}
    spec = match_model_spec(config)
    assert (spec.family, spec.variant) == ("ideogram4", "ideogram46")
    assert spec.sampling_settings == {
        "prediction": "const", "guidance": "none", "default_steps": 12, "schedule": "ideogram_logit_normal",
    }
    assert spec.vae_target == "flux2_ae"
    assert spec.resolve_model_class() is Ideogram4DiT
    assert family_from_keys(set(rows), lambda key: rows[key][1]).variant == "ideogram46"


@pytest.mark.parametrize("model_type,variant", [("ideogram4_cond", "ideogram4"), ("ideogram4_uncond", "ideogram4_uncond")])
def test_ideogram_40_files_are_named_by_their_metadata(model_type, variant):
    config = detect_unet_config(_meta(_header(_V4_FP8)), {"model_type": model_type})
    assert config["reference_input"] is False and config["ref_channels"] is None
    assert match_model_spec(config).variant == variant
    rows = _header(_V4_INT8)
    assert family_from_keys(set(rows), lambda key: rows[key][1]).variant == "ideogram4"


def test_an_ideogram_40_int8_file_without_metadata_reads_as_the_conditional_model():
    assert match_model_spec(detect_unet_config(_meta(_header(_V4_INT8)))).variant == "ideogram4"


@pytest.mark.parametrize("rows", [_header(_V46_BF16), _int8_46()], ids=["bf16", "int8"])
def test_meta_module_keys_and_shapes_equal_the_checkpoint(rows):
    sd = _meta(rows)
    config = detect_unet_config(sd)
    converted = convert_ideogram4_state_dict(sd)
    with torch.device("meta"):
        module = Ideogram4DiT.from_config(config, pick_operations(torch.bfloat16, torch.bfloat16))
    expected = {k: tuple(v.shape) for k, v in module.state_dict().items()}
    weights = {k: tuple(v.shape) for k, v in converted.items() if not k.endswith(_SIDECARS)}
    assert weights == expected


def test_the_family_is_extractable_and_does_not_shadow_its_neighbours():
    assert "ideogram4" in TRANSFORMER_EXTRACTABLE_FAMILIES
    rows = _header(_V46_BF16)
    keys = set(rows)
    keys.discard("embed_image_indicator.weight")
    assert family_from_keys(keys, lambda key: rows[key][1]) is None
    moss = _header("moss_image_sft_bf16.keys.txt")
    assert detect_unet_config(_meta(moss))["image_model"] == "moss_image"
