from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from src.pipelines.contracts import PipeInput
from src.pipelines.pipes.generator.ideogram4 import engine as engine_module
from src.pipelines.pipes.generator.ideogram4.main import GeneratorIdeogram4Pipe, finish_edit
from src.pipelines.pipes.generator.ideogram4.references import (
    plan_references,
    resolve_output_size,
    snap_reference_size,
)
from src.platform.runtime.native.arch.ideogram4.latents import LATENT_SCALE, LATENT_SHIFT
from src.platform.runtime.native.errors import NativeEngineUnsupportedError

FLOW = "src.pipelines.pipes._shared.generation.flow_generator_pipe"
MAIN = "src.pipelines.pipes.generator.ideogram4.main"
_ORACLE = Path(__file__).parents[4] / "platform" / "runtime" / "native" / "arch" / "fixtures" / "ideogram46_reference.py"


@dataclass(frozen=True)
class _FakeSpec:
    family: str = "ideogram4"
    variant: str = "ideogram46"
    latent_format: dict = field(default_factory=lambda: {"latent_channels": 32})
    sampling_settings: dict = field(default_factory=lambda: {"guidance": "none"})


class _FakeGenerator:
    instances: list["_FakeGenerator"] = []
    variant = "ideogram46"
    family = "ideogram4"

    def __init__(self, dit, te, vae, device_plan=None, **_):
        self.dit = dit
        self.spec = _FakeSpec(family=_FakeGenerator.family, variant=_FakeGenerator.variant)
        self.sample_calls = []
        self.encoded = []
        _FakeGenerator.instances.append(self)

    def snap_resolution(self, width, height):
        return (width // 16 * 16, height // 16 * 16)

    def latent_shape_for(self, width, height, batch=1):
        return (batch, 128, height // 16, width // 16)

    def encode_image(self, image, **_):
        height, width = image.shape[:2]
        self.encoded.append((width, height))
        return torch.ones(1, 128, height // 16, width // 16)

    def sample(self, conditioning, latents_shape, **kw):
        self.sample_calls.append({"conditioning": conditioning, "latents_shape": latents_shape, **kw})
        return torch.zeros(latents_shape)

    def decode(self, latent, **_):
        return np.full((1, latent.shape[-2] * 16, latent.shape[-1] * 16, 3), 40, dtype=np.uint8)


def _input(quantity=1, images=()):
    cond = SimpleNamespace(embeds={"context": torch.ones(1, 4, 8)}, n_embeds={})
    bundle = SimpleNamespace(dit=SimpleNamespace(estimated_vram_gb=10.0), te_encoder=object(), vae=object())
    return PipeInput(input={
        "model": bundle, "conditioning": [cond] * quantity, "seed": list(range(11, 11 + quantity)),
        "reference_images": list(images),
    })


def _pipe(**over):
    config = GeneratorIdeogram4Pipe.get_default_config()
    config.update(over)
    return GeneratorIdeogram4Pipe(config=config)


@pytest.fixture(autouse=True)
def _patched():
    _FakeGenerator.instances.clear()
    _FakeGenerator.variant = "ideogram46"
    _FakeGenerator.family = "ideogram4"
    with patch(f"{FLOW}.make_device_plan", lambda **_: None), patch(f"{MAIN}.Ideogram4NativeGenerator", _FakeGenerator):
        yield


def _calls():
    return _FakeGenerator.instances[-1].sample_calls


def test_text_to_image_runs_twelve_euler_steps_on_the_logit_normal_schedule_without_guidance():
    outputs = []
    _pipe(guidance=4.0, sampler="res_multistep").process(_input(), outputs.append)
    call = _calls()[-1]
    assert call["steps"] == 12
    assert call["sampler"] == "euler"
    assert call["cfg_scale"] == 1.0
    assert call["step_cache_options"] is None
    assert call["schedule_settings"] == {
        "schedule": "ideogram_logit_normal", "schedule_options": {"mu": 1.25, "std": 2.25, "alpha": 0.25},
    }
    assert call["latents_shape"] == (1, 128, 64, 64)
    assert call["conditioning"].uncond is None
    assert "ref_latents" not in call["conditioning"].cond


def test_edit_encodes_snapped_references_once_and_matches_image_one():
    images = [Image.new("RGB", (1000, 700), "red"), Image.new("RGB", (600, 600), "blue")]
    result = _pipe(mode="edit", resolution="auto", quantity=2).process(_input(quantity=2, images=images), lambda o: None)
    generator = _FakeGenerator.instances[-1]
    assert generator.encoded == [(992, 672), (576, 576)]
    assert generator.sample_calls[0]["latents_shape"] == (1, 128, 42, 62)
    latents = generator.sample_calls[0]["conditioning"].cond["ref_latents"]
    assert [tuple(z.shape) for z in latents] == [(1, 128, 42, 62), (1, 128, 36, 36)]
    images_out = result.output["image"]
    assert len(images_out) == 2 and all(image.size == (1000, 700) for image in images_out)


def test_an_explicit_resolution_wins_over_image_one_and_skips_the_resize():
    _pipe(mode="edit", resolution="1536x1024").process(_input(images=[Image.new("RGB", (800, 600))]), lambda o: None)
    assert _calls()[-1]["latents_shape"] == (1, 128, 64, 96)


def test_an_ideogram_40_file_is_refused_by_name():
    _FakeGenerator.variant = "ideogram4_uncond"
    with pytest.raises(NativeEngineUnsupportedError, match="Ideogram 4.0 \\(ideogram4_uncond\\)"):
        _pipe().build_context(_input())


def test_another_family_is_refused():
    _FakeGenerator.family = "moss_image"
    with pytest.raises(NativeEngineUnsupportedError, match="Ideogram 4.6 DiT"):
        _pipe().build_context(_input())


def test_edit_without_images_and_bad_sizes_are_refused():
    with pytest.raises(ValueError, match="reference image"):
        _pipe(mode="edit").build_context(_input())
    with pytest.raises(ValueError, match="6:1"):
        _pipe(resolution="2048x256").build_context(_input())
    with pytest.raises(ValueError, match="multiple of 16"):
        _pipe(resolution="1000x1000").build_context(_input())


@pytest.mark.parametrize("size,snapped", [((1000, 700), (992, 672)), ((8000, 8000), (4096, 4096)), ((40, 1000), (32, 992))])
def test_references_snap_like_ideograms_pipeline(size, snapped):
    assert snap_reference_size(*size) == snapped


def test_the_reference_token_budget_and_size_limits_are_enforced():
    assert plan_references([Image.new("RGB", (1024, 1024))] * 10) == [(1024, 1024)] * 10
    with pytest.raises(ValueError, match="20480"):
        plan_references([Image.new("RGB", (4096, 2048))] * 3)
    with pytest.raises(ValueError, match="Image 1"):
        plan_references([Image.new("RGB", (100, 900))])
    with pytest.raises(ValueError, match="at most 10"):
        plan_references([Image.new("RGB", (256, 256))] * 11)


def test_auto_resolution_without_images_falls_back_to_1024():
    assert resolve_output_size("auto", []) == ((1024, 1024), None)
    assert resolve_output_size("2048x768", [Image.new("RGB", (900, 900))]) == ((2048, 768), None)
    assert resolve_output_size("auto", [Image.new("RGB", (1000, 700))]) == ((992, 672), (1000, 700))


def test_snapback_restores_unchanged_pixels_only():
    reference = Image.new("RGB", (256, 256), (100, 120, 140))
    output = np.full((256, 256, 3), (104, 118, 141), dtype=np.uint8)
    output[100:160, 100:160] = (250, 10, 10)
    result = np.asarray(finish_edit(Image.fromarray(output), [reference], None, True))
    assert tuple(result[10, 10]) == (100, 120, 140)
    assert tuple(result[130, 130])[0] > 200
    untouched = finish_edit(Image.fromarray(output), [reference], None, False)
    assert tuple(np.asarray(untouched)[10, 10]) == (104, 118, 141)


def test_a_result_at_another_size_is_not_snapped_back():
    reference = Image.new("RGB", (300, 300), (0, 0, 0))
    output = Image.new("RGB", (256, 256), (255, 255, 255))
    assert np.asarray(finish_edit(output, [reference], None, True)).mean() == 255


def _oracle():
    spec = importlib.util.spec_from_file_location("ideogram46_reference_generator", str(_ORACLE))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_family_statistics_replace_the_vae_batch_norm_like_ideograms_encoder():
    generator = torch.Generator().manual_seed(0)
    raw = torch.randn(1, 32, 8, 12, generator=generator)
    vae_mean = torch.randn(128, generator=generator) * 0.1
    vae_std = torch.rand(128, generator=generator) + 1.5
    packed = F.pixel_unshuffle(raw, 2)
    batch_normed = (packed - vae_mean.view(1, -1, 1, 1)) / vae_std.view(1, -1, 1, 1)
    family = engine_module.vae_to_family(batch_normed, vae_mean, vae_std)
    shift = torch.tensor(LATENT_SHIFT)
    scale = torch.tensor(LATENT_SCALE)
    oracle = _oracle()
    expected_tokens, _ = oracle.encode_reference_latent(raw, shift, scale)
    from src.platform.runtime.native.arch.ideogram4.model import reference_tokens
    tokens, _ = reference_tokens(family)
    torch.testing.assert_close(tokens, expected_tokens, atol=1e-5, rtol=1e-5)
    back = engine_module.family_to_vae(family, vae_mean, vae_std)
    torch.testing.assert_close(back, batch_normed, atol=1e-5, rtol=1e-5)


def test_decoding_uses_ideograms_statistics():
    tokens = torch.randn(1, 6, 128, generator=torch.Generator().manual_seed(1))
    shift = torch.tensor(LATENT_SHIFT)
    scale = torch.tensor(LATENT_SCALE)
    raw = _oracle().decode_latent(tokens, 2, 3, shift, scale)
    from src.platform.runtime.native.arch.ideogram4.model import image_latent
    family = image_latent(tokens, 2, 3)
    unit_mean, unit_std = torch.zeros(128), torch.ones(128)
    torch.testing.assert_close(F.pixel_shuffle(engine_module.family_to_vae(family, unit_mean, unit_std), 2), raw,
                               atol=1e-5, rtol=1e-5)


def test_a_vae_without_batch_norm_is_refused():
    with pytest.raises(NativeEngineUnsupportedError, match="FLUX 2 VAE"):
        engine_module.vae_statistics(SimpleNamespace(bn=None))
