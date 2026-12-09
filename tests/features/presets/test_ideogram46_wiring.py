from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from src.features.presets import PresetTemplateLoader
from src.features.presets.processor import PresetProcessor
from src.platform.templating.processor import TemplateProcessor

from ._bound_form import bound_form_data

PRESET = "marketplace/Ideogram-4.6"
LOADER = "model_loader/ideogram4"
GENERATOR = "generator/ideogram4"
ROOT = Path("content/presets/marketplace/Ideogram-4.6")


@pytest.fixture(scope="module")
def template():
    loader = PresetTemplateLoader(["content/presets"])
    loader.load_presets()
    found = next((p for p in loader.presets if PRESET in Path(p.path).as_posix()), None)
    if found is None:
        pytest.fail(f"{PRESET} preset not present")
    return found


def _process(template, mode: str, form_over: dict | None = None):
    processor = PresetProcessor(
        template_processor=TemplateProcessor(settings=Mock()), settings=Mock(), preset_template_loader=Mock(),
    )
    form_data = {
        "diffusion_model": "/models/ideogram_4.6_int8_convrot.safetensors",
        "text_encoder": "/models/qwen3vl_8b_int8_convrot.safetensors",
        "vae": "/models/flux2-vae.safetensors",
    }
    form_data.update(form_over or {})
    form_data = bound_form_data(template, mode, form_data)
    return processor.process(template, {"prompts": [], "mode": mode, "form_data": form_data})


def _edge(name, provider, output):
    return {"name": name, "provider": provider, "output_var": output, "enabled": True}


def _pipe(pipes, name):
    return next(p for p in pipes if p.get("id") == name or p["name"] == name)


def test_two_modes_on_the_ideogram_pipes_with_literal_json_prompts(template):
    assert list(template.modes.keys()) == ["txt2img", "edit"]
    assert template.vars["literal_json_prompts"] is True
    names = [p["name"] for p in _process(template, "txt2img")]
    assert LOADER in names and GENERATOR in names


def test_text_to_image_runs_twelve_steps_with_the_generate_template_and_no_negative(template):
    pipes = _process(template, "txt2img")
    generator = _pipe(pipes, GENERATOR)["config"]
    assert generator["steps"] == 12
    assert generator["resolution"] == "1024x1024"
    assert generator["mode"] == "txt2img"
    assert _pipe(pipes, LOADER)["config"]["edit"] is False
    encoder = _pipe(pipes, "prompt_encoder")["config"]
    assert float(encoder["guidance_scale"]) == 1.0
    assert "n_prompt" not in encoder


def test_edit_images_reach_only_the_generator_and_the_loader_uses_the_edit_template(template):
    pipes = _process(template, "edit", {"references": ["/media/a.png", "/media/b.png"]})
    references = _pipe(pipes, "references")
    assert references["enabled"] is True
    assert [item["path"] for item in references["config"]["media"]] == ["/media/a.png", "/media/b.png"]
    assert all(edge["provider"] != "references" for edge in _pipe(pipes, "prompt_encoder").get("input", []))
    generator = _pipe(pipes, GENERATOR)
    assert _edge("reference_images", "references", "image") in generator["input"]
    assert generator["config"]["mode"] == "edit"
    assert generator["config"]["resolution"] == "auto"
    assert generator["config"]["snapback"] is True
    assert _pipe(pipes, LOADER)["config"]["edit"] is True


def test_edit_can_use_an_explicit_size_and_turn_snapback_off(template):
    pipes = _process(template, "edit", {"references": ["/media/a.png"], "match_image_1": False,
                                        "resolution": "1536x1024", "snapback": False})
    config = _pipe(pipes, GENERATOR)["config"]
    assert config["resolution"] == "1536x1024"
    assert config["snapback"] is False


def test_the_pickers_link_the_gated_dits_and_the_shared_text_encoder_and_vae():
    fields = {f["name"]: f for f in yaml.safe_load((ROOT / "files/form/models.yml").read_text())["fields"]}
    dits = {r["name"]: r for r in fields["diffusion_model"]["configuration"]["recommendations"]}
    assert set(dits) == {"ideogram_4.6_int8_convrot.safetensors", "ideogram_4.6_bf16.safetensors"}
    assert all("ideogram-ai/Ideogram-4.6-dev-Comfy" in r["link"] and "sha256" not in r for r in dits.values())
    assert fields["diffusion_model"]["configuration"]["families"] == ["ideogram4"]
    tes = fields["text_encoder"]["configuration"]["recommendations"]
    assert all(r["link"].startswith("https://huggingface.co/Comfy-Org/Qwen-Image-2.1/") for r in tes)
    vae = fields["vae"]["configuration"]["recommendations"][0]
    assert vae["sha256"] == "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"


def test_every_resolution_in_the_list_is_a_size_the_model_accepts():
    from src.pipelines.pipes.generator.ideogram4.references import check_size

    for entry in yaml.safe_load(Path("content/presets/_shared/resolutions/ideogram4.yml").read_text()):
        width, height = (int(v) for v in entry["value"].split("x"))
        assert width % 16 == 0 and height % 16 == 0
        check_size(entry["value"], width, height)


def test_the_guides_fit_the_enhancer_budget():
    preset = yaml.safe_load((ROOT / "preset.yml").read_text())
    assert len(preset["llm"]["guide"]) < 3000
    assert len(preset["llm"]["modes"]["edit"]["guide"]) < 3000
