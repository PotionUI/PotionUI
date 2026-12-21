from unittest.mock import Mock

import pytest

from src.features.forms.binding import FormBindingError, bind_form
from src.features.presets.loader import PresetTemplateLoader
from src.features.presets.processor import PresetProcessor
from src.platform.templating.processor import TemplateProcessor

CASES = [
    pytest.param(("kling-provider", "01MAC86AFZDMRAF0J1NEQDNJ5C", "kling-4.5-preview"), id="kling"),
    pytest.param(("openrouter-provider", "01M3SV8HJTGT3JPPH2BA5MP6PR", "vendor-a/video-pro"), id="openrouter"),
    pytest.param(("google-gemini-provider", "01M48T0Q8Q0V2WNW3WTX3FY1MW", "veo-3.1-fast-generate-preview"), id="gemini"),
]
DIRECTOR_DOCUMENT = {
    "schema_version": 1,
    "mode": "i2v",
    "settings": {"fps": 24, "duration": 5, "seed": -1},
    "segments": [{"id": "seg-1", "prompt": "a lighthouse", "negative_prompt": ""}],
    "media": [],
    "audio": [],
    "ic_lora": [],
}


@pytest.fixture(params=CASES)
def case(request):
    plugin, preset_id, model = request.param
    loader = PresetTemplateLoader([f"content/plugins/marketplace/{plugin}/presets"])
    loader.load_presets()
    return next(preset for preset in loader.presets if preset.id == preset_id), model


def render(template, raw):
    bound = bind_form(template, "img2video", form_name=None, raw_form_data=raw, user_id=None, storage_dir=None)
    processor = PresetProcessor(
        template_processor=TemplateProcessor(settings=Mock()), settings=Mock(), preset_template_loader=Mock(),
    )
    pipes = processor.process(template, {
        "prompts": [{"positive": "a lighthouse", "negative": ""}], "mode": "img2video", "form_data": dict(bound.values),
    })
    return {pipe["id"]: pipe for pipe in pipes if pipe.get("id")}


def loaded(pipes, loader_id):
    pipe = pipes[loader_id]
    return pipe["enabled"], [item["path"] for item in (pipe["config"].get("media") or [])]


def test_a_plain_start_picture_reaches_the_cloud_request_as_the_first_frame(case):
    template, model = case
    pipes = render(template, {"model": model, "first_frame": "uploads/start.png"})

    assert loaded(pipes, "first_frame_loader") == (True, ["uploads/start.png"])
    assert loaded(pipes, "last_frame_loader")[0] is False
    wired = {(item["name"], item["provider"]) for item in pipes["cloud_generate"]["input"]}
    assert wired == {("first_frame", "first_frame_loader"), ("last_frame", "last_frame_loader")}


def test_an_end_picture_follows_the_start_picture_and_a_media_reference_works_too(case):
    template, model = case
    pipes = render(template, {
        "model": model, "first_frame": {"path": "uploads/start.png"}, "last_frame": {"path": "uploads/end.png"},
    })

    assert loaded(pipes, "first_frame_loader") == (True, ["uploads/start.png"])
    assert loaded(pipes, "last_frame_loader") == (True, ["uploads/end.png"])


def test_an_end_picture_alone_is_not_sent(case):
    template, model = case
    pipes = render(template, {"model": model, "first_frame": "uploads/start.png", "last_frame": ""})

    assert loaded(pipes, "last_frame_loader")[0] is False


def test_image_to_video_without_a_start_picture_is_refused_by_name(case):
    template, model = case

    with pytest.raises(FormBindingError, match="first_frame: required field is missing"):
        render(template, {"model": model})


def test_the_director_document_wins_over_the_plain_pictures(case):
    template, model = case
    pipes = render(template, {
        "model": model, "first_frame": "uploads/start.png", "last_frame": "uploads/end.png",
        "video_director": DIRECTOR_DOCUMENT,
    })

    assert loaded(pipes, "first_frame_loader")[0] is False
    assert loaded(pipes, "last_frame_loader")[0] is False
    assert pipes["cloud_generate"]["config"]["director"]["mode"] == "i2v"


def test_the_director_needs_no_plain_start_picture(case):
    template, model = case
    pipes = render(template, {"model": model, "video_director": DIRECTOR_DOCUMENT})

    assert loaded(pipes, "first_frame_loader")[0] is False
