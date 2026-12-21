from pathlib import Path

import yaml

PLUGIN = Path(__file__).resolve().parents[1]
PRESET = PLUGIN / "presets" / "VideoGeneration" / "standard"


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def pipes(mode):
    return load(PRESET / "modes" / mode / "pipeline.yml")["pipeline"]


def test_the_video_preset_lists_reference_to_video_beside_the_other_modes():
    assert load(PRESET / "preset.yml")["modes"] == ["txt2video", "img2video", "ref2video"]


def test_reference_to_video_runs_the_reference_task_with_the_reference_pictures():
    generate = next(pipe for pipe in pipes("ref2video") if pipe["name"] == "cloud_generate")
    loaders = {pipe["id"]: pipe for pipe in pipes("ref2video") if pipe["name"] == "media_loader"}

    assert generate["configuration"]["task"] == "ref2video"
    assert ["images", "reference_loader", "image"] in generate["input"]
    assert ["first_frame", "first_frame_loader", "image"] in generate["input"]
    assert set(loaders) == {"reference_loader", "first_frame_loader"}
    assert loaders["reference_loader"]["configuration"]["media"]["@loop"]["items"] == "{{ form.references }}"


def test_reference_to_video_asks_for_reference_pictures_by_the_models_reference_input():
    fields = {field["name"]: field for field in load(PRESET / "blocks" / "references.yml")["fields"]}

    assert fields["references"]["required"] is True and fields["references"]["configuration"]["multi"] is True
    assert fields["references"]["capability"] == {"model_field": "model", "input": "reference"}
    assert fields["first_frame"]["capability"] == {"model_field": "model", "input": "first_frame"}
    assert not fields["first_frame"].get("required")


def test_reference_to_video_has_a_references_tab_between_generation_and_provider_options():
    form = load(PRESET / "modes" / "ref2video" / "form.yml")
    tabs = next(field for field in form["fields"] if field["type"] == "tabs")["children"]

    assert [tab["label"] for tab in tabs] == ["Generation", "References", "Provider options"]


def test_image_to_video_takes_a_plain_start_and_end_picture_wired_into_the_cloud_request():
    generate = next(pipe for pipe in pipes("img2video") if pipe["name"] == "cloud_generate")
    loaders = {pipe["id"] for pipe in pipes("img2video") if pipe["name"] == "media_loader"}
    form = load(PRESET / "modes" / "img2video" / "form.yml")
    tabs = next(field for field in form["fields"] if field["type"] == "tabs")["children"]

    assert loaders == {"first_frame_loader", "last_frame_loader"}
    assert ["first_frame", "first_frame_loader", "image"] in generate["input"]
    assert ["last_frame", "last_frame_loader", "image"] in generate["input"]
    assert [tab["label"] for tab in tabs] == ["Generation", "Frames", "Provider options"]
