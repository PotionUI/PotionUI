from pathlib import Path

import yaml

from src.features.fields.resolution import Resolution
from src.features.presets import PresetTemplateLoader
from src.platform.templating import TemplateProcessor
from unittest.mock import Mock

MODE = Path("content/presets/marketplace/MiniMax-H3/modes/talk")


def _resolution_field():
    tabs = yaml.safe_load((MODE / "tabs" / "generation.yml").read_text(encoding="utf-8"))
    video = next(item for item in tabs["fields"] if item.get("label") == "Video")
    return next(child for child in video["children"] if child.get("name") == "resolution")


def test_talk_resolution_defaults_to_auto_and_lists_it_first():
    loader = PresetTemplateLoader(["content/presets/marketplace"])
    loader.get_all_presets()
    preset = next(item for item in loader.presets if Path(item.path).as_posix().endswith("MiniMax-H3"))
    field = _resolution_field()
    assert field["default"] == "auto"
    schema = Resolution(loader, TemplateProcessor(Mock())).output(field, preset.id)
    values = [option["value"] for option in schema["options"]]
    assert values[0] == "auto"
    assert schema["options"][0]["ratio"] is None
    assert "1344x768" in values


def test_talk_pipeline_falls_back_to_auto_without_the_field():
    pipeline = (MODE / "pipeline.yml").read_text(encoding="utf-8")
    assert "resolution: \"{{ form.resolution | default('auto') }}\"" in pipeline
