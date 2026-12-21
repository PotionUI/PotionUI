from pathlib import Path

import pytest
import yaml

from src.plugin_api.cloud import CLOUD_BLOCKS

from backend.config import DEFAULT_BASE_URL, KlingConfig
from backend.provider import KlingProvider

from .fixtures import KEY

PLUGIN = Path(__file__).resolve().parents[1]
MESSAGE = "Add your Kling AI API key."


def settings(**overrides):
    return {"id": "kling-1", "name": "Kling", "engine": "cloud", "driver": "cloud.kling", "api_key": KEY, **overrides}


def test_the_key_is_a_required_secret_in_the_form_schema():
    fields = {field["name"]: field for field in KlingConfig.engine_fields()}

    assert fields["api_key"]["required"] is True and fields["api_key"]["secret"] is True
    assert "developer console" in fields["api_key"]["description"]
    assert fields["base_url"]["default"] == DEFAULT_BASE_URL


def test_video_friendly_limits_are_the_defaults():
    config = KlingConfig(**settings())

    assert config.timeout_seconds >= 1800 and config.max_parallel == 3
    assert KlingConfig.accepts_user_hash is False
    assert "send_user_hash" not in {field["name"] for field in KlingConfig.engine_fields()}


@pytest.mark.parametrize("key", [None, "", "   "])
def test_a_config_without_a_key_is_refused_in_plain_words(key):
    data = settings()
    data.pop("api_key")
    if key is not None:
        data["api_key"] = key

    with pytest.raises(ValueError, match=MESSAGE):
        KlingConfig(**data)


def test_a_valid_key_is_accepted_and_stripped():
    assert KlingConfig(**settings(api_key=f"  {KEY}  ")).api_key == KEY


def test_the_documented_singapore_address_is_the_default_and_a_proxy_replaces_it():
    assert KlingProvider.api_base_url(KlingConfig(**settings())) == "https://api-singapore.klingai.com"
    assert KlingProvider.api_base_url(KlingConfig(**settings(base_url=" https://proxy.example/ "))) == "https://proxy.example"
    assert KlingProvider.api_base_url(KlingConfig(**settings(base_url=""))) == "https://api-singapore.klingai.com"


@pytest.mark.parametrize("overrides", [{"base_url": "proxy.example"}, {"base_url": "ftp://proxy.example"}, {"timeout_seconds": 5}])
def test_a_bad_address_or_timeout_is_refused_at_save(overrides):
    with pytest.raises(ValueError):
        KlingConfig(**settings(**overrides))


def test_one_bearer_key_is_the_whole_authentication():
    assert KlingProvider.auth_headers(KlingConfig(**settings())) == {"Authorization": f"Bearer {KEY}"}


def test_the_manifest_names_the_driver_and_the_presets_use_it():
    manifest = yaml.safe_load((PLUGIN / "manifest.yml").read_text(encoding="utf-8"))
    drivers = {step["driver"] for step in manifest["setup"] if "driver" in step}
    presets = sorted((PLUGIN / "presets").rglob("preset.yml"))

    assert manifest["id"] == "kling-provider" and manifest["category"] == "backends" and drivers == {"cloud.kling"}
    assert len(presets) == 2
    for path in presets:
        assert yaml.safe_load(path.read_text(encoding="utf-8"))["driver"] == "cloud.kling"


def test_the_presets_have_distinct_ids_and_the_agreed_names():
    loaded = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in (PLUGIN / "presets").rglob("preset.yml")]

    assert len({item["id"] for item in loaded}) == 2 and all(len(item["id"]) == 26 for item in loaded)
    assert {item["name"] for item in loaded} == {"Kling AI Video", "Kling AI Image"}


def test_the_presets_use_only_the_shared_blocks_core_ships():
    seen = 0
    for path in (PLUGIN / "presets").rglob("*.yml"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if "paths._shared }}/cloud/" in line:
                seen += 1
                assert line.split("/cloud/", 1)[1].strip().strip("\"'") in CLOUD_BLOCKS
    assert seen
