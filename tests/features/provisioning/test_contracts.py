from src.features.provisioning.contracts import (
    BADGE_TONES,
    ComputeFieldBadgeV1,
    ComputeFieldDescriptorV1,
    ComputeFieldOptionV1,
)
from src.features.provisioning.routes import _field_dict


def test_option_has_no_badges_by_default():
    assert ComputeFieldOptionV1(value="a", label="A").badges == []


def test_known_tones_are_kept():
    for tone in BADGE_TONES:
        assert ComputeFieldBadgeV1(label="x", tone=tone).tone == tone


def test_unknown_tone_falls_back_to_neutral():
    assert ComputeFieldBadgeV1(label="x", tone="purple").tone == "neutral"
    assert ComputeFieldBadgeV1(label="x", tone=None).tone == "neutral"
    assert ComputeFieldBadgeV1(label="x").tone == "neutral"


def test_field_dict_serialises_badges():
    descriptor = ComputeFieldDescriptorV1(
        key="gpu",
        label="GPU",
        type="select",
        options=[
            ComputeFieldOptionV1(value="a", label="A", badges=[ComputeFieldBadgeV1("48 GB", "bogus")]),
            ComputeFieldOptionV1(value="b", label="B"),
        ],
    )
    options = _field_dict(descriptor)["options"]
    assert options[0]["badges"] == [{"label": "48 GB", "tone": "neutral"}]
    assert options[1]["badges"] == []


def test_field_dict_serialises_visibility_bounds_and_unit():
    descriptor = ComputeFieldDescriptorV1(
        key="n",
        label="N",
        type="number",
        visible_when={"key": "flag", "equals": True},
        min_value=10,
        unit="s",
    )
    data = _field_dict(descriptor)
    assert data["visible_when"] == {"key": "flag", "equals": True}
    assert data["min"] == 10
    assert data["unit"] == "s"


def test_field_dict_defaults_are_empty():
    data = _field_dict(ComputeFieldDescriptorV1(key="n", label="N", type="text"))
    assert data["visible_when"] is None
    assert data["min"] is None
    assert data["unit"] is None


def test_retry_descriptors_hide_interval_fields_until_keep_trying():
    from src.features.provisioning.retry import retry_descriptors

    by_key = {d.key: d for d in retry_descriptors()}
    assert by_key["keep_trying"].type == "boolean"
    assert by_key["keep_trying"].visible_when is None
    for key, minimum, unit in (("retry_every_seconds", 10, "s"), ("retry_stop_after_minutes", 0, "min")):
        assert by_key[key].visible_when == {"key": "keep_trying", "equals": True}
        assert by_key[key].min_value == minimum
        assert by_key[key].unit == unit
    assert "keep trying until cancelled" in by_key["retry_stop_after_minutes"].help_text
