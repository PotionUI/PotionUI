import pytest

from src.features.notes import validation
from src.features.notes.errors import NoteInvalid, NoteTagUnknown


def test_text_is_trimmed_and_required():
    assert validation.clean_text("  hi ") == "hi"
    with pytest.raises(NoteInvalid):
        validation.clean_text("   ")
    assert validation.clean_text(None, allow_empty=True) == ""


def test_text_has_a_length_limit_and_a_type():
    assert validation.clean_text("x" * 4000) == "x" * 4000
    with pytest.raises(NoteInvalid):
        validation.clean_text("x" * 4001)
    with pytest.raises(NoteInvalid):
        validation.clean_text(5)


def test_a_point_pin_keeps_only_its_coordinates():
    assert validation.clean_pin({"kind": "point", "x": 0.25, "y": 1, "w": 9}) == {"kind": "point", "x": 0.25, "y": 1.0}


def test_no_pin_is_none():
    assert validation.clean_pin(None) is None


@pytest.mark.parametrize("pin", [
    {"kind": "line", "x": 0.1, "y": 0.1},
    {"kind": "point", "x": -0.1, "y": 0.1},
    {"kind": "point", "x": 0.1, "y": 1.2},
    {"kind": "point", "x": "a", "y": 0.1},
    {"kind": "point", "x": True, "y": 0.1},
    {"kind": "box", "x": 0.1, "y": 0.1},
    {"kind": "box", "x": 0.1, "y": 0.1, "w": 0, "h": 0.2},
    {"kind": "box", "x": 0.8, "y": 0.1, "w": 0.3, "h": 0.2},
    {"kind": "box", "x": 0.1, "y": 0.9, "w": 0.2, "h": 0.2},
    "point",
])
def test_bad_pins_are_rejected(pin):
    with pytest.raises(NoteInvalid):
        validation.clean_pin(pin)


def test_a_box_that_touches_the_edge_is_valid():
    assert validation.clean_pin({"kind": "box", "x": 0.5, "y": 0.5, "w": 0.5, "h": 0.5})["w"] == 0.5


def test_tags_are_deduplicated_and_checked_against_the_known_set():
    assert validation.clean_tag_keys(["faces", "faces", "hands"], ["faces", "hands"]) == ["faces", "hands"]
    with pytest.raises(NoteTagUnknown) as raised:
        validation.clean_tag_keys(["faces", "nope"], ["faces"])
    assert raised.value.keys == ["nope"]


def test_tags_are_limited_to_twelve():
    keys = [f"t{i}" for i in range(13)]
    with pytest.raises(NoteInvalid):
        validation.clean_tag_keys(keys, keys)
    assert validation.clean_tag_keys(keys[:12], keys) == keys[:12]


def test_tag_list_generates_keys_from_labels_and_rejects_duplicates():
    cleaned = validation.clean_tag_list([{"label": "Prompt ignored"}, {"key": "Hands!", "label": "Hands", "scope": "video"}])

    assert cleaned == [
        {"key": "prompt_ignored", "label": "Prompt ignored", "scope": "all"},
        {"key": "hands", "label": "Hands", "scope": "video"},
    ]
    with pytest.raises(NoteInvalid):
        validation.clean_tag_list([{"label": "A"}, {"label": "a"}])
    with pytest.raises(NoteInvalid):
        validation.clean_tag_list([{"label": "A", "scope": "audio"}])
    with pytest.raises(NoteInvalid):
        validation.clean_tag_list([{"label": "!!!"}])


def test_time_needs_a_video():
    with pytest.raises(NoteInvalid):
        validation.clean_time({"start_ms": 100}, "image", None, None)
    assert validation.clean_time(None, "image", None, None) is None


def test_time_snaps_to_the_nearest_frame():
    assert validation.clean_time({"start_ms": 2400, "end_ms": 3100}, "video", 24.0, 10.0) == (2417, 3083)


def test_a_point_time_has_equal_ends():
    assert validation.clean_time({"start_ms": 1000}, "video", 25.0, 10.0) == (1000, 1000)


def test_time_falls_back_to_24_fps_and_clamps_to_the_duration():
    assert validation.clean_time({"start_ms": 1000, "end_ms": 99999}, "video", None, 5.0) == (1000, 5000)


def test_time_end_cannot_precede_start():
    with pytest.raises(NoteInvalid):
        validation.clean_time({"start_ms": 2000, "end_ms": 1000}, "video", 24.0, 10.0)


@pytest.mark.parametrize("value", [{}, {"start_ms": -1}, {"start_ms": "a"}, {"start_ms": True}, "x"])
def test_bad_times_are_rejected(value):
    with pytest.raises(NoteInvalid):
        validation.clean_time(value, "video", 24.0, 10.0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected_everywhere(bad):
    with pytest.raises(NoteInvalid):
        validation.clean_pin({"kind": "point", "x": bad, "y": 0.5})
    with pytest.raises(NoteInvalid):
        validation.clean_pin({"kind": "box", "x": 0.1, "y": 0.1, "w": bad, "h": 0.2})
    with pytest.raises(NoteInvalid):
        validation.clean_time({"start_ms": bad}, "video", 24.0, 10.0)
    with pytest.raises(NoteInvalid):
        validation.clean_time({"start_ms": 0, "end_ms": bad}, "video", 24.0, 10.0)
    with pytest.raises(NoteInvalid):
        validation.seconds_to_ms(bad, "time.start_s")


def test_absurdly_large_times_are_rejected():
    with pytest.raises(NoteInvalid):
        validation.clean_time({"start_ms": 1e300}, "video", 24.0, None)
    with pytest.raises(NoteInvalid):
        validation.seconds_to_ms(1e300, "time.start_s")
