import pytest

from src.features.notes import validation
from src.features.notes.errors import NoteInvalid


@pytest.mark.parametrize("seconds,expected", [(2.4, 2400), (0, 0), (0.04, 0), (0.06, 100), (12, 12000)])
def test_seconds_round_to_a_tenth_and_become_milliseconds(seconds, expected):
    assert validation.seconds_to_ms(seconds, "time") == expected


@pytest.mark.parametrize("value", [-1, "1", None, True])
def test_bad_seconds_are_rejected(value):
    with pytest.raises(NoteInvalid):
        validation.seconds_to_ms(value, "time")


def test_a_time_from_seconds_defaults_the_end_to_the_start():
    assert validation.time_from_seconds({"start_s": 1.5}) == {"start_ms": 1500, "end_ms": 1500}
    assert validation.time_from_seconds({"start_s": 1.5, "end_s": 2.25}) == {"start_ms": 1500, "end_ms": 2300}
    assert validation.time_from_seconds(None) is None


def test_a_time_from_seconds_needs_a_start():
    with pytest.raises(NoteInvalid):
        validation.time_from_seconds({"end_s": 2})


def test_seconds_then_frame_snap_lands_on_a_frame_boundary():
    converted = validation.time_from_seconds({"start_s": 2.4, "end_s": 3.1})
    snapped = validation.clean_time(converted, "video", 24.0, 10.0)

    assert snapped == (2417, 3083)
    assert round(snapped[0] / 1000 * 24) == 58
