import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.features.notes.errors import NoteInvalid, NoteTagUnknown

TEXT_LIMIT = 4000
MESSAGE_LIMIT = 4000
TAG_LIMIT = 12
TAG_LABEL_LIMIT = 40
TAG_LIST_LIMIT = 40
NOTES_PER_OUTPUT = 500
DEFAULT_FPS = 24.0
PIN_TOLERANCE = 1e-6
MAX_SECONDS = 1_000_000
_SLUG = re.compile(r"[^a-z0-9]+")


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def clean_text(value: Any, field: str = "text", limit: int = TEXT_LIMIT, allow_empty: bool = False) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise NoteInvalid(field, "must be a string")
    text = value.strip()
    if not text and not allow_empty:
        raise NoteInvalid(field, "must not be empty")
    if len(text) > limit:
        raise NoteInvalid(field, f"must be at most {limit} characters")
    return text


def clean_pin(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise NoteInvalid("pin", "must be an object")
    kind = value.get("kind")
    x, y = _number(value.get("x")), _number(value.get("y"))
    if kind not in ("point", "box"):
        raise NoteInvalid("pin", "kind must be point or box")
    if x is None or y is None or not (0 <= x <= 1) or not (0 <= y <= 1):
        raise NoteInvalid("pin", "x and y must be fractions between 0 and 1")
    if kind == "point":
        return {"kind": "point", "x": x, "y": y}
    w, h = _number(value.get("w")), _number(value.get("h"))
    if w is None or h is None or w <= 0 or h <= 0:
        raise NoteInvalid("pin", "a box needs a positive w and h")
    if x + w > 1 + PIN_TOLERANCE or y + h > 1 + PIN_TOLERANCE:
        raise NoteInvalid("pin", "the box must stay inside the output")
    return {"kind": "box", "x": x, "y": y, "w": min(w, 1 - x), "h": min(h, 1 - y)}


def clean_tag_keys(value: Any, known: Iterable[str]) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
        raise NoteInvalid("tags", "must be a list of strings")
    keys = list(dict.fromkeys(item.strip() for item in value if item.strip()))
    if len(keys) > TAG_LIMIT:
        raise NoteInvalid("tags", f"at most {TAG_LIMIT} tags")
    known_set = set(known)
    unknown = [key for key in keys if key not in known_set]
    if unknown:
        raise NoteTagUnknown(unknown)
    return keys


def slugify(label: str) -> str:
    return _SLUG.sub("_", label.lower()).strip("_")


def clean_tag_list(items: Any) -> List[Dict[str, str]]:
    if not isinstance(items, (list, tuple)):
        raise NoteInvalid("tags", "must be a list")
    if len(items) > TAG_LIST_LIMIT:
        raise NoteInvalid("tags", f"at most {TAG_LIST_LIMIT} tags")
    result: List[Dict[str, str]] = []
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise NoteInvalid("tags", "each tag must be an object")
        label = clean_text(item.get("label"), "tags.label", TAG_LABEL_LIMIT)
        key = item.get("key")
        key = slugify(key) if isinstance(key, str) and key.strip() else slugify(label)
        if not key:
            raise NoteInvalid("tags", "a tag needs letters or digits in its label")
        if key in seen:
            raise NoteInvalid("tags", f"duplicate tag {key}")
        seen.add(key)
        scope = item.get("scope") or "all"
        if scope not in ("all", "video"):
            raise NoteInvalid("tags.scope", "must be all or video")
        result.append({"key": key, "label": label, "scope": scope})
    return result


def seconds_to_ms(value: Any, field: str) -> int:
    seconds = _number(value)
    if seconds is None or seconds < 0 or seconds > MAX_SECONDS:
        raise NoteInvalid(field, "must be a number of seconds, zero or more")
    return int(math.floor(seconds * 10 + 0.5)) * 100


def time_from_seconds(value: Any) -> Optional[Dict[str, int]]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise NoteInvalid("time", "must be an object")
    start = seconds_to_ms(value.get("start_s"), "time.start_s")
    end_raw = value.get("end_s")
    end = start if end_raw is None else seconds_to_ms(end_raw, "time.end_s")
    return {"start_ms": start, "end_ms": end}


def _snap(ms: int, fps: float, ceiling_ms: Optional[int]) -> int:
    snapped = round(round(ms / 1000 * fps) / fps * 1000)
    snapped = max(0, snapped)
    if ceiling_ms is not None:
        snapped = min(snapped, ceiling_ms)
    return int(snapped)


def clean_time(
    value: Any,
    media_type: Optional[str],
    fps: Optional[float],
    duration_seconds: Optional[float],
) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    if media_type != "video":
        raise NoteInvalid("time", "only video outputs take a time")
    if not isinstance(value, dict):
        raise NoteInvalid("time", "must be an object")
    start, end = value.get("start_ms"), value.get("end_ms")
    if start is None:
        raise NoteInvalid("time", "start_ms is required")
    for name, number in (("start_ms", start), ("end_ms", end if end is not None else start)):
        if _number(number) is None or number < 0 or number > MAX_SECONDS * 1000:
            raise NoteInvalid("time", f"{name} must be a finite number of milliseconds, zero or more")
    end = start if end is None else end
    if end < start:
        raise NoteInvalid("time", "end_ms must not be before start_ms")
    rate = fps if fps and fps > 0 else DEFAULT_FPS
    ceiling = int(round(duration_seconds * 1000)) if duration_seconds and duration_seconds > 0 else None
    first = _snap(int(round(start)), rate, ceiling)
    last = max(first, _snap(int(round(end)), rate, ceiling))
    return first, last


def check_follow_up(value: Any) -> Optional[str]:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise NoteInvalid("follow_up_generation_id", "must be a string")
    return value


def known_keys(tags: Sequence[Any]) -> List[str]:
    return [tag.key for tag in tags]
