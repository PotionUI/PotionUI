import math
import re
from typing import Any, Dict, Optional, Tuple

from .errors import invalid

TITLE_LIMIT = 200
LABEL_LIMIT = 60
TEXT_LIMIT = 4000
BRIEF_LIMIT = 8000
MESSAGE_LIMIT = 2000
MIN_DURATION_MS = 100
MAX_DURATION_MS = 3_600_000
DEFAULT_DURATION_MS = 4000
LONG_SIDE = 1280
PIN_TOLERANCE = 1e-6
ROLES = ("main", "angle", "first", "last", "reference")
SUBJECT_KINDS = ("block", "frame", "clip")
_ASPECT = re.compile(r"^(\d{1,3}):(\d{1,3})$")


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def text(value: Any, field: str, limit: int, allow_empty: bool = False) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise invalid("must be a string", field)
    cleaned = value.strip()
    if not cleaned and not allow_empty:
        raise invalid("must not be empty", field)
    if len(cleaned) > limit:
        raise invalid(f"must be at most {limit} characters", field)
    return cleaned


def title(value: Any, field: str = "title") -> str:
    return text(value, field, TITLE_LIMIT)


def duration_ms(value: Any, field: str = "duration_ms") -> int:
    number = _number(value)
    if number is None or number < MIN_DURATION_MS or number > MAX_DURATION_MS:
        raise invalid(f"must be between {MIN_DURATION_MS} and {MAX_DURATION_MS} milliseconds", field)
    return int(round(number))


def seconds_to_ms(value: Any, field: str = "duration_s") -> int:
    number = _number(value)
    if number is None:
        raise invalid("must be a number of seconds", field)
    return duration_ms(number * 1000, field)


def role(value: Any) -> str:
    if value not in ROLES:
        raise invalid(f"must be one of {', '.join(ROLES)}", "role")
    return value


def position(value: Any, field: str = "position") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise invalid("must be a whole number, zero or more", field)
    return value


def aspect(value: Any) -> Tuple[str, int, int]:
    if value is None:
        value = "16:9"
    if not isinstance(value, str):
        raise invalid("must be like 16:9", "aspect")
    match = _ASPECT.match(value.strip())
    if match is None:
        raise invalid("must be like 16:9", "aspect")
    wide, high = int(match.group(1)), int(match.group(2))
    if wide < 1 or high < 1 or max(wide, high) / min(wide, high) > 4:
        raise invalid("must be a ratio no wider than 4:1", "aspect")
    long_side = LONG_SIDE
    short_side = max(16, int(round(long_side * min(wide, high) / max(wide, high) / 16)) * 16)
    width, height = (long_side, short_side) if wide >= high else (short_side, long_side)
    return f"{wide}:{high}", width, height


def pin(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise invalid("must be an object", "pin")
    kind = value.get("kind")
    x, y = _number(value.get("x")), _number(value.get("y"))
    if kind not in ("point", "box"):
        raise invalid("kind must be point or box", "pin")
    if x is None or y is None or not (0 <= x <= 1) or not (0 <= y <= 1):
        raise invalid("x and y must be fractions between 0 and 1", "pin")
    if kind == "point":
        return {"kind": "point", "x": x, "y": y}
    w, h = _number(value.get("w")), _number(value.get("h"))
    if w is None or h is None or w <= 0 or h <= 0:
        raise invalid("a box needs a positive w and h", "pin")
    if x + w > 1 + PIN_TOLERANCE or y + h > 1 + PIN_TOLERANCE:
        raise invalid("the box must stay inside the picture", "pin")
    return {"kind": "box", "x": x, "y": y, "w": min(w, 1 - x), "h": min(h, 1 - y)}


def time_range(start: Any, end: Any) -> Tuple[Optional[int], Optional[int]]:
    if start is None and end is None:
        return None, None
    first = _number(start)
    if first is None or first < 0:
        raise invalid("must be milliseconds, zero or more", "time_start_ms")
    last = first if end is None else _number(end)
    if last is None or last < first:
        raise invalid("must be milliseconds, not before time_start_ms", "time_end_ms")
    return int(round(first)), int(round(last))


def letter(index: int) -> str:
    result = ""
    number = index
    while True:
        result = chr(ord("A") + number % 26) + result
        number = number // 26 - 1
        if number < 0:
            return result
