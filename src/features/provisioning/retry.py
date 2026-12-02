from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from src.features.provisioning.contracts import ComputeFieldDescriptorV1

KEEP_TRYING_KEY = "keep_trying"
RETRY_EVERY_KEY = "retry_every_seconds"
RETRY_STOP_AFTER_KEY = "retry_stop_after_minutes"
RETRY_KEYS = frozenset({KEEP_TRYING_KEY, RETRY_EVERY_KEY, RETRY_STOP_AFTER_KEY})

DEFAULT_RETRY_EVERY_SECONDS = 30
MIN_RETRY_EVERY_SECONDS = 10
DEFAULT_STOP_AFTER_MINUTES = 60


@dataclass(frozen=True)
class RetryPolicy:
    enabled: bool = False
    every_seconds: float = DEFAULT_RETRY_EVERY_SECONDS
    stop_after_minutes: float = DEFAULT_STOP_AFTER_MINUTES


def retry_descriptors() -> List[ComputeFieldDescriptorV1]:
    return [
        ComputeFieldDescriptorV1(
            key=KEEP_TRYING_KEY,
            label="Keep trying until a GPU is available",
            type="boolean",
            default=False,
            help_text="Nothing is billed while waiting.",
            group="advanced",
        ),
        ComputeFieldDescriptorV1(
            key=RETRY_EVERY_KEY,
            label="Try again every",
            type="number",
            default=DEFAULT_RETRY_EVERY_SECONDS,
            help_text=f"In seconds, at least {MIN_RETRY_EVERY_SECONDS}.",
            visible_when={"key": KEEP_TRYING_KEY, "equals": True},
            min_value=MIN_RETRY_EVERY_SECONDS,
            unit="s",
            group="advanced",
        ),
        ComputeFieldDescriptorV1(
            key=RETRY_STOP_AFTER_KEY,
            label="Give up after",
            type="number",
            default=DEFAULT_STOP_AFTER_MINUTES,
            help_text="In minutes. 0 = keep trying until cancelled.",
            visible_when={"key": KEEP_TRYING_KEY, "equals": True},
            min_value=0,
            unit="min",
            group="advanced",
        ),
    ]


def with_retry_fields(descriptors: List[ComputeFieldDescriptorV1]) -> List[ComputeFieldDescriptorV1]:
    taken = {d.key for d in descriptors}
    return list(descriptors) + [d for d in retry_descriptors() if d.key not in taken]


def split_retry_values(values: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    provider = {k: v for k, v in values.items() if k not in RETRY_KEYS}
    retry = {k: v for k, v in values.items() if k in RETRY_KEYS}
    return provider, retry


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _number(value: Any, default: float) -> float:
    if value is None or value == "" or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_retry_policy(retry_values: Dict[str, Any]) -> RetryPolicy:
    every = _number(retry_values.get(RETRY_EVERY_KEY), DEFAULT_RETRY_EVERY_SECONDS)
    stop_after = _number(retry_values.get(RETRY_STOP_AFTER_KEY), DEFAULT_STOP_AFTER_MINUTES)
    return RetryPolicy(
        enabled=_truthy(retry_values.get(KEEP_TRYING_KEY)),
        every_seconds=max(every, MIN_RETRY_EVERY_SECONDS),
        stop_after_minutes=max(stop_after, 0),
    )
