from datetime import datetime, timezone
from typing import Optional

from src.features.provisioning.contracts import (
    STATE_FAILED,
    STATE_MISSING,
    STATE_PAUSED,
    STATE_STOPPED,
)

STORAGE_ONLY_STATES = frozenset({STATE_STOPPED, STATE_PAUSED})
UNBILLED_STATES = frozenset({STATE_MISSING})
UPTIME_RESET_STATES = frozenset({STATE_STOPPED, STATE_PAUSED, STATE_MISSING, STATE_FAILED})


def billing_rate(
    status: str,
    has_handle: bool,
    price_per_hour: Optional[float],
    stopped_price_per_hour: Optional[float],
) -> float:
    if status in UNBILLED_STATES:
        return 0.0
    if status in STORAGE_ONLY_STATES or (status == STATE_FAILED and has_handle):
        return float(stopped_price_per_hour or 0.0)
    if status == STATE_FAILED:
        return 0.0
    return float(price_per_hour or 0.0)


def accrued_between(rate: float, since: Optional[datetime], now: datetime) -> float:
    if since is None or rate <= 0:
        return 0.0
    seconds = (now - since).total_seconds()
    return rate * seconds / 3600.0 if seconds > 0 else 0.0


def parse_moment(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)
