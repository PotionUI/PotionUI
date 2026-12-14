import asyncio
import base64
import binascii
import re
import threading
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from src.features.generation.finished_repository import FinishedGenerationRepository, FinishedRow

MAX_WAIT_SECONDS = 300
MAX_LIMIT = 100
DEFAULT_LIMIT = 20
MAX_CONCURRENT_WAITS = 4
DISCONNECT_CHECK_SECONDS = 5.0

_TIME = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(\.\d+)?$")
_ID = re.compile(r"^[A-Za-z0-9_-]+$")


class FeedCursorError(ValueError):
    pass


class FeedBusy(Exception):
    pass


@dataclass(frozen=True)
class FeedCursor:
    completed_at: str = ""
    seen: Tuple[str, ...] = ()

    def encode(self) -> str:
        raw = f"{self.completed_at}|{','.join(self.seen)}".encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    @classmethod
    def decode(cls, token: str) -> "FeedCursor":
        try:
            padded = token + "=" * (-len(token) % 4)
            raw = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        except (binascii.Error, UnicodeError, ValueError):
            raise FeedCursorError("The cursor is not valid.")
        completed_at, separator, ids = raw.partition("|")
        if not separator:
            raise FeedCursorError("The cursor is not valid.")
        if completed_at and not _TIME.match(completed_at):
            raise FeedCursorError("The cursor is not valid.")
        seen = tuple(part for part in ids.split(",") if part)
        if any(not _ID.match(part) for part in seen) or (seen and not completed_at):
            raise FeedCursorError("The cursor is not valid.")
        return cls(completed_at=completed_at, seen=seen)

    def advance(self, rows: List[FinishedRow]) -> "FeedCursor":
        if not rows:
            return self
        last = rows[-1].completed_at
        fresh = tuple(row.generation_id for row in rows if row.completed_at == last)
        carried = self.seen if self.completed_at == last else ()
        return FeedCursor(completed_at=last, seen=tuple(dict.fromkeys(carried + fresh)))


class UserWaiters:
    def __init__(self, tracker: Any):
        self._lock = threading.Lock()
        self._waiting: Dict[str, List[Tuple[asyncio.AbstractEventLoop, asyncio.Event]]] = {}
        tracker.add_terminal_listener(self._on_terminal)

    def _on_terminal(self, record: Any) -> None:
        user_id = getattr(record, "user_id", None)
        with self._lock:
            waiting = list(self._waiting.get(user_id, []))
        for loop, event in waiting:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:
                continue

    def enter(self, user_id: str) -> Optional[asyncio.Event]:
        with self._lock:
            entries = self._waiting.setdefault(user_id, [])
            if len(entries) >= MAX_CONCURRENT_WAITS:
                return None
            event = asyncio.Event()
            entries.append((asyncio.get_running_loop(), event))
            return event

    def leave(self, user_id: str, event: asyncio.Event) -> None:
        with self._lock:
            entries = [entry for entry in self._waiting.get(user_id, []) if entry[1] is not event]
            if entries:
                self._waiting[user_id] = entries
            else:
                self._waiting.pop(user_id, None)


class FinishedFeed:
    def __init__(
        self,
        tracker: Any,
        repository: FinishedGenerationRepository,
        push_effective: Callable[[str], bool],
        preset_name: Callable[[str], Optional[str]],
    ):
        self._repository = repository
        self._push_effective = push_effective
        self._preset_name = preset_name
        self._waiters = UserWaiters(tracker)

    def push_effective(self, user_id: str) -> bool:
        return self._push_effective(user_id)

    async def now_cursor(self, user_id: str) -> FeedCursor:
        def read() -> FeedCursor:
            latest = self._repository.latest(user_id)
            if latest is None:
                return FeedCursor()
            return FeedCursor(completed_at=latest, seen=tuple(self._repository.ids_at(user_id, latest)))

        return await asyncio.to_thread(read)

    async def poll(
        self,
        user_id: str,
        cursor: FeedCursor,
        wait: float,
        limit: int,
        disconnected: Optional[Callable[[], Awaitable[bool]]] = None,
    ) -> Tuple[List[Dict[str, Any]], FeedCursor]:
        wait = max(0.0, min(float(wait), MAX_WAIT_SECONDS))
        limit = max(1, min(int(limit), MAX_LIMIT))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait
        event = None
        if wait > 0:
            event = self._waiters.enter(user_id)
            if event is None:
                raise FeedBusy()
        try:
            while True:
                if event is not None:
                    event.clear()
                rows = await asyncio.to_thread(
                    self._repository.since, user_id, cursor.completed_at, cursor.seen, limit
                )
                remaining = deadline - loop.time()
                if rows or event is None or remaining <= 0:
                    break
                if disconnected is not None and await disconnected():
                    break
                try:
                    await asyncio.wait_for(event.wait(), min(remaining, DISCONNECT_CHECK_SECONDS))
                except asyncio.TimeoutError:
                    pass
        finally:
            if event is not None:
                self._waiters.leave(user_id, event)
        items = await asyncio.to_thread(self._items, rows)
        return items, cursor.advance(rows)

    def _items(self, rows: List[FinishedRow]) -> List[Dict[str, Any]]:
        names: Dict[str, Optional[str]] = {}
        items = []
        for row in rows:
            if row.preset_id and row.preset_id not in names:
                names[row.preset_id] = self._preset_name(row.preset_id)
            items.append(
                {
                    "generation_id": row.generation_id,
                    "status": row.status,
                    "completed_at": row.completed_at,
                    "preset_id": row.preset_id,
                    "preset_name": names.get(row.preset_id) if row.preset_id else None,
                    "mode": row.mode,
                    "outputs": row.outputs,
                    "error": row.error,
                }
            )
        return items
