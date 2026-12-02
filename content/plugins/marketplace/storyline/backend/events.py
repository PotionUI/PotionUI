import logging
import threading
import time
from typing import Any, Callable, Dict, Iterable, Set

from . import core_bridge
from .notifications import WAITING

logger = logging.getLogger("plugins.storyline")

COOLDOWN_SECONDS = 120.0
MESSAGE_TYPE = "storyline_updated"


class Hub:
    def __init__(self) -> None:
        self._sockets: Dict[str, Set[Any]] = {}
        self._lock = threading.Lock()

    def add(self, user_id: str, socket: Any) -> None:
        with self._lock:
            self._sockets.setdefault(user_id, set()).add(socket)

    def remove(self, user_id: str, socket: Any) -> None:
        with self._lock:
            held = self._sockets.get(user_id)
            if held is None:
                return
            held.discard(socket)
            if not held:
                del self._sockets[user_id]

    def count(self, user_id: str) -> int:
        with self._lock:
            return len(self._sockets.get(user_id, ()))

    def targets(self, user_id: str) -> list:
        with self._lock:
            return list(self._sockets.get(user_id, ()))

    async def _send(self, user_id: str, socket: Any, message: Dict[str, Any]) -> None:
        try:
            await socket.send_json(message)
        except Exception:
            self.remove(user_id, socket)

    def push(self, user_id: str, message: Dict[str, Any]) -> int:
        sent = 0
        for socket in self.targets(user_id):
            try:
                core_bridge.run_on_app_loop(self._send(user_id, socket, message))
                sent += 1
            except Exception:
                logger.debug("[STORYLINE] Could not schedule a push to %s", user_id, exc_info=True)
        return sent


HUB = Hub()


def storyline_updated(owner_id: str, storyline_id: str, actor: Dict[str, str]) -> int:
    return HUB.push(
        owner_id,
        {"type": MESSAGE_TYPE, "storyline_id": storyline_id, "actor": {"kind": actor["kind"], "label": actor["label"]}},
    )


class AgentNotifier:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._state: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._state.clear()

    def agent_updated(
        self, storyline_id: str, owner_id: str, title: str, block_ids: Iterable[str], waiting_count: int
    ) -> bool:
        with self._lock:
            state = self._state.setdefault(storyline_id, {"blocks": set(), "last": None})
            state["blocks"].update(block_ids)
            now = self._clock()
            if state["last"] is not None and now - state["last"] < COOLDOWN_SECONDS:
                return False
            blocks = len(state["blocks"])
            state["blocks"] = set()
            state["last"] = now
        heading = (
            f"Agent updated {blocks} {'block' if blocks == 1 else 'blocks'} in “{title}”"
            if blocks
            else f"Agent updated “{title}”"
        )
        detail = f"{waiting_count} to check" if waiting_count else "Ready for your review"
        core_bridge.notify(
            user_id=owner_id,
            notification_type=WAITING,
            title=heading,
            message=detail,
            metadata={"storyline_id": storyline_id, "route": f"/plugins/storyline?storyline={storyline_id}"},
        )
        return True


NOTIFIER = AgentNotifier()
