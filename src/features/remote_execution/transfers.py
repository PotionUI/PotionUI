import asyncio
from typing import Coroutine, Dict, Set


class RemotePushTracker:
    def __init__(self) -> None:
        self._tasks: Dict[str, Set[asyncio.Task]] = {}

    def track(self, backend_id: str, coroutine: Coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self._tasks.setdefault(backend_id, set()).add(task)
        task.add_done_callback(lambda finished: self._forget(backend_id, finished))
        return task

    def _forget(self, backend_id: str, task: asyncio.Task) -> None:
        pending = self._tasks.get(backend_id)
        if pending is None:
            return
        pending.discard(task)
        if not pending:
            del self._tasks[backend_id]

    def is_pushing_to(self, backend_id: str) -> bool:
        return any(not task.done() for task in self._tasks.get(backend_id, ()))
