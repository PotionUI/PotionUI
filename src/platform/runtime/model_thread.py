import asyncio
import concurrent.futures
import contextvars
import functools
import threading
from typing import Any, Callable, Optional, Set, TypeVar

T = TypeVar("T")


class ModelThread:
    # mimalloc (Windows torch) keeps per-thread heaps, so tensors allocated on a rotating pool thread are never reused; model work stays on long-lived threads (issue 99).

    def __init__(self, name: str, workers: int = 1) -> None:
        self._name = name
        self._workers = max(1, workers)
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._lock = threading.Lock()
        self._idents: Set[int] = set()

    def _enter(self) -> None:
        self._idents.add(threading.get_ident())

    def owns_current_thread(self) -> bool:
        return threading.get_ident() in self._idents

    def _pool(self) -> concurrent.futures.ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=self._workers, thread_name_prefix=self._name, initializer=self._enter
                )
            return self._executor

    def submit(self, fn: Callable[..., T], *args: Any) -> "concurrent.futures.Future[T]":
        ctx = contextvars.copy_context()
        return self._pool().submit(functools.partial(ctx.run, fn, *args))

    async def run(self, fn: Callable[..., T], *args: Any) -> T:
        loop = asyncio.get_running_loop()
        ctx = contextvars.copy_context()
        return await loop.run_in_executor(self._pool(), functools.partial(ctx.run, fn, *args))

    def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        if self.owns_current_thread():
            return fn(*args, **kwargs)
        return self.submit(functools.partial(fn, **kwargs), *args).result()

    def pinned(self, fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            return self.call(fn, *args, **kwargs)

        return wrapper

    def shutdown(self) -> None:
        with self._lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=False)
