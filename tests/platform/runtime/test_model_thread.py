import asyncio
import contextvars
import threading

from src.platform.runtime.model_thread import ModelThread

marker = contextvars.ContextVar("marker", default="unset")


async def test_every_run_lands_on_the_same_thread_off_the_loop():
    worker = ModelThread("test-model")
    try:
        first = await worker.run(threading.get_ident)
        second = await worker.run(threading.get_ident)
        third = await asyncio.gather(worker.run(threading.get_ident))
    finally:
        worker.shutdown()

    assert first == second == third[0]
    assert first != threading.get_ident()


async def test_run_carries_the_callers_context_variables():
    worker = ModelThread("test-model")
    marker.set("from-caller")
    try:
        seen = await worker.run(marker.get)
    finally:
        worker.shutdown()

    assert seen == "from-caller"


def test_a_pinned_function_called_from_its_own_thread_runs_inline():
    worker = ModelThread("test-model")

    @worker.pinned
    def inner():
        return threading.get_ident()

    @worker.pinned
    def outer():
        return threading.get_ident(), inner()

    try:
        outer_ident, inner_ident = outer()
        caller_ident = inner()
    finally:
        worker.shutdown()

    assert outer_ident == inner_ident == caller_ident
    assert outer_ident != threading.get_ident()


def test_a_multi_worker_pool_never_exceeds_its_size():
    worker = ModelThread("test-model", workers=2)
    barrier = threading.Barrier(2)
    try:
        futures = [worker.submit(lambda: (barrier.wait(5), threading.get_ident())[1]) for _ in range(2)]
        idents = {future.result(10) for future in futures}
        later = {worker.submit(threading.get_ident).result(10) for _ in range(6)}
    finally:
        worker.shutdown()

    assert len(idents) == 2
    assert later <= idents
