import asyncio
import contextvars
import threading
from typing import Any, Dict

from src.features.backends.in_process_backend import InProcessBackend
from tests.features.backends.test_in_process_backend import make_backend_config

marker = contextvars.ContextVar("marker", default="unset")


class RecordingEngine:
    def __init__(self):
        self.idents = []
        self.markers = []
        self.running_generation_id = None

    def generate(self, pipes, emit, generation_id, cache_owner=None):
        self.idents.append(threading.get_ident())
        self.markers.append(marker.get())

    def discard_cancel_on_start(self, generation_id):
        return None


class Backend(InProcessBackend):
    async def health_check(self) -> Dict[str, Any]:
        return {"status": "healthy"}

    async def get_system_info(self) -> Dict[str, Any]:
        return {}


async def _run_one(backend, generation_id):
    done = asyncio.Event()
    release = threading.Event()
    blockers = [asyncio.create_task(asyncio.to_thread(release.wait, 5)) for _ in range(3)]
    await asyncio.sleep(0.05)

    def emit(output):
        if output is None:
            done.set()

    await backend.start_generation({"generation_id": generation_id, "pipes": [{"name": "p"}]}, emit)
    await asyncio.wait_for(done.wait(), 5)
    release.set()
    await asyncio.gather(*blockers)


async def test_consecutive_generations_run_on_one_long_lived_thread():
    engine = RecordingEngine()
    backend = Backend(make_backend_config(), engine)

    await _run_one(backend, "g1")
    await _run_one(backend, "g2")
    await _run_one(backend, "g3")

    assert len(set(engine.idents)) == 1
    assert engine.idents[0] != threading.get_ident()


async def test_generation_sees_the_context_variables_of_its_starter():
    engine = RecordingEngine()
    backend = Backend(make_backend_config(), engine)
    marker.set("starter")

    await _run_one(backend, "g1")

    assert engine.markers == ["starter"]
