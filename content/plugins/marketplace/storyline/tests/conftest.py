import importlib
import sys
from pathlib import Path

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]

for _key in list(sys.modules):
    if _key.split(".", 1)[0] in ("backend", "hooks"):
        del sys.modules[_key]

if str(PLUGIN_ROOT) in sys.path:
    sys.path.remove(str(PLUGIN_ROOT))
sys.path.insert(0, str(PLUGIN_ROOT))

importlib.invalidate_caches()
import backend


@pytest.fixture
def plugin_db(tmp_path):
    from src.plugin_api import scratch_database, use_database

    from backend.tables import create_tables

    with use_database(scratch_database(tmp_path / "test.sqlite", core_schema=False)) as database:
        create_tables()
        yield database


@pytest.fixture
def media(monkeypatch):
    from .fakes import FakeMedia

    fake = FakeMedia()
    fake.install(monkeypatch)
    return fake


@pytest.fixture
def pushes(monkeypatch):
    from .fakes import PushRecorder

    recorder = PushRecorder()
    recorder.install(monkeypatch)
    return recorder


@pytest.fixture
def notices(monkeypatch):
    from backend import core_bridge, events

    sent = []
    monkeypatch.setattr(core_bridge, "notify", lambda **kwargs: sent.append(kwargs))
    events.NOTIFIER.reset()
    yield sent
    events.NOTIFIER.reset()


@pytest.fixture
def people(monkeypatch):
    from backend import core_bridge

    from .fakes import People

    registry = People()
    monkeypatch.setattr(core_bridge, "get_user", lambda user_id: registry.user(user_id, "Ada" if user_id == "u1" else user_id))
    return registry


@pytest.fixture
def world(plugin_db, media, pushes, notices, people):
    from types import SimpleNamespace

    media.add_output("img1")
    media.add_output("img2")
    media.add_output("img3")
    media.add_output("img4")
    media.add_output("img5")
    media.add_output("vid1", kind="video")
    media.add_output("vid2", kind="video")
    yield SimpleNamespace(
        media=media, pushes=pushes, notices=notices, people=people, user=people.caller(), agent=people.agent(), db=plugin_db
    )
    pushes.close()
