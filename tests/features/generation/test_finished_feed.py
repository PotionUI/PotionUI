import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.features.generation import finished_feed as finished_feed_module
from src.features.generation.finished_feed import FeedBusy, FeedCursor, FinishedFeed
from src.features.generation.finished_repository import FinishedGenerationRepository
from src.features.generation.finished_routes import build_router
from src.features.generation.status_tracker import GenerationState, GenerationStatusTracker
from src.features.mcp.push import McpPushSwitch
from src.platform.database import get_cursor
from tests.features.api_keys.conftest import keys_db, stack, world

SECRET_PROMPT = "a private prompt that must never reach an agent"


def finish(generation_id, user_id, completed_at, status="completed", error=None, preset="p1", mode="txt2img"):
    with get_cursor() as cursor:
        cursor.execute("PRAGMA foreign_keys = OFF")
        cursor.execute(
            "INSERT INTO generations (id, preset_id, preset_version, form_data, user_id, status, progress, mode, "
            "completed_at, error_user_message) VALUES (?, ?, '1', ?, ?, ?, 1, ?, ?, ?)",
            (generation_id, preset, f'{{"prompt": "{SECRET_PROMPT}"}}', user_id, status, mode, completed_at, error),
        )


def attach(generation_id, count, final=True):
    with get_cursor() as cursor:
        cursor.execute("PRAGMA foreign_keys = OFF")
        for index in range(count):
            file_id = f"{generation_id}-f{index}-{int(final)}"
            cursor.execute(
                "INSERT INTO files (id, file_path, file_type, is_final) VALUES (?, ?, 'image', ?)",
                (file_id, f"{file_id}.png", int(final)),
            )
            cursor.execute(
                "INSERT INTO generation_files (id, generation_id, file_id) VALUES (?, ?, ?)",
                (f"gf-{file_id}", generation_id, file_id),
            )


@pytest.fixture
def tracker():
    return GenerationStatusTracker()


@pytest.fixture
def feed_app(world, tracker):
    push = McpPushSwitch(world.stack.settings)
    feed = FinishedFeed(
        tracker,
        FinishedGenerationRepository(),
        push.effective,
        lambda preset_id: {"p1": "Krea-2"}.get(preset_id),
    )
    container = SimpleNamespace(finished_feed=feed, mcp_push=push)
    app = FastAPI()
    app.include_router(build_router(container))
    world.feed = feed
    world.push = push
    world.http = TestClient(app, raise_server_exceptions=False)
    return world


def get(world, name="alice", **params):
    return world.http.get("/api/generations/finished", params=params, headers=world.session(name))


def start_cursor(world, name="alice"):
    return get(world, name).json()["cursor"]


class TestStartingPoint:
    def test_without_a_cursor_it_answers_now_and_replays_no_history(self, feed_app):
        finish("g1", feed_app.alice.id, "2026-01-01 10:00:00")

        first = get(feed_app)

        assert first.status_code == 200
        body = first.json()
        assert body["items"] == []
        again = get(feed_app, after=body["cursor"])
        assert again.json()["items"] == []
        assert again.json()["cursor"] == body["cursor"]

    def test_an_account_with_nothing_finished_still_gets_a_usable_cursor(self, feed_app):
        cursor = start_cursor(feed_app)
        finish("g1", feed_app.alice.id, "2026-01-01 10:00:00")

        items = get(feed_app, after=cursor).json()["items"]

        assert [item["generation_id"] for item in items] == ["g1"]


class TestItems:
    def test_a_finished_generation_is_described_without_its_prompt(self, feed_app):
        cursor = start_cursor(feed_app)
        finish("g1", feed_app.alice.id, "2026-01-01 10:00:00", mode="img2img")
        attach("g1", 2)
        attach("g1", 3, final=False)

        response = get(feed_app, after=cursor)

        assert SECRET_PROMPT not in response.text
        assert response.json()["items"] == [
            {
                "generation_id": "g1",
                "status": "completed",
                "completed_at": "2026-01-01 10:00:00",
                "preset_id": "p1",
                "preset_name": "Krea-2",
                "mode": "img2img",
                "outputs": 2,
                "error": None,
            }
        ]

    def test_failed_and_cancelled_generations_are_reported_with_the_user_facing_error(self, feed_app):
        cursor = start_cursor(feed_app)
        finish("g1", feed_app.alice.id, "2026-01-01 10:00:00", status="failed", error="Out of memory")
        finish("g2", feed_app.alice.id, "2026-01-01 10:00:01", status="cancelled")
        finish("g3", feed_app.alice.id, "2026-01-01 10:00:02", status="running")

        items = get(feed_app, after=cursor).json()["items"]

        assert [(i["generation_id"], i["status"], i["error"]) for i in items] == [
            ("g1", "failed", "Out of memory"),
            ("g2", "cancelled", None),
        ]


class TestScopeToTheCaller:
    def test_another_users_generations_never_appear(self, feed_app):
        alice_cursor = start_cursor(feed_app, "alice")
        finish("mine", feed_app.alice.id, "2026-01-01 10:00:00")
        finish("theirs", feed_app.bob.id, "2026-01-01 10:00:01")

        assert [i["generation_id"] for i in get(feed_app, "alice", after=alice_cursor).json()["items"]] == ["mine"]
        bob_cursor = FeedCursor().encode()
        assert [i["generation_id"] for i in get(feed_app, "bob", after=bob_cursor).json()["items"]] == ["theirs"]


class TestOrderingAndPaging:
    def test_rows_come_back_oldest_first_with_ties_broken_by_id(self, feed_app):
        cursor = start_cursor(feed_app)
        finish("b", feed_app.alice.id, "2026-01-01 10:00:05")
        finish("a", feed_app.alice.id, "2026-01-01 10:00:05")
        finish("z", feed_app.alice.id, "2026-01-01 10:00:01")

        items = get(feed_app, after=cursor).json()["items"]

        assert [i["generation_id"] for i in items] == ["z", "a", "b"]

    def test_a_job_finishing_in_the_same_second_with_a_lower_id_is_not_lost(self, feed_app):
        cursor = start_cursor(feed_app)
        finish("m", feed_app.alice.id, "2026-01-01 10:00:05")
        first = get(feed_app, after=cursor).json()
        finish("c", feed_app.alice.id, "2026-01-01 10:00:05")

        second = get(feed_app, after=first["cursor"]).json()

        assert [i["generation_id"] for i in first["items"]] == ["m"]
        assert [i["generation_id"] for i in second["items"]] == ["c"]
        assert get(feed_app, after=second["cursor"]).json()["items"] == []

    def test_a_limit_pages_through_without_repeats_or_gaps(self, feed_app):
        cursor = start_cursor(feed_app)
        for index in range(5):
            finish(f"g{index}", feed_app.alice.id, "2026-01-01 10:00:00" if index < 3 else "2026-01-01 10:00:01")

        seen = []
        for _ in range(4):
            page = get(feed_app, after=cursor, limit=2).json()
            seen += [i["generation_id"] for i in page["items"]]
            cursor = page["cursor"]

        assert seen == ["g0", "g1", "g2", "g3", "g4"]

    def test_the_limit_is_capped(self, feed_app):
        assert get(feed_app, after=FeedCursor().encode(), limit=101).status_code == 422


class TestCursorValidation:
    @pytest.mark.parametrize("token", ["!!!", "bm90LWEtY3Vyc29y", "fGJhZCBpZCE", "bm90LWEtdGltZXxnMQ"])
    def test_a_malformed_cursor_is_a_400(self, feed_app, token):
        response = get(feed_app, after=token)

        assert response.status_code == 400
        assert response.json()["code"] == "invalid_cursor"


class TestWaiting:
    def test_a_wait_returns_the_moment_a_generation_finishes(self, feed_app, tracker):
        cursor = start_cursor(feed_app)
        with get_cursor() as db_cursor:
            db_cursor.execute("PRAGMA foreign_keys = OFF")
            db_cursor.execute(
                "INSERT INTO generations (id, preset_id, preset_version, form_data, user_id, status, progress, mode) "
                "VALUES ('live', 'p1', '1', '{}', ?, 'running', 0, 'txt2img')",
                (feed_app.alice.id,),
            )
        tracker.create("live", preset_id="p1", user_id=feed_app.alice.id)
        timer = threading.Timer(0.4, lambda: tracker.transition("live", GenerationState.COMPLETED))
        timer.start()

        started = time.monotonic()
        response = get(feed_app, after=cursor, wait=20)
        elapsed = time.monotonic() - started
        timer.join()

        assert [i["generation_id"] for i in response.json()["items"]] == ["live"]
        assert elapsed < 3

    def test_a_wait_with_nothing_finishing_times_out_empty(self, feed_app):
        cursor = start_cursor(feed_app)

        started = time.monotonic()
        response = get(feed_app, after=cursor, wait=1)

        assert response.status_code == 200
        assert response.json()["items"] == []
        assert response.json()["cursor"] == cursor
        assert time.monotonic() - started >= 0.9

    def test_another_users_finish_does_not_end_the_wait_with_items(self, feed_app, tracker):
        cursor = start_cursor(feed_app)
        finish("theirs", feed_app.bob.id, "2026-01-01 10:00:00")
        tracker.create("theirs", user_id=feed_app.bob.id)
        timer = threading.Timer(0.3, lambda: tracker.transition("theirs", GenerationState.COMPLETED))
        timer.start()

        response = get(feed_app, after=cursor, wait=1)
        timer.join()

        assert response.json()["items"] == []

    def test_waits_beyond_the_cap_are_refused_with_429(self, feed_app, monkeypatch):
        monkeypatch.setattr(finished_feed_module, "MAX_CONCURRENT_WAITS", 1)
        cursor = start_cursor(feed_app)
        holder = threading.Thread(target=lambda: get(feed_app, after=cursor, wait=2))
        holder.start()
        time.sleep(0.5)

        response = get(feed_app, after=cursor, wait=1)
        holder.join()

        assert response.status_code == 429
        assert response.json()["code"] == "too_many_waits"

    def test_a_released_wait_frees_its_slot(self, feed_app, monkeypatch):
        monkeypatch.setattr(finished_feed_module, "MAX_CONCURRENT_WAITS", 1)
        cursor = start_cursor(feed_app)

        assert get(feed_app, after=cursor, wait=1).status_code == 200
        assert get(feed_app, after=cursor, wait=1).status_code == 200

    def test_a_disconnected_client_gives_up_its_wait(self, feed_app):
        cursor = FeedCursor.decode(start_cursor(feed_app))

        async def run():
            async def gone():
                return True

            started = time.monotonic()
            result = await feed_app.feed.poll(feed_app.alice.id, cursor, 30, 20, gone)
            return result, time.monotonic() - started

        (items, _), elapsed = asyncio.run(run())

        assert items == []
        assert elapsed < 5

    def test_the_wait_cap_is_enforced_per_user(self, feed_app, monkeypatch):
        monkeypatch.setattr(finished_feed_module, "MAX_CONCURRENT_WAITS", 1)
        cursor = FeedCursor()

        async def run():
            first = asyncio.create_task(feed_app.feed.poll(feed_app.alice.id, cursor, 1, 20))
            await asyncio.sleep(0.2)
            other = await feed_app.feed.poll(feed_app.bob.id, cursor, 0.2, 20)
            with pytest.raises(FeedBusy):
                await feed_app.feed.poll(feed_app.alice.id, cursor, 1, 20)
            await first
            return other

        assert asyncio.run(run())[0] == []


class TestPushFlag:
    def test_push_is_refused_before_waiting_when_it_is_off_for_the_user(self, feed_app):
        cursor = start_cursor(feed_app)

        started = time.monotonic()
        response = get(feed_app, after=cursor, wait=30, push="true")

        assert response.status_code == 403
        assert response.json()["code"] == "push_disabled"
        assert time.monotonic() - started < 5

    def test_push_is_refused_when_the_administrator_forbids_it(self, feed_app):
        feed_app.push.set_enabled(feed_app.alice.id, True)
        feed_app.push.set_allowed(False)

        assert get(feed_app, after=FeedCursor().encode(), push="true").status_code == 403

    def test_push_works_once_the_user_switches_it_on(self, feed_app):
        feed_app.push.set_enabled(feed_app.alice.id, True)
        cursor = start_cursor(feed_app)
        finish("g1", feed_app.alice.id, "2026-01-01 10:00:00")

        response = get(feed_app, after=cursor, push="true")

        assert response.status_code == 200
        assert [i["generation_id"] for i in response.json()["items"]] == ["g1"]

    def test_pull_is_always_allowed(self, feed_app):
        feed_app.push.set_allowed(False)

        assert get(feed_app, after=start_cursor(feed_app)).status_code == 200


class TestApiKeys:
    def test_a_key_with_the_read_scope_can_poll_its_owners_feed(self, feed_app):
        _, secret = feed_app.mint(feed_app.alice, scopes=("read",))
        cursor = feed_app.http.get("/api/generations/finished", headers=feed_app.bearer(secret)).json()["cursor"]
        finish("g1", feed_app.alice.id, "2026-01-01 10:00:00")
        finish("g2", feed_app.bob.id, "2026-01-01 10:00:01")

        response = feed_app.http.get(
            "/api/generations/finished", params={"after": cursor}, headers=feed_app.bearer(secret)
        )

        assert [i["generation_id"] for i in response.json()["items"]] == ["g1"]

    def test_a_key_without_the_read_scope_is_refused(self, feed_app):
        _, secret = feed_app.mint(feed_app.alice, scopes=("generate",))

        response = feed_app.http.get("/api/generations/finished", headers=feed_app.bearer(secret))

        assert response.status_code == 403

    def test_no_credentials_is_a_401(self, feed_app):
        assert feed_app.http.get("/api/generations/finished").status_code == 401
