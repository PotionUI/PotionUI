import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

AGENT_DIR = Path(__file__).resolve().parents[2] / "scripts" / "agent"


sys.path.insert(0, str(AGENT_DIR))

import potionui_channel as channel
import potionui_feed as feed
import potionui_wait as wait_script

ITEM = {
    "generation_id": "01JABC",
    "status": "completed",
    "completed_at": "2026-01-01 10:00:00",
    "preset_id": "p1",
    "preset_name": "Krea-2",
    "mode": "txt2img",
    "outputs": 4,
    "error": None,
}


class FakeFeed:
    def __init__(self, responses, sticky=(200, {"items": [], "cursor": "c-last"})):
        self.responses = list(responses)
        self.sticky = sticky
        self.requests = []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                owner.requests.append(
                    {
                        "path": parsed.path,
                        "query": {key: values[0] for key, values in parse_qs(parsed.query).items()},
                        "authorization": self.headers.get("Authorization"),
                    }
                )
                status, body = owner.responses.pop(0) if owner.responses else owner.sticky
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                return None

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_feed():
    servers = []

    def make(responses, **kwargs):
        server = FakeFeed(responses, **kwargs)
        servers.append(server)
        return server

    yield make
    for server in servers:
        server.close()


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    monkeypatch.setattr(feed, "BACKOFF_START", 0.05)
    monkeypatch.setattr(feed, "BACKOFF_MAX", 0.1)
    monkeypatch.setattr(feed, "MIN_EMPTY_POLL_SECONDS", 0.05)


def config_for(server):
    return feed.Config(server.url, "pui_secret")


class TestConfig:
    def test_a_missing_key_is_a_config_error(self):
        with pytest.raises(feed.ConfigError):
            feed.Config.from_env({})

    def test_the_url_defaults_to_the_local_backend_and_loses_a_trailing_slash(self):
        assert feed.Config.from_env({"POTIONUI_API_KEY": "k"}).url == "http://localhost:26730"
        assert feed.Config.from_env({"POTIONUI_API_KEY": "k", "POTIONUI_URL": "https://x.example/"}).url == "https://x.example"

    def test_a_url_without_a_scheme_is_refused(self):
        with pytest.raises(feed.ConfigError):
            feed.Config.from_env({"POTIONUI_API_KEY": "k", "POTIONUI_URL": "localhost:26730"})

    def test_the_ca_file_is_carried(self):
        config = feed.Config.from_env({"POTIONUI_API_KEY": "k", "POTIONUI_CA_FILE": "/tmp/ca.pem"})

        assert config.ca_file == "/tmp/ca.pem"


class TestFormatting:
    def test_an_item_is_one_line_with_preset_and_outputs(self):
        assert feed.describe_item(ITEM) == "generation 01JABC completed preset=Krea-2 outputs=4"

    def test_a_failure_carries_its_error_on_the_same_line(self):
        line = feed.describe_item({**ITEM, "status": "failed", "outputs": 0, "error": "Out of\nmemory"})

        assert line == "generation 01JABC failed preset=Krea-2 outputs=0 error=Out of memory"

    def test_the_url_carries_only_the_parameters_asked_for(self):
        config = feed.Config("http://h", "k")

        assert feed.feed_url(config) == "http://h/api/generations/finished"
        assert feed.feed_url(config, after="abc", wait=300, push=True) == (
            "http://h/api/generations/finished?after=abc&wait=300&push=true"
        )


class TestCursorState:
    def test_the_cursor_round_trips_and_leaves_no_temporary_file(self, tmp_path):
        state = tmp_path / "nested" / "cursor"

        wait_script.write_cursor(state, "abc")

        assert wait_script.read_cursor(state) == "abc"
        assert [path.name for path in state.parent.iterdir()] == ["cursor"]

    def test_a_missing_or_empty_state_reads_as_no_cursor(self, tmp_path):
        assert wait_script.read_cursor(tmp_path / "none") is None
        (tmp_path / "empty").write_text("  \n", encoding="utf-8")
        assert wait_script.read_cursor(tmp_path / "empty") is None


class TestWaitScript:
    def test_it_starts_from_now_then_long_polls_and_saves_the_new_cursor(self, fake_feed, tmp_path):
        server = fake_feed(
            [
                (200, {"items": [], "cursor": "c0"}),
                (200, {"items": [ITEM], "cursor": "c1"}),
            ]
        )
        state = tmp_path / "cursor"

        items = wait_script.wait_for_items(config_for(server), state)

        assert [item["generation_id"] for item in items] == ["01JABC"]
        assert wait_script.read_cursor(state) == "c1"
        first, second = server.requests
        assert first["query"] == {}
        assert second["query"] == {"after": "c0", "wait": "300"}
        assert second["authorization"] == "Bearer pui_secret"

    def test_it_resumes_from_the_saved_cursor_without_asking_for_now(self, fake_feed, tmp_path):
        server = fake_feed([(200, {"items": [ITEM], "cursor": "c9"})])
        state = tmp_path / "cursor"
        wait_script.write_cursor(state, "c5")

        wait_script.wait_for_items(config_for(server), state)

        assert [request["query"].get("after") for request in server.requests] == ["c5"]

    def test_empty_answers_keep_it_waiting_until_the_timeout(self, fake_feed, tmp_path):
        server = fake_feed([(200, {"items": [], "cursor": "c0"})])

        started = time.monotonic()
        items = wait_script.wait_for_items(config_for(server), tmp_path / "cursor", timeout=1)

        assert items == []
        assert 0.9 <= time.monotonic() - started < 5
        assert len(server.requests) > 2

    def test_a_server_error_is_retried_without_exiting(self, fake_feed, tmp_path):
        server = fake_feed(
            [
                (200, {"items": [], "cursor": "c0"}),
                (500, {"detail": "boom"}),
                (200, {"items": [ITEM], "cursor": "c1"}),
            ]
        )

        items = wait_script.wait_for_items(config_for(server), tmp_path / "cursor")

        assert len(items) == 1

    def test_an_unreachable_server_is_retried_until_it_answers(self, fake_feed, tmp_path):
        server = fake_feed([(200, {"items": [], "cursor": "c0"}), (200, {"items": [ITEM], "cursor": "c1"})])
        dead = feed.Config("http://127.0.0.1:9", "k")
        attempts = []
        real_fetch = feed.fetch

        def flaky(config, **kwargs):
            attempts.append(1)
            return real_fetch(dead if len(attempts) <= 2 else config, **kwargs)

        feed_fetch = feed.fetch
        feed.fetch = flaky
        try:
            items = wait_script.wait_for_items(config_for(server), tmp_path / "cursor")
        finally:
            feed.fetch = feed_fetch

        assert len(items) == 1
        assert len(attempts) >= 3

    def test_a_refused_key_is_a_config_error(self, fake_feed, tmp_path):
        server = fake_feed([], sticky=(401, {"detail": {"error": "invalid_api_key", "message": "Bad key"}}))

        with pytest.raises(feed.ConfigError, match="Bad key"):
            wait_script.wait_for_items(config_for(server), tmp_path / "cursor")

    def test_a_rejected_cursor_restarts_from_now(self, fake_feed, tmp_path):
        server = fake_feed(
            [
                (400, {"detail": "The cursor is not valid.", "code": "invalid_cursor"}),
                (200, {"items": [], "cursor": "fresh"}),
                (200, {"items": [ITEM], "cursor": "c2"}),
            ]
        )
        state = tmp_path / "cursor"
        wait_script.write_cursor(state, "stale")

        items = wait_script.wait_for_items(config_for(server), state)

        assert len(items) == 1
        assert [request["query"].get("after") for request in server.requests] == ["stale", None, "fresh"]

    def test_the_command_prints_one_line_per_item_and_exits_zero(self, fake_feed, tmp_path):
        server = fake_feed([(200, {"items": [], "cursor": "c0"}), (200, {"items": [ITEM], "cursor": "c1"})])

        result = subprocess.run(
            [sys.executable, str(AGENT_DIR / "potionui_wait.py"), "--state", str(tmp_path / "cursor")],
            env={**os.environ, "POTIONUI_URL": server.url, "POTIONUI_API_KEY": "pui_secret"},
            capture_output=True, text=True, timeout=60,
        )

        assert result.returncode == 0
        assert result.stdout.strip() == "generation 01JABC completed preset=Krea-2 outputs=4"

    def test_the_command_exits_two_with_a_message_when_the_key_is_missing(self, tmp_path):
        environment = {key: value for key, value in os.environ.items() if key != "POTIONUI_API_KEY"}

        result = subprocess.run(
            [sys.executable, str(AGENT_DIR / "potionui_wait.py"), "--state", str(tmp_path / "cursor")],
            env=environment, capture_output=True, text=True, timeout=60,
        )

        assert result.returncode == 2
        assert result.stdout == ""
        assert "POTIONUI_API_KEY" in result.stderr


class TestChannelProtocol:
    def test_initialize_declares_the_channel_capability_at_the_supported_revision(self):
        reply = channel.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2026-07-28"}}
        )

        result = reply["result"]
        assert reply["id"] == 1
        assert result["protocolVersion"] == "2025-06-18"
        assert result["capabilities"] == {"experimental": {"claude/channel": {}}}
        assert result["serverInfo"] == {"name": "potionui-channel", "version": "1"}
        assert "get_generation_results" in result["instructions"]

    def test_ping_tools_list_and_unknown_methods(self):
        assert channel.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}
        assert channel.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"] == {"tools": []}
        unknown = channel.handle_message({"jsonrpc": "2.0", "id": 4, "method": "resources/list"})
        assert unknown["error"]["code"] == -32601
        assert unknown["id"] == 4

    def test_notifications_get_no_reply(self):
        assert channel.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        assert channel.handle_message({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}) is None

    def test_meta_keys_keep_only_letters_digits_and_underscores(self):
        assert channel.meta_key("generation_id") == "generation_id"
        assert channel.meta_key("preset-name.x y") == "preset_name_x_y"
        assert channel.meta_key("") == "_"

    def test_a_finished_generation_becomes_a_channel_notification(self):
        message = channel.channel_notification(ITEM)

        assert message == {
            "jsonrpc": "2.0",
            "method": "notifications/claude/channel",
            "params": {
                "content": "Generation 01JABC completed (preset Krea-2, 4 outputs)",
                "meta": {"generation_id": "01JABC", "status": "completed", "preset": "Krea-2"},
            },
        }
        assert "id" not in message

    def test_a_failure_puts_the_error_in_the_content(self):
        text = channel.channel_notification({**ITEM, "status": "failed", "outputs": 0, "error": "Out of memory"})[
            "params"
        ]["content"]

        assert text == "Generation 01JABC failed (preset Krea-2, 0 outputs): Out of memory"

    def test_one_output_is_singular(self):
        assert "1 output)" in channel.summary({**ITEM, "outputs": 1})


class CollectingOutput:
    def __init__(self):
        self.messages = []

    def send(self, message):
        self.messages.append(message)


class TestPoller:
    def poll_until(self, poller, predicate, seconds=20):
        thread = threading.Thread(target=poller.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not predicate():
            time.sleep(0.05)
        poller._stop.set()
        thread.join(timeout=10)

    def test_it_starts_from_now_with_push_set_and_forwards_new_items(self, fake_feed, tmp_path):
        server = fake_feed(
            [(200, {"items": [], "cursor": "c0"}), (200, {"items": [ITEM], "cursor": "c1"})],
            sticky=(200, {"items": [], "cursor": "c1"}),
        )
        output = CollectingOutput()
        state = tmp_path / "cursor"
        poller = channel.Poller(config_for(server), output, str(state))

        self.poll_until(poller, lambda: bool(output.messages))

        assert [m["params"]["meta"]["generation_id"] for m in output.messages] == ["01JABC"]
        assert server.requests[0]["query"] == {"push": "true"}
        assert server.requests[1]["query"] == {"after": "c0", "wait": "300", "push": "true"}
        assert wait_script.read_cursor(state) == "c1"

    def test_a_disabled_push_is_reported_once_and_nothing_is_sent(self, fake_feed, capsys):
        server = fake_feed([], sticky=(403, {"detail": "off", "code": "push_disabled"}))
        output = CollectingOutput()
        poller = channel.Poller(config_for(server), output)

        self.poll_until(poller, lambda: len(server.requests) >= 1, seconds=5)
        time.sleep(0.3)
        poller._stop.set()

        assert output.messages == []
        assert capsys.readouterr().err.count("push is turned off") == 1
        assert len(server.requests) == 1


class TestChannelProcess:
    def test_the_script_answers_initialize_and_pushes_a_finished_generation(self, fake_feed):
        server = fake_feed([(200, {"items": [], "cursor": "c0"}), (200, {"items": [ITEM], "cursor": "c1"})])
        process = subprocess.Popen(
            [sys.executable, str(AGENT_DIR / "potionui_channel.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
            env={**os.environ, "POTIONUI_URL": server.url, "POTIONUI_API_KEY": "pui_secret"},
        )
        watchdog = threading.Timer(30, process.kill)
        watchdog.start()
        try:
            process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n")
            process.stdin.flush()
            reply = json.loads(process.stdout.readline())
            process.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
            process.stdin.flush()
            pushed = json.loads(process.stdout.readline())
        finally:
            watchdog.cancel()
            process.stdin.close()
            process.terminate()
            process.wait(timeout=10)

        assert reply["id"] == 1
        assert reply["result"]["capabilities"]["experimental"] == {"claude/channel": {}}
        assert reply["result"]["protocolVersion"] == "2025-06-18"
        assert pushed["method"] == "notifications/claude/channel"
        assert pushed["params"]["meta"] == {"generation_id": "01JABC", "status": "completed", "preset": "Krea-2"}
        assert pushed["params"]["content"].startswith("Generation 01JABC completed")
        assert server.requests[0]["query"] == {"push": "true"}

    def test_nothing_is_polled_before_the_client_says_it_is_initialized(self, fake_feed):
        server = fake_feed([])
        process = subprocess.Popen(
            [sys.executable, str(AGENT_DIR / "potionui_channel.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
            env={**os.environ, "POTIONUI_URL": server.url, "POTIONUI_API_KEY": "pui_secret"},
        )
        try:
            process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n")
            process.stdin.flush()
            assert json.loads(process.stdout.readline())["result"] == {}
            time.sleep(0.5)
        finally:
            process.stdin.close()
            process.wait(timeout=10)

        assert server.requests == []
