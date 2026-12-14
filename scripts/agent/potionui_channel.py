import argparse
import json
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import potionui_feed as feed

PROTOCOL_VERSION = "2025-06-18"
SERVER_NAME = "potionui-channel"
INSTRUCTIONS = (
    'Events from PotionUI arrive as <channel source="potionui-channel"> tags, one per finished generation, '
    "with generation_id and status attributes. Use the PotionUI MCP tools (get_generation_results) to fetch "
    "the outputs of a generation."
)
PUSH_RECHECK_SECONDS = 60.0
_META_UNSAFE = re.compile(r"[^A-Za-z0-9_]")


def initialize_result():
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {"experimental": {"claude/channel": {}}},
        "serverInfo": {"name": SERVER_NAME, "version": "1"},
        "instructions": INSTRUCTIONS,
    }


def meta_key(name):
    cleaned = _META_UNSAFE.sub("_", str(name))
    return cleaned or "_"


def summary(item):
    generation_id = item.get("generation_id", "?")
    status = item.get("status", "finished")
    details = []
    name = item.get("preset_name") or item.get("preset_id")
    if name:
        details.append("preset " + feed.one_line(name))
    outputs = item.get("outputs")
    if outputs is not None:
        details.append(f"{outputs} output{'' if outputs == 1 else 's'}")
    text = f"Generation {generation_id} {status}"
    if details:
        text += f" ({', '.join(details)})"
    if status == "failed" and item.get("error"):
        text += ": " + feed.one_line(item["error"])
    return text


def channel_notification(item):
    meta = {"generation_id": item.get("generation_id", ""), "status": item.get("status", "")}
    name = item.get("preset_name") or item.get("preset_id")
    if name:
        meta["preset"] = feed.one_line(name)
    return {
        "jsonrpc": "2.0",
        "method": "notifications/claude/channel",
        "params": {
            "content": summary(item),
            "meta": {meta_key(key): str(value) for key, value in meta.items()},
        },
    }


def handle_message(message):
    if not isinstance(message, dict) or "method" not in message:
        return None
    if "id" not in message:
        return None
    request_id = message["id"]
    method = message["method"]
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": request_id, "result": initialize_result()}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": []}}
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


class Output:
    def __init__(self, stream):
        self._stream = stream
        self._lock = threading.Lock()

    def send(self, message):
        line = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()


def read_state(path):
    if not path:
        return None
    try:
        return Path(path).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def write_state(path, cursor):
    if not path:
        return
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(cursor, encoding="utf-8")
        temporary.replace(target)
    except OSError as error:
        feed.log(f"could not save the cursor: {error}")


class Poller:
    def __init__(self, config, output, state=None, stop=None):
        self._config = config
        self._output = output
        self._state = state
        self._stop = stop or threading.Event()
        self._announced_disabled = False

    def _pause(self, seconds):
        self._stop.wait(seconds)

    def run(self):
        cursor = read_state(self._state)
        backoff = feed.BACKOFF_START
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                if cursor is None:
                    status, body = feed.fetch(self._config, push=True)
                else:
                    status, body = feed.fetch(self._config, after=cursor, wait=feed.LONG_POLL_SECONDS, push=True)
            except feed.FeedUnavailable as error:
                feed.log(f"feed unavailable, retrying: {error}")
                self._pause(backoff)
                backoff = min(backoff * 2, feed.BACKOFF_MAX)
                continue
            if status == 200:
                backoff = feed.BACKOFF_START
                self._announced_disabled = False
                new_cursor = body.get("cursor") or cursor
                for item in body.get("items") or []:
                    self._output.send(channel_notification(item))
                polled = cursor is not None
                if new_cursor != cursor:
                    cursor = new_cursor
                    write_state(self._state, cursor)
                if polled and not body.get("items") and time.monotonic() - started < feed.MIN_EMPTY_POLL_SECONDS:
                    self._pause(feed.MIN_EMPTY_POLL_SECONDS)
                continue
            if status == 403 and feed.error_code(body) == "push_disabled":
                if not self._announced_disabled:
                    feed.log("push is turned off in PotionUI (Settings, MCP); checking again every 60 seconds")
                    self._announced_disabled = True
                self._pause(PUSH_RECHECK_SECONDS)
                continue
            if status in (401, 403):
                feed.log(feed.error_message(status, body) + "; checking again in 60 seconds")
                self._pause(PUSH_RECHECK_SECONDS)
                continue
            if status == 400 and feed.error_code(body) == "invalid_cursor":
                cursor = None
                continue
            feed.log(feed.error_message(status, body) + "; retrying")
            self._pause(backoff)
            backoff = min(backoff * 2, feed.BACKOFF_MAX)


def serve(stdin, output, poller_factory):
    started = False
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            output.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            continue
        if isinstance(message, dict) and message.get("method") == "notifications/initialized" and not started:
            started = True
            threading.Thread(target=poller_factory().run, name="potionui-feed", daemon=True).start()
            continue
        reply = handle_message(message)
        if reply is not None:
            output.send(reply)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Push finished PotionUI generations into a Claude Code session.")
    parser.add_argument("--state", default=None, help="optional file that remembers the feed cursor across restarts")
    args = parser.parse_args(argv)
    try:
        config = feed.Config.from_env()
    except feed.ConfigError as error:
        feed.log(str(error))
        return 2
    output = Output(sys.stdout)
    serve(sys.stdin, output, lambda: Poller(config, output, args.state))
    return 0


if __name__ == "__main__":
    sys.exit(main())
