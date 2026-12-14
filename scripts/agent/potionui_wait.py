import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import potionui_feed as feed

DEFAULT_STATE = Path.home() / ".potionui" / "agent-wait.cursor"
EXIT_CONFIG = 2


def read_cursor(path):
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def write_cursor(path, cursor):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(cursor, encoding="utf-8")
    os.replace(temporary, path)


def fresh_cursor(config):
    backoff = feed.BACKOFF_START
    while True:
        try:
            status, body = feed.fetch(config)
        except feed.FeedUnavailable:
            time.sleep(backoff)
            backoff = min(backoff * 2, feed.BACKOFF_MAX)
            continue
        if status == 200 and body.get("cursor"):
            return body["cursor"]
        if status in (401, 403):
            raise feed.ConfigError(feed.error_message(status, body))
        time.sleep(backoff)
        backoff = min(backoff * 2, feed.BACKOFF_MAX)


def wait_for_items(config, state, timeout=None, sleep=time.sleep, clock=time.monotonic):
    cursor = read_cursor(state)
    if cursor is None:
        cursor = fresh_cursor(config)
        write_cursor(state, cursor)
    deadline = None if timeout is None else clock() + timeout
    backoff = feed.BACKOFF_START
    while True:
        wait = feed.LONG_POLL_SECONDS
        if deadline is not None:
            remaining = deadline - clock()
            if remaining <= 0:
                return []
            wait = max(1, min(wait, int(remaining)))
        started = clock()
        try:
            status, body = feed.fetch(config, after=cursor, wait=wait)
        except feed.FeedUnavailable:
            sleep(backoff)
            backoff = min(backoff * 2, feed.BACKOFF_MAX)
            continue
        if status == 200:
            backoff = feed.BACKOFF_START
            cursor = body.get("cursor") or cursor
            items = body.get("items") or []
            write_cursor(state, cursor)
            if items:
                return items
            if clock() - started < feed.MIN_EMPTY_POLL_SECONDS:
                sleep(feed.MIN_EMPTY_POLL_SECONDS)
            continue
        if status in (401, 403):
            raise feed.ConfigError(feed.error_message(status, body))
        if status == 400 and feed.error_code(body) == "invalid_cursor":
            cursor = fresh_cursor(config)
            write_cursor(state, cursor)
            continue
        sleep(backoff)
        backoff = min(backoff * 2, feed.BACKOFF_MAX)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Wait until one of your PotionUI generations finishes.")
    parser.add_argument("--state", default=str(DEFAULT_STATE), help="file that remembers where the last run stopped")
    parser.add_argument("--timeout", type=float, default=None, help="give up quietly after this many seconds")
    args = parser.parse_args(argv)
    try:
        config = feed.Config.from_env()
        items = wait_for_items(config, args.state, args.timeout)
    except feed.ConfigError as error:
        feed.log(str(error))
        return EXIT_CONFIG
    except KeyboardInterrupt:
        return 130
    for item in items:
        print(feed.describe_item(item), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
