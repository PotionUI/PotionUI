import json
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_URL = "http://localhost:26730"
FEED_PATH = "/api/generations/finished"
LONG_POLL_SECONDS = 300
HTTP_MARGIN_SECONDS = 30
MIN_EMPTY_POLL_SECONDS = 1.0
BACKOFF_START = 2.0
BACKOFF_MAX = 30.0


class ConfigError(Exception):
    pass


class FeedUnavailable(Exception):
    pass


class Config:
    def __init__(self, url, api_key, ca_file=None):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.ca_file = ca_file

    @classmethod
    def from_env(cls, environ=None):
        environ = os.environ if environ is None else environ
        api_key = (environ.get("POTIONUI_API_KEY") or "").strip()
        if not api_key:
            raise ConfigError("POTIONUI_API_KEY is not set. Create an API key with the read permission in PotionUI.")
        url = (environ.get("POTIONUI_URL") or DEFAULT_URL).strip()
        if not url.lower().startswith(("http://", "https://")):
            raise ConfigError("POTIONUI_URL must start with http:// or https://")
        return cls(url, api_key, (environ.get("POTIONUI_CA_FILE") or "").strip() or None)


def feed_url(config, after=None, wait=0, limit=None, push=False):
    params = []
    if after is not None:
        params.append(("after", after))
    if wait:
        params.append(("wait", str(int(wait))))
    if limit:
        params.append(("limit", str(int(limit))))
    if push:
        params.append(("push", "true"))
    query = urllib.parse.urlencode(params)
    return config.url + FEED_PATH + ("?" + query if query else "")


def _ssl_context(config):
    if not config.url.lower().startswith("https://"):
        return None
    return ssl.create_default_context(cafile=config.ca_file)


def fetch(config, after=None, wait=0, limit=None, push=False):
    request = urllib.request.Request(
        feed_url(config, after, wait, limit, push),
        headers={"Authorization": "Bearer " + config.api_key, "Accept": "application/json"},
    )
    timeout = (wait or 0) + HTTP_MARGIN_SECONDS
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=_ssl_context(config)) as response:
            return response.status, _json(response.read())
    except urllib.error.HTTPError as error:
        try:
            return error.code, _json(error.read())
        finally:
            error.close()
    except (urllib.error.URLError, OSError, ssl.SSLError) as error:
        raise FeedUnavailable(str(error))


def _json(raw):
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise FeedUnavailable("the server did not answer with JSON")
    return body if isinstance(body, dict) else {}


def error_code(body):
    code = body.get("code")
    if code:
        return str(code)
    detail = body.get("detail")
    if isinstance(detail, dict):
        return str(detail.get("error") or detail.get("code") or "")
    return ""


def error_message(status, body):
    detail = body.get("detail")
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("error")
    return f"HTTP {status}: {detail or body.get('message') or 'request refused'}"


def one_line(value):
    return " ".join(str(value).split())


def describe_item(item):
    parts = [f"generation {item.get('generation_id', '?')} {item.get('status', '?')}"]
    if item.get("preset_name") or item.get("preset_id"):
        parts.append("preset=" + one_line(item.get("preset_name") or item.get("preset_id")))
    if item.get("outputs") is not None:
        parts.append(f"outputs={item['outputs']}")
    if item.get("error"):
        parts.append("error=" + one_line(item["error"]))
    return " ".join(parts)


def log(message):
    print(message, file=sys.stderr, flush=True)
