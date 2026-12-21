from typing import Any, Dict, List

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from src.plugin_api.cloud_testing import TINY_PNG as PNG

KEY = "kling-test-key-TOPSECRET-0123456789abcdef"
MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64


class KlingFixture:
    def __init__(self) -> None:
        self.create_mode = "ok"
        self.poll_mode = "ok"
        self.account_mode = "ok"
        self.polls = 0
        self.requests: List[Dict[str, Any]] = []
        self.cdn_requests: List[Dict[str, Any]] = []
        self.api_url = ""
        self.cdn_url = ""

    def record(self, bucket: List[Dict[str, Any]], request: web.Request, body: Any = None) -> None:
        bucket.append({
            "method": request.method, "path": request.path, "query": dict(request.query),
            "headers": dict(request.headers), "body": body,
        })

    def clip(self, name: str = "clip.mp4") -> str:
        return f"{self.cdn_url}/files/{name}?sig=SIGNED"

    def finished(self, kind: str = "video", **extra: Any) -> Dict[str, Any]:
        output = {"type": "video", "id": "out-1", "url": self.clip(), "duration": "5.04"} if kind == "video" else None
        outputs = [output] if output else [
            {"type": "image", "url": self.clip("one.png")}, {"type": "image", "url": self.clip("two.png")},
        ]
        return {
            "id": "task-1", "status": "succeeded", "message": "", "outputs": outputs,
            "billing": [{"charge_type": "cash", "cash_type": "balance", "amount": "0.75", "currency": "USD", "list_price": "0.75"}],
            **extra,
        }

    def poll_script(self) -> List[Dict[str, Any]]:
        image = self.poll_mode.startswith("image")
        ready = self.finished("image" if image else "video")
        scripts = {
            "ok": [{"id": "task-1", "status": "submitted"}, {"id": "task-1", "status": "processing"}, ready],
            "image": [{"id": "task-1", "status": "processing"}, ready],
            "unit_billing": [{**ready, "billing": [{"charge_type": "unit", "amount": "3", "package_type": "video"}]}],
            "cny_billing": [{**ready, "billing": [{"charge_type": "cash", "amount": "5.5", "currency": "CNY"}]}],
            "two_billing": [{**ready, "billing": [
                {"charge_type": "cash", "amount": "0.50", "currency": "USD"}, {"charge_type": "cash", "amount": "0.25", "currency": "USD"},
            ]}],
            "no_billing": [{k: v for k, v in ready.items() if k != "billing"}],
            "no_url": [{**ready, "outputs": [{"type": "video", "id": "out-1"}]}],
            "failed": [{"id": "task-1", "status": "processing"}, {"id": "task-1", "status": "failed", "message": "the model crashed upstream"}],
            "moderated": [{"id": "task-1", "status": "submitted"},
                          {"id": "task-1", "status": "failed", "message": "Content triggered the platform risk control policy"}],
            "empty": [],
            "forever": [{"id": "task-1", "status": "processing"}],
            "key_in_message": [{"id": "task-1", "status": "failed", "message": f"bad key {KEY}"}],
        }
        return scripts[self.poll_mode]

    def error(self, code: int, message: str, status: int = 200, headers: Dict[str, str] = None) -> web.Response:
        return web.json_response({"code": code, "message": message, "request_id": "req-1"}, status=status, headers=headers or {})

    def authorized(self, request: web.Request) -> bool:
        return request.headers.get("Authorization") == f"Bearer {KEY}"

    async def create(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.record(self.requests, request, body)
        if not self.authorized(request):
            return self.error(1002, f"Authorization is invalid: {request.headers.get('Authorization', '')}", 401)
        mode = self.create_mode
        if mode == "ok":
            return web.json_response({"code": 0, "message": "", "request_id": "req-1", "data": {"id": "task-1", "status": "submitted"}})
        if mode == "no_id":
            return web.json_response({"code": 0, "message": "", "data": {"status": "submitted"}})
        if mode == "not_json_shape":
            return web.json_response(["nope"])
        if mode == "moderated":
            return self.error(1301, "Trigger the platform's content security policy")
        if mode == "pack_exhausted_200":
            return self.error(1102, "Resource pack exhausted")
        if mode == "pack_exhausted_429":
            return self.error(1102, "Resource pack exhausted", 429)
        if mode == "arrears":
            return self.error(1101, "Account in arrears")
        if mode == "abnormal":
            return self.error(1100, "Abnormal account status")
        if mode == "no_permission":
            return self.error(1103, "Unauthorized access to requested resource")
        if mode == "rate":
            return self.error(1302, "Too many requests", 429, {"Retry-After": "3"})
        if mode == "concurrency":
            return self.error(1303, "parallel task over resource pack limit")
        if mode == "invalid":
            return self.error(1201, "Invalid parameter: settings.duration", 400)
        if mode == "invalid_200":
            return self.error(1201, "Invalid parameter: settings.duration")
        if mode == "not_found":
            return self.error(1203, "model not found", 404)
        if mode == "down":
            return self.error(5001, "Server temporarily unavailable")
        if mode == "timeout":
            return self.error(5002, "Server internal timeout")
        if mode == "ip":
            return self.error(1305, "request IP not in whitelist", 403)
        if mode == "echo_key":
            return self.error(1201, f"bad header Bearer {KEY}")
        if mode == "unknown_code":
            return self.error(7777, "something new")
        if mode == "plain_500":
            return web.Response(status=500, text="boom")
        return self.error(1000, "unexpected", 401)

    async def tasks(self, request: web.Request) -> web.Response:
        self.record(self.requests, request)
        if not self.authorized(request):
            return self.error(1002, "Authorization is invalid", 401)
        script = self.poll_script()
        if not script:
            return web.json_response({"code": 0, "message": "", "data": []})
        step = script[min(self.polls, len(script) - 1)]
        self.polls += 1
        return web.json_response({"code": 0, "message": "", "request_id": "req-1", "data": [step]})

    async def account(self, request: web.Request) -> web.Response:
        self.record(self.requests, request)
        if not self.authorized(request) or self.account_mode == "auth":
            return self.error(1002, "Authorization is invalid", 401)
        return web.json_response({"code": 0, "message": "", "data": {"code": 0, "msg": "", "resource_pack_subscribe_infos": []}})

    async def cdn_file(self, request: web.Request) -> web.Response:
        self.record(self.cdn_requests, request)
        if request.match_info["name"].endswith(".png"):
            return web.Response(body=PNG, content_type="image/png")
        return web.Response(body=MP4, content_type="video/mp4")


@pytest.fixture
async def kling():
    state = KlingFixture()
    api = web.Application()
    api.router.add_get("/tasks", state.tasks)
    api.router.add_get("/account/costs", state.account)
    api.router.add_post("/{route}/{slug}", state.create)
    cdn = web.Application()
    cdn.router.add_get("/files/{name}", state.cdn_file)
    servers = [TestServer(app, host="127.0.0.1") for app in (api, cdn)]
    for server in servers:
        await server.start_server()
    state.api_url, state.cdn_url = (str(server.make_url("")).rstrip("/") for server in servers)
    try:
        yield state
    finally:
        for server in servers:
            await server.close()
