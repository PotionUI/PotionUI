from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.features.mcp import routes as mcp_routes
from src.features.mcp.push import McpPushSwitch


@pytest.fixture
def push_client(world):
    push = McpPushSwitch(world.stack.settings)
    container = SimpleNamespace(
        api_key_collaborators=world.stack.collaborators,
        user_repository=world.stack.users,
        mcp_tool_collaborators=None,
        mcp_push=push,
    )
    app = FastAPI()
    app.include_router(mcp_routes.build_router(container))
    app.include_router(mcp_routes.build_admin_router(container))
    world.push = push
    return TestClient(app, raise_server_exceptions=False)


class TestUserSwitch:
    def test_a_fresh_user_is_allowed_but_not_enabled(self, push_client, world):
        response = push_client.get("/api/mcp/push", headers=world.session("alice"))

        assert response.status_code == 200
        assert response.json() == {"enabled": False, "allowed": True}

    def test_a_user_can_switch_push_on_and_off_for_themself_only(self, push_client, world):
        on = push_client.patch("/api/mcp/push", json={"enabled": True}, headers=world.session("alice"))
        bob = push_client.get("/api/mcp/push", headers=world.session("bob"))
        off = push_client.patch("/api/mcp/push", json={"enabled": False}, headers=world.session("alice"))

        assert on.json() == {"enabled": True, "allowed": True}
        assert bob.json() == {"enabled": False, "allowed": True}
        assert off.json() == {"enabled": False, "allowed": True}

    def test_enabling_is_refused_when_the_administrator_forbids_push(self, push_client, world):
        world.push.set_allowed(False)

        refused = push_client.patch("/api/mcp/push", json={"enabled": True}, headers=world.session("alice"))
        off = push_client.patch("/api/mcp/push", json={"enabled": False}, headers=world.session("alice"))

        assert refused.status_code == 403
        assert refused.json()["code"] == "push_not_allowed"
        assert world.push.enabled(world.alice.id) is False
        assert off.status_code == 200
        assert off.json() == {"enabled": False, "allowed": False}

    def test_forbidding_push_switches_off_an_enabled_user_effectively(self, push_client, world):
        push_client.patch("/api/mcp/push", json={"enabled": True}, headers=world.session("alice"))
        assert world.push.effective(world.alice.id) is True

        world.push.set_allowed(False)

        assert world.push.effective(world.alice.id) is False
        assert push_client.get("/api/mcp/push", headers=world.session("alice")).json() == {
            "enabled": True,
            "allowed": False,
        }

    def test_the_body_must_be_a_real_boolean(self, push_client, world):
        response = push_client.patch("/api/mcp/push", json={"enabled": "yes"}, headers=world.session("alice"))

        assert response.status_code == 422

    def test_an_api_key_cannot_flip_the_switch(self, push_client, world):
        _, secret = world.mint(world.alice, scopes=("read", "generate", "content"))

        assert push_client.get("/api/mcp/push", headers=world.bearer(secret)).status_code in (401, 403)
        assert push_client.patch("/api/mcp/push", json={"enabled": True}, headers=world.bearer(secret)).status_code in (401, 403)

    def test_it_needs_a_login(self, push_client):
        assert push_client.get("/api/mcp/push").status_code == 401


class TestAdminCeiling:
    def test_the_default_ceiling_allows_push(self, push_client, world):
        response = push_client.get("/api/admin/mcp/push", headers=world.session("root"))

        assert response.status_code == 200
        assert response.json() == {"allowed": True}

    def test_an_administrator_can_forbid_and_restore_push(self, push_client, world):
        off = push_client.patch("/api/admin/mcp/push", json={"allowed": False}, headers=world.session("root"))
        read = push_client.get("/api/admin/mcp/push", headers=world.session("root"))
        on = push_client.patch("/api/admin/mcp/push", json={"allowed": True}, headers=world.session("root"))

        assert off.json() == {"allowed": False}
        assert read.json() == {"allowed": False}
        assert on.json() == {"allowed": True}

    def test_an_ordinary_user_cannot_touch_the_ceiling(self, push_client, world):
        read = push_client.get("/api/admin/mcp/push", headers=world.session("alice"))
        write = push_client.patch("/api/admin/mcp/push", json={"allowed": False}, headers=world.session("alice"))

        assert read.status_code == 403
        assert write.status_code == 403
        assert world.push.allowed() is True
