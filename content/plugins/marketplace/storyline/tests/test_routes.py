import io
import time

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from PIL import Image

from backend import api, core_bridge, events
from backend.core_bridge import ApiScope

BASE = "/api/plugins/storyline"


class Session:
    def __init__(self, people):
        self.people = people
        self.current = people.user("u1", "Ada")

    def as_user(self, user_id="u1", name="Ada", admin=False):
        self.current = self.people.user(user_id, name, admin)

    def as_key(self, key_name="Claude", user_id="u1"):
        self.current = self.people.user(user_id, "Ada", key_name=key_name)


@pytest.fixture
def session(people):
    return Session(people)


@pytest.fixture
def client(world, session):
    app = FastAPI()
    app.include_router(api.router)
    app.include_router(api.ws_router)
    app.dependency_overrides[core_bridge.get_current_active_user] = lambda: session.current
    with TestClient(app) as test_client:
        yield test_client


def create(client, title="The last potion", aspect="9:16"):
    response = client.post(f"{BASE}/storylines", json={"title": title, "brief": "Brief", "aspect": aspect})
    assert response.status_code == 200, response.text
    return response.json()


def block_with_frame(client, storyline_id, source="img1", title="Scene"):
    block = client.post(f"{BASE}/storylines/{storyline_id}/blocks", json={"title": title, "intent": "Why", "duration_ms": 3000}).json()
    frame = client.post(f"{BASE}/blocks/{block['id']}/frames", json={"role": "main", "source": {"output_id": source}}).json()
    return block, frame


def error_of(response):
    detail = response.json()["detail"]
    assert detail["success"] is False
    return detail["error"], response.status_code


def test_storyline_crud_round_trip(client):
    made = create(client)
    assert made["title"] == "The last potion" and made["aspect"] == "9:16" and made["blocks"] == []
    assert set(made) >= {"id", "title", "aspect", "block_count", "clip_count", "duration_ms", "status_counts", "waiting_count", "cover_thumbnail_url", "cover_thumbnails", "working", "created_by", "updated_at", "brief", "width", "height", "blocks", "clips", "comments", "waiting"}
    listed = client.get(f"{BASE}/storylines").json()
    assert [item["id"] for item in listed["storylines"]] == [made["id"]]
    assert "blocks" not in listed["storylines"][0]
    patched = client.patch(f"{BASE}/storylines/{made['id']}", json={"title": "Renamed", "aspect": "16:9"})
    assert patched.status_code == 200 and patched.json()["title"] == "Renamed" and patched.json()["width"] == 1280
    assert client.get(f"{BASE}/storylines/{made['id']}").json()["title"] == "Renamed"
    assert client.delete(f"{BASE}/storylines/{made['id']}").status_code == 204
    assert client.get(f"{BASE}/storylines/{made['id']}").status_code == 404


def test_the_serialized_keys_match_the_contract(client):
    made = create(client)
    block, frame = block_with_frame(client, made["id"])
    client.post(f"{BASE}/storylines/{made['id']}/comments", json={"subject_kind": "frame", "subject_id": frame["id"], "text": "Hi", "pin": {"kind": "point", "x": 0.5, "y": 0.5}})
    tree = client.get(f"{BASE}/storylines/{made['id']}").json()
    assert set(tree["blocks"][0]) == {"id", "position", "title", "intent", "duration_ms", "status", "approved_at", "frames", "open_comments", "addressed_comments", "clip_id"}
    assert set(tree["blocks"][0]["frames"][0]) == {"id", "position", "role", "label", "current_revision_id", "revisions", "open_comments"}
    assert set(tree["blocks"][0]["frames"][0]["revisions"][0]) == {"id", "number", "state", "media_type", "output_id", "library_item_id", "generation_id", "url", "thumbnail_url", "width", "height", "duration_ms", "seed", "candidate_group", "candidate_state", "message", "addresses", "created_by", "created_at"}
    assert set(tree["comments"][0]) == {"id", "subject_kind", "subject_id", "revision_id", "revision_number", "parent_id", "pin", "time_start_ms", "time_end_ms", "text", "status", "addressed_revision_id", "addressed_revision_number", "author", "created_at", "resolved_at", "replies", "number"}
    assert set(tree["status_counts"]) == {"draft", "changes_requested", "approved", "in_clip", "clip_ready"}
    clip = client.post(f"{BASE}/storylines/{made['id']}/clips", json={"block_ids": [block["id"]]}).json()
    assert set(clip) == {"id", "title", "block_ids", "status", "current_revision_id", "revisions", "duration_ms", "approved_at", "open_comments"}


def test_error_envelope_and_codes(client):
    assert error_of(client.get(f"{BASE}/storylines/ghost")) == ("not_found", 404)
    assert error_of(client.post(f"{BASE}/storylines", json={"title": ""})) == ("validation_error", 422)
    made = create(client)
    block, frame = block_with_frame(client, made["id"])
    response = client.post(f"{BASE}/storylines/{made['id']}/clips", json={"block_ids": []})
    assert error_of(response) == ("validation_error", 422)
    other = client.post(f"{BASE}/storylines/{made['id']}/blocks", json={"title": "B"}).json()
    third = client.post(f"{BASE}/storylines/{made['id']}/blocks", json={"title": "C"}).json()
    assert error_of(client.post(f"{BASE}/storylines/{made['id']}/clips", json={"block_ids": [block["id"], third["id"]]})) == ("clip_not_contiguous", 409)
    client.post(f"{BASE}/storylines/{made['id']}/clips", json={"block_ids": [block["id"], other["id"]]})
    assert error_of(client.post(f"{BASE}/storylines/{made['id']}/clips", json={"block_ids": [other["id"]]})) == ("clip_overlap", 409)
    assert error_of(client.post(f"{BASE}/frames/{frame['id']}/revisions", json={"source": {"output_id": "vid1"}})) == ("wrong_media_type", 422)


def test_block_frame_revision_flow(client):
    made = create(client)
    block, frame = block_with_frame(client, made["id"])
    assert frame["label"] == "A" and frame["revisions"][0]["number"] == 1
    revision = client.post(f"{BASE}/frames/{frame['id']}/revisions", json={"source": {"output_id": "img2"}, "message": "Warmer"})
    assert revision.status_code == 200 and revision.json()["number"] == 2
    back = client.post(f"{BASE}/frames/{frame['id']}/current", json={"revision_id": frame["revisions"][0]["id"]})
    assert back.json()["current_revision_id"] == frame["revisions"][0]["id"]
    patched = client.patch(f"{BASE}/frames/{frame['id']}", json={"label": "Hero", "role": "last"}).json()
    assert (patched["label"], patched["role"]) == ("Hero", "last")
    block_patch = client.patch(f"{BASE}/blocks/{block['id']}", json={"title": "Renamed", "duration_ms": 6000}).json()
    assert (block_patch["title"], block_patch["duration_ms"]) == ("Renamed", 6000)
    second = client.post(f"{BASE}/storylines/{made['id']}/blocks", json={"title": "Two", "position": 0}).json()
    reorder = client.post(f"{BASE}/storylines/{made['id']}/blocks/reorder", json={"block_ids": [block["id"], second["id"]]})
    assert [item["id"] for item in reorder.json()["blocks"]] == [block["id"], second["id"]]
    assert client.delete(f"{BASE}/frames/{frame['id']}").status_code == 204
    assert client.delete(f"{BASE}/blocks/{second['id']}").status_code == 204


def test_candidates_pick_flow_over_http(client, session):
    made = create(client)
    block, frame = block_with_frame(client, made["id"])
    session.as_key()
    created = client.post(f"{BASE}/frames/{frame['id']}/candidates", json={"sources": [{"output_id": "img2"}, {"output_id": "img3"}]}).json()
    assert len(created) == 2 and created[0]["created_by"] == {"kind": "agent", "label": "Claude"}
    assert error_of(client.post(f"{BASE}/frames/{frame['id']}/candidates/pick", json={"revision_id": created[0]["id"]})) == ("agent_not_allowed", 403)
    session.as_user()
    picked = client.post(f"{BASE}/frames/{frame['id']}/candidates/pick", json={"revision_id": created[1]["id"]}).json()
    assert picked["current_revision_id"] == created[1]["id"]


def test_requests_with_an_api_key_are_the_agent_and_a_session_is_the_user(client, session):
    made = create(client)
    block, frame = block_with_frame(client, made["id"])
    comment = client.post(f"{BASE}/storylines/{made['id']}/comments", json={"subject_kind": "block", "subject_id": block["id"], "text": "Darker"}).json()
    assert comment["author"] == {"kind": "user", "label": "Ada"}
    session.as_key("Claude Desktop")
    reply = client.post(f"{BASE}/storylines/{made['id']}/comments", json={"parent_id": comment["id"], "text": "On it"}).json()
    assert reply["author"] == {"kind": "agent", "label": "Claude Desktop"}
    for path in (f"/blocks/{block['id']}/approve", f"/blocks/{block['id']}/unapprove", f"/comments/{comment['id']}/resolve", f"/comments/{comment['id']}/reopen"):
        assert error_of(client.post(BASE + path)) == ("agent_not_allowed", 403), path
    session.as_user()
    assert client.post(f"{BASE}/blocks/{block['id']}/approve").json()["status"] == "approved"
    assert client.post(f"{BASE}/comments/{comment['id']}/resolve").json()["status"] == "resolved"
    assert client.post(f"{BASE}/comments/{comment['id']}/reopen").json()["status"] == "open"
    assert client.post(f"{BASE}/blocks/{block['id']}/unapprove").json()["approved_at"] is None


def test_clip_flow_over_http(client, session):
    made = create(client)
    block, frame = block_with_frame(client, made["id"])
    clip = client.post(f"{BASE}/storylines/{made['id']}/clips", json={"block_ids": [block["id"]], "title": "Opening"}).json()
    assert clip["title"] == "Opening"
    session.as_key()
    take = client.post(f"{BASE}/clips/{clip['id']}/revisions", json={"source": {"output_id": "vid1"}, "message": "First"}).json()
    assert take["media_type"] == "video"
    assert error_of(client.post(f"{BASE}/clips/{clip['id']}/approve")) == ("agent_not_allowed", 403)
    session.as_user()
    assert client.post(f"{BASE}/clips/{clip['id']}/approve").json()["status"] == "approved"
    assert client.post(f"{BASE}/clips/{clip['id']}/current", json={"revision_id": take["id"]}).json()["current_revision_id"] == take["id"]
    assert client.patch(f"{BASE}/clips/{clip['id']}", json={"title": "Intro"}).json()["title"] == "Intro"
    assert client.delete(f"{BASE}/clips/{clip['id']}").status_code == 204


def test_comment_edit_delete_activity_feedback_over_http(client, session):
    made = create(client)
    block, frame = block_with_frame(client, made["id"])
    comment = client.post(f"{BASE}/storylines/{made['id']}/comments", json={"subject_kind": "frame", "subject_id": frame["id"], "text": "Eyes", "pin": {"kind": "box", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}}).json()
    assert client.patch(f"{BASE}/comments/{comment['id']}", json={"text": "Eyes!"}).json()["text"] == "Eyes!"
    feedback = client.get(f"{BASE}/storylines/{made['id']}/feedback").json()
    assert [item["comment"]["id"] for item in feedback["items"]] == [comment["id"]]
    assert feedback["items"][0]["crop_url"] == f"{BASE}/comments/{comment['id']}/crop"
    activity = client.get(f"{BASE}/storylines/{made['id']}/activity", params={"limit": 2}).json()
    assert len(activity["items"]) == 2 and activity["items"][0]["verb"] == "comment.edited"
    older = client.get(f"{BASE}/storylines/{made['id']}/activity", params={"before": activity["items"][-1]["id"]}).json()
    assert older["items"][-1]["verb"] == "storyline.created"
    assert client.get(f"{BASE}/storylines/{made['id']}/activity", params={"limit": 0}).status_code == 422
    session.as_key()
    assert error_of(client.delete(f"{BASE}/comments/{comment['id']}")) == ("forbidden", 403)
    session.as_user()
    assert client.delete(f"{BASE}/comments/{comment['id']}").status_code == 204


def test_crop_endpoint_returns_a_png(client, world, tmp_path):
    made = create(client)
    block, frame = block_with_frame(client, made["id"])
    path = tmp_path / "img1.png"
    Image.new("RGB", (200, 100), (1, 2, 3)).save(path)
    world.media.paths["img1"] = path
    comment = client.post(f"{BASE}/storylines/{made['id']}/comments", json={"subject_kind": "frame", "subject_id": frame["id"], "text": "Eyes", "pin": {"kind": "point", "x": 0.5, "y": 0.5}}).json()
    response = client.get(f"{BASE}/comments/{comment['id']}/crop")
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(response.content)) as image:
        assert image.format == "PNG"
    plain = client.post(f"{BASE}/storylines/{made['id']}/comments", json={"subject_kind": "frame", "subject_id": frame["id"], "text": "No pin"}).json()
    assert error_of(client.get(f"{BASE}/comments/{plain['id']}/crop")) == ("not_found", 404)


def test_other_accounts_get_not_found_and_admins_can_read(client, session):
    made = create(client)
    session.as_user("u2", "Bob")
    assert error_of(client.get(f"{BASE}/storylines/{made['id']}")) == ("not_found", 404)
    assert error_of(client.patch(f"{BASE}/storylines/{made['id']}", json={"title": "x"})) == ("not_found", 404)
    assert client.get(f"{BASE}/storylines").json() == {"storylines": []}
    session.as_user("root", "Root", admin=True)
    assert client.get(f"{BASE}/storylines/{made['id']}").status_code == 200
    assert error_of(client.patch(f"{BASE}/storylines/{made['id']}", json={"title": "x"})) == ("not_found", 404)


def test_health(client):
    assert client.get(f"{BASE}/health").json()["plugin"] == "storyline"


def api_routes():
    return [route for route in api.router.routes if isinstance(route, APIRoute)]


def declared_access(route):
    access = None
    for dependency in getattr(route, "dependencies", None) or []:
        found = getattr(getattr(dependency, "dependency", None), "key_access", None)
        if found is not None:
            access = found
    return access


def test_every_route_declares_key_scopes():
    assert len(api_routes()) >= 34
    for route in api_routes():
        access = declared_access(route)
        assert access is not None, f"{route.path} refuses every key"
        assert not access.session_only
        for method in route.methods:
            scopes = access.read if method == "GET" else access.write
            if method == "GET":
                assert scopes == {ApiScope.READ}, route.path
            else:
                assert scopes == {ApiScope.MCP, ApiScope.CONTENT}, f"{method} {route.path}"


def test_the_socket_declares_the_read_scope():
    sockets = [route for route in api.ws_router.routes if getattr(route, "path", "") == api.SOCKET_PATH]
    assert len(sockets) == 1
    access = declared_access(sockets[0])
    assert access is not None and access.read == {ApiScope.READ} and access.write == {ApiScope.READ}


def test_socket_refuses_unauthenticated_clients(client, monkeypatch):
    async def refuse(websocket):
        return None, "Authentication required"

    monkeypatch.setattr(core_bridge, "authenticate_websocket", refuse)
    with client.websocket_connect(api.SOCKET_PATH) as socket:
        with pytest.raises(Exception):
            socket.receive_text()


def test_socket_answers_ping_and_delivers_updates_to_the_owner(client, world, monkeypatch, session):
    async def accept(websocket):
        return session.people.user("u1", "Ada"), None

    async def run(coro):
        await coro

    monkeypatch.setattr(core_bridge, "authenticate_websocket", accept)
    monkeypatch.setattr(core_bridge, "run_on_app_loop", lambda coro: client.portal.start_task_soon(run, coro))
    with client.websocket_connect(api.SOCKET_PATH) as socket:
        socket.send_text("ping")
        assert socket.receive_text() == "pong"
        assert events.HUB.count("u1") == 1
        made = create(client)
        message = socket.receive_json()
        assert message == {"type": "storyline_updated", "storyline_id": made["id"], "actor": {"kind": "user", "label": "Ada"}}
        session.as_key()
        client.post(f"{BASE}/storylines/{made['id']}/blocks", json={"title": "From the agent"})
        assert socket.receive_json()["actor"] == {"kind": "agent", "label": "Claude"}
    for _ in range(100):
        if events.HUB.count("u1") == 0:
            break
        time.sleep(0.02)
    assert events.HUB.count("u1") == 0
