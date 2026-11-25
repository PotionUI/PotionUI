from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.features.notes.routes import NoteController, build_router
from src.platform.security.current_user import get_current_active_user
from src.platform.security.user import AccountType, User
from tests.features.notes.support import ManagerTestBase
from tests.features.notes.test_manager import MCP


def user(user_id, account_type=AccountType.USER):
    return User(id=user_id, username=user_id, email=f"{user_id}@example.com", password_hash="h", account_type=account_type)


class RoutesBase(ManagerTestBase):
    def setUp(self):
        super().setUp()
        app = FastAPI()
        app.include_router(build_router(SimpleNamespace(note_controller=NoteController(self.manager))))
        self.current = [user("u1")]
        app.dependency_overrides[get_current_active_user] = lambda: self.current[0]
        self.client = TestClient(app)

    def as_user(self, who):
        self.current[0] = who

    def post_note(self, output_id="f1", **body):
        body.setdefault("text", "a note")
        return self.client.post(f"/api/outputs/{output_id}/notes", json=body)

    def error(self, response):
        return response.json()["detail"]["error"]


class TestNoteRoutes(RoutesBase):
    def test_create_returns_the_note_detail(self):
        response = self.post_note(tags=["faces"], pin={"kind": "point", "x": 0.5, "y": 0.5})

        data = response.json()["data"]
        assert response.status_code == 200 and response.json()["success"] is True
        assert data["number"] == 1 and data["tags"] == ["faces"] and data["thread"] == []
        assert data["target"]["output_id"] == "f1"

    def test_generation_listing_shape(self):
        self.post_note()

        data = self.client.get("/api/generations/g1/notes").json()["data"]

        assert set(data) == {"generation_id", "counts", "outputs"}
        assert set(data["outputs"][0]) == {"output_id", "output_index", "media_type", "thumbnail_url", "counts", "notes"}
        assert data["counts"]["open"] == 1

    def test_output_listing_filters_by_status_and_tag(self):
        first = self.post_note(tags=["faces"]).json()["data"]["id"]
        self.post_note(tags=["hands"])
        self.client.patch(f"/api/notes/{first}", json={"status": "resolved"})

        resolved = self.client.get("/api/outputs/f1/notes?status=resolved").json()["data"]
        hands = self.client.get("/api/outputs/f1/notes?tag=hands").json()["data"]

        assert [n["id"] for n in resolved["notes"]] == [first]
        assert len(hands["notes"]) == 1 and hands["counts"]["total"] == 2

    def test_a_bad_status_filter_is_a_validation_error(self):
        assert self.client.get("/api/outputs/f1/notes?status=weird").status_code == 422

    def test_library_listing_and_create(self):
        self.add_upload("up1", source_generation_id="g1", source_output_id="f1")

        created = self.client.post("/api/library/items/up1/notes", json={"text": "x"})
        listing = self.client.get("/api/library/items/up1/notes").json()["data"]

        assert created.status_code == 200
        assert listing["library_item_id"] == "up1" and listing["source"] == {"generation_id": "g1", "output_id": "f1"}
        assert listing["notes"][0]["target"]["from_generation_id"] == "g1"

    def test_get_patch_delete_cycle(self):
        note_id = self.post_note().json()["data"]["id"]

        got = self.client.get(f"/api/notes/{note_id}").json()["data"]
        patched = self.client.patch(f"/api/notes/{note_id}", json={"text": "changed", "pin": None}).json()["data"]
        deleted = self.client.delete(f"/api/notes/{note_id}").json()["data"]

        assert got["text"] == "a note"
        assert patched["text"] == "changed" and patched["pin"] is None
        assert deleted == {"deleted": True}
        assert self.client.get(f"/api/notes/{note_id}").status_code == 404

    def test_patch_distinguishes_a_missing_field_from_null(self):
        note_id = self.post_note(pin={"kind": "point", "x": 0.1, "y": 0.1}).json()["data"]["id"]

        kept = self.client.patch(f"/api/notes/{note_id}", json={"text": "x"}).json()["data"]
        cleared = self.client.patch(f"/api/notes/{note_id}", json={"pin": None}).json()["data"]

        assert kept["pin"] is not None and cleared["pin"] is None

    def test_messages_and_read(self):
        note_id = self.post_note().json()["data"]["id"]
        self.manager.add_message("u1", note_id, "from claude", actor=MCP)

        reply = self.client.post(f"/api/notes/{note_id}/messages", json={"text": "thanks"}).json()["data"]
        read = self.client.post(f"/api/notes/{note_id}/read").json()["data"]

        assert reply["author"] == "user" and reply["kind"] == "message"
        assert read == {"note_id": note_id, "unread_count": 0}

    def test_read_many(self):
        note_id = self.post_note().json()["data"]["id"]

        data = self.client.post("/api/notes/read", json={"note_ids": [note_id, "nope"]}).json()["data"]

        assert data == {"updated": 1}

    def test_inbox_shape_and_paging(self):
        for text in ("a", "b", "c"):
            self.post_note(text=text)

        first = self.client.get("/api/notes?limit=2").json()["data"]
        second = self.client.get(f"/api/notes?limit=2&cursor={first['next_cursor']}").json()["data"]

        assert set(first) == {"notes", "next_cursor", "counts"}
        assert [n["text"] for n in first["notes"]] == ["c", "b"] and [n["text"] for n in second["notes"]] == ["a"]
        assert self.client.get("/api/notes?limit=500").status_code == 422

    def test_tags_are_seeded_and_replaceable(self):
        tags = self.client.get("/api/notes/tags").json()["data"]
        replaced = self.client.put("/api/notes/tags", json=[{"label": "Skin tone"}, {"key": "x", "label": "X", "scope": "video"}]).json()["data"]

        assert tags[0] == {"key": "faces", "label": "Faces", "scope": "all", "position": 0}
        assert [(t["key"], t["scope"]) for t in replaced] == [("skin_tone", "all"), ("x", "video")]

    def test_error_codes(self):
        note_id = self.post_note().json()["data"]["id"]

        missing_note = self.client.get("/api/notes/zzz")
        missing_output = self.post_note("zzz")
        missing_item = self.client.get("/api/library/items/zzz/notes")
        missing_generation = self.client.get("/api/generations/zzz/notes")
        bad_pin = self.post_note(pin={"kind": "box", "x": 0.9, "y": 0.9, "w": 0.5, "h": 0.5})
        bad_tag = self.post_note(tags=["nope"])
        time_on_image = self.post_note(time={"start_ms": 10})
        bad_follow_up = self.client.post(f"/api/notes/{note_id}/messages", json={"text": "x", "follow_up_generation_id": "zzz"})

        assert (missing_note.status_code, self.error(missing_note)) == (404, "note_not_found")
        assert (missing_output.status_code, self.error(missing_output)) == (404, "output_not_found")
        assert (missing_item.status_code, self.error(missing_item)) == (404, "library_item_not_found")
        assert (missing_generation.status_code, self.error(missing_generation)) == (404, "generation_not_found")
        assert (bad_pin.status_code, self.error(bad_pin)) == (422, "note_invalid")
        assert bad_pin.json()["detail"]["field"] == "pin"
        assert (bad_tag.status_code, self.error(bad_tag)) == (422, "note_tag_unknown")
        assert self.error(time_on_image) == "note_invalid"
        assert self.error(bad_follow_up) == "note_invalid"

    def test_the_per_output_limit_answers_409(self):
        for _ in range(500):
            self.make_note(output_id="f1", generation_id="g1")

        response = self.post_note()

        assert (response.status_code, self.error(response)) == (409, "note_limit")


class TestOwnership(RoutesBase):
    def test_another_user_gets_404_everywhere(self):
        note_id = self.post_note().json()["data"]["id"]
        self.add_upload("up1")
        self.as_user(user("u2"))

        responses = [
            self.client.get(f"/api/notes/{note_id}"),
            self.client.patch(f"/api/notes/{note_id}", json={"text": "x"}),
            self.client.delete(f"/api/notes/{note_id}"),
            self.client.post(f"/api/notes/{note_id}/messages", json={"text": "x"}),
            self.client.post(f"/api/notes/{note_id}/read"),
            self.client.get("/api/outputs/f1/notes"),
            self.post_note(),
            self.client.get("/api/generations/g1/notes"),
            self.client.get("/api/library/items/up1/notes"),
        ]

        assert [r.status_code for r in responses] == [404] * len(responses)
        assert self.client.get("/api/notes").json()["data"]["notes"] == []
        self.as_user(user("u1"))
        assert self.client.get(f"/api/notes/{note_id}").status_code == 200

    def test_an_admin_gets_no_bypass(self):
        note_id = self.post_note().json()["data"]["id"]
        self.create_test_user("admin", "admin", "admin@example.com")
        self.as_user(user("admin", AccountType.ADMIN))

        assert self.client.get(f"/api/notes/{note_id}").status_code == 404
        assert self.client.get("/api/outputs/f1/notes").status_code == 404
        assert self.client.get("/api/generations/g1/notes").status_code == 404
        assert self.client.get("/api/notes").json()["data"]["notes"] == []

    def test_tags_are_private_per_user(self):
        self.client.put("/api/notes/tags", json=[{"label": "Mine"}])
        self.as_user(user("u2"))

        keys = [t["key"] for t in self.client.get("/api/notes/tags").json()["data"]]

        assert "mine" not in keys and "faces" in keys
