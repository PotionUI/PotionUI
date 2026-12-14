from unittest.mock import Mock

from src.features.notes.manager import Actor
from src.features.notes.observers import NoteNotifier
from tests.features.notes.support import ManagerTestBase

MCP = Actor(author="mcp", label="Claude Desktop", key_id="k1")


class TestRealtime(ManagerTestBase):
    def setUp(self):
        super().setUp()
        self.hub = Mock()
        self.manager.observe(NoteNotifier(lambda **kw: None, self.hub))

    def sent(self):
        return [call.args for call in self.hub.schedule_send.call_args_list]

    def test_every_change_is_pushed_to_the_owner_with_the_target_ids(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "x"})["id"]

        user_id, payload = self.sent()[0]

        assert user_id == "u1"
        assert payload == {
            "type": "note_changed", "change": "created", "note_id": note, "generation_id": "g1",
            "output_id": "f1", "library_item_id": None, "origin": "ui",
        }

    def test_the_change_kinds(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "x"})["id"]
        self.manager.patch("u1", note, {"text": "y"})
        self.manager.add_message("u1", note, "hi")
        self.manager.add_message("u1", note, "from claude", actor=MCP)
        self.manager.mark_read("u1", note)
        self.manager.resolve("u1", note)
        self.manager.delete("u1", note)

        assert [payload["change"] for _, payload in self.sent()] == [
            "created", "updated", "message", "message", "read", "updated", "deleted",
        ]

    def test_reading_a_note_with_nothing_unread_pushes_nothing(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "x"})["id"]
        self.hub.schedule_send.reset_mock()

        self.manager.mark_read("u1", note)
        self.manager.mark_read_many("u1", [note])

        assert self.sent() == []

    def test_the_origin_tells_who_wrote(self):
        self.manager.create_for_output("u1", "f1", {"text": "x"}, MCP)

        assert self.sent()[0][1]["origin"] == "mcp"

    def test_a_library_note_reports_its_library_item(self):
        self.add_upload("up1")

        self.manager.create_for_library_item("u1", "up1", {"text": "x"})

        payload = self.sent()[0][1]
        assert payload["library_item_id"] == "up1" and payload["generation_id"] is None

    def test_a_dead_hub_never_breaks_the_write(self):
        self.hub.schedule_send.side_effect = RuntimeError("closed")

        assert self.manager.create_for_output("u1", "f1", {"text": "x"})["status"] == "open"

    def test_a_repeated_resolve_is_pushed_once(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "x"})["id"]
        self.hub.schedule_send.reset_mock()

        self.manager.resolve("u1", note)
        self.manager.resolve("u1", note)

        assert len(self.sent()) == 1
