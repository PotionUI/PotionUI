from datetime import datetime
from unittest.mock import Mock

from src.features.notes.manager import Actor
from src.features.notes.observers import NoteNotifier
from src.features.notifications import operations
from src.features.notifications.collaborators import NotificationCollaborators
from src.features.notifications.records import Notification, NotificationLevel
from tests.features.notes.support import ManagerTestBase

MCP = Actor(author="mcp", label="Claude Desktop", key_id="k1")


class RecordingBase(ManagerTestBase):
    def setUp(self):
        super().setUp()
        self.notifications = []
        self.hub = Mock()
        self.manager.observe(NoteNotifier(lambda **kw: self.notifications.append(kw), self.hub))


class TestMcpWritesNotify(RecordingBase):
    def test_a_flagged_finding_notifies_the_owner_with_a_link(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "the left hand has six fingers"}, MCP)

        assert len(self.notifications) == 1
        sent = self.notifications[0]
        assert sent["type"] == "note.flagged" and sent["title"] == "Claude flagged a finding"
        assert sent["user_id"] == "u1" and sent["category"] == "notes" and sent["source"] == "core"
        assert sent["message"] == "the left hand has six fingers"
        assert sent["metadata"] == {
            "note_id": note["id"], "generation_id": "g1", "output_id": "f1", "library_item_id": None,
            "client": "Claude Desktop", "link": f"/history?generation=g1&note={note['id']}",
        }

    def test_a_reply_notifies_with_the_message_text_cut_to_120_characters(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "x"})["id"]

        self.manager.add_message("u1", note, "y" * 300, actor=MCP)

        assert [(n["type"], n["title"]) for n in self.notifications] == [("note.reply", "Claude replied to a note")]
        assert self.notifications[0]["message"] == "y" * 120

    def test_a_resolve_notifies_once_even_when_repeated(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "x"})["id"]

        self.manager.resolve("u1", note, "fixed", actor=MCP)
        self.manager.resolve("u1", note, "fixed", actor=MCP)

        assert [n["type"] for n in self.notifications] == ["note.resolved"]
        assert self.notifications[0]["message"] == "fixed"

    def test_a_resolve_without_text_falls_back_to_the_note_text(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "blurry face"})["id"]

        self.manager.resolve("u1", note, actor=MCP)

        assert self.notifications[0]["message"] == "blurry face"

    def test_a_library_note_links_to_the_library(self):
        self.add_upload("up1")

        note = self.manager.create_for_library_item("u1", "up1", {"text": "x"}, MCP)

        assert self.notifications[0]["metadata"]["link"] == f"/library?item=up1&note={note['id']}"


class TestUiWritesStayQuiet(RecordingBase):
    def test_nothing_is_notified_for_the_users_own_actions(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "x"})["id"]
        self.manager.add_message("u1", note, "hi")
        self.manager.patch("u1", note, {"status": "resolved"})
        self.manager.resolve("u1", note)
        self.manager.mark_read("u1", note)
        self.manager.delete("u1", note)

        assert self.notifications == []

    def test_a_failing_notifier_never_breaks_the_write(self):
        manager = self.manager
        manager.observers.clear()

        def broken(**kwargs):
            raise RuntimeError("down")

        manager.observe(NoteNotifier(broken, self.hub))

        created = manager.create_for_output("u1", "f1", {"text": "x"}, MCP)

        assert created["origin"] == "mcp"


class TestPreferences:
    def make(self, preferences):
        repository = Mock()
        repository.create.return_value = Notification(
            id="n1", user_id="u1", category="notes", level=NotificationLevel.INFO, title="t", message="m",
            metadata=None, source="core", read=False, created_at=datetime(2026, 1, 1, 12, 0),
        )
        users = Mock()
        users.get_by_id.return_value = Mock(id="u1", account_type="USER")
        plugins = Mock()
        plugins.execute_hook.return_value = (Mock(data={}, cancelled=False), [])
        settings = Mock()
        settings.get_setting.return_value = preferences
        connections = Mock()
        collaborators = NotificationCollaborators(
            repository=repository, users=users, plugins=plugins, connections=connections, settings=settings
        )
        return collaborators, repository

    def test_a_disabled_note_type_is_skipped_for_that_user(self):
        collaborators, repository = self.make({"types": {"note.reply": False}})

        sent = operations.notify(collaborators, level="info", title="t", user_id="u1", type="note.reply", category="notes")

        assert sent == []
        repository.create.assert_not_called()

    def test_an_enabled_or_unconfigured_note_type_is_delivered(self):
        for preferences in ({"types": {"note.reply": True}}, {}):
            collaborators, repository = self.make(preferences)

            sent = operations.notify(collaborators, level="info", title="t", user_id="u1", type="note.reply", category="notes")

            assert len(sent) == 1
            repository.create.assert_called_once()
