import pytest

from src.features.notes.errors import (
    GenerationNotFound,
    LibraryItemNotFound,
    NoteInvalid,
    NoteLimitReached,
    NoteNotFound,
    NoteTagUnknown,
    OutputNotFound,
)
from src.features.notes.manager import Actor
from tests.features.notes.support import ManagerTestBase

MCP = Actor(author="mcp", label="Claude Desktop", key_id="k1")


class TestCreate(ManagerTestBase):
    def test_a_note_on_an_output_is_open_and_numbered(self):
        first = self.manager.create_for_output("u1", "f1", {"text": "hand is wrong", "tags": ["hands"]})
        second = self.manager.create_for_output("u1", "f1", {"text": "second"})

        assert first["status"] == "open"
        assert first["number"] == 1 and second["number"] == 2
        assert first["target"] == {
            "kind": "output", "output_id": "f1", "generation_id": "g1", "output_index": 0, "media_type": "image",
        }
        assert first["origin"] == "ui" and first["origin_label"] is None
        assert first["thread"] == []
        assert first["output"]["url"] == "/api/media/files/f1"
        assert first["has_unread_reply"] is False

    def test_the_second_output_gets_its_own_index_and_numbering(self):
        self.manager.create_for_output("u1", "f1", {"text": "a"})
        note = self.manager.create_for_output("u1", "f2", {"text": "b"})

        assert note["number"] == 1
        assert note["target"]["output_index"] == 1

    def test_text_may_be_empty_when_a_tag_is_present(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "", "tags": ["faces"]})

        assert note["text"] == "" and note["tags"] == ["faces"]

    def test_text_is_required_without_tags(self):
        with pytest.raises(NoteInvalid):
            self.manager.create_for_output("u1", "f1", {"text": ""})

    def test_unknown_tags_are_rejected(self):
        with pytest.raises(NoteTagUnknown):
            self.manager.create_for_output("u1", "f1", {"text": "x", "tags": ["nope"]})

    def test_default_tags_are_seeded_on_first_write(self):
        self.manager.create_for_output("u1", "f1", {"text": "x"})

        assert [t["key"] for t in self.manager.tags("u1")] == [
            "faces", "hands", "artifacts", "prompt_ignored", "composition", "colour", "motion",
        ]

    def test_a_pin_is_stored_as_given(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "x", "pin": {"kind": "point", "x": 0.2, "y": 0.4}})

        assert note["pin"] == {"kind": "point", "x": 0.2, "y": 0.4}

    def test_time_is_refused_on_an_image(self):
        with pytest.raises(NoteInvalid):
            self.manager.create_for_output("u1", "f1", {"text": "x", "time": {"start_ms": 100}})

    def test_video_time_snaps_to_the_frame(self):
        note = self.manager.create_for_output("u1", "v1", {"text": "x", "time": {"start_ms": 2400, "end_ms": 3100}})

        assert note["time"] == {"start_ms": 2417, "end_ms": 3083}
        assert note["target"]["media_type"] == "video"

    def test_an_unknown_or_foreign_output_is_not_found(self):
        self.add_generation("g2", user_id="u2")
        self.add_output("x1", "g2", user_id="u2")

        for output_id in ("missing", "x1"):
            with pytest.raises(OutputNotFound):
                self.manager.create_for_output("u1", output_id, {"text": "x"})

    def test_an_output_holds_at_most_500_notes(self):
        for _ in range(500):
            self.make_note(output_id="f1", generation_id="g1")

        with pytest.raises(NoteLimitReached):
            self.manager.create_for_output("u1", "f1", {"text": "x"})

    def test_an_mcp_note_is_unread_and_carries_its_origin(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "x"}, MCP)

        assert note["origin"] == "mcp" and note["origin_label"] == "Claude Desktop"
        assert note["unread_count"] == 1 and note["has_unread_reply"] is True

    def test_the_origin_label_follows_a_renamed_key(self):
        note = self.manager.create_for_output("u1", "f1", {"text": "x"}, MCP)
        self.key_names["k1"] = "Renamed"

        assert self.manager.get("u1", note["id"])["origin_label"] == "Renamed"


class TestLibrary(ManagerTestBase):
    def test_a_copy_shares_the_thread_of_its_source_output(self):
        self.add_upload("up1", source_generation_id="g1", source_output_id="f1")
        shared = self.manager.create_for_output("u1", "f1", {"text": "from the generation"})
        created = self.manager.create_for_library_item("u1", "up1", {"text": "from the library"})

        listing = self.manager.for_library_item("u1", "up1", None, None)

        assert created["target"]["kind"] == "output" and created["target"]["output_id"] == "f1"
        assert [n["id"] for n in listing["notes"]] == [shared["id"], created["id"]]
        assert [n["number"] for n in listing["notes"]] == [1, 2]
        assert all(n["target"]["from_generation_id"] == "g1" for n in listing["notes"])
        assert listing["source"] == {"generation_id": "g1", "output_id": "f1"}

    def test_a_note_on_an_upload_stays_on_the_item(self):
        self.add_upload("up2")

        created = self.manager.create_for_library_item("u1", "up2", {"text": "x"})
        listing = self.manager.for_library_item("u1", "up2", None, None)

        assert created["target"] == {"kind": "library_item", "library_item_id": "up2", "media_type": "image"}
        assert listing["source"] is None and len(listing["notes"]) == 1
        assert "from_generation_id" not in listing["notes"][0]["target"]

    def test_a_legacy_copy_without_a_source_output_uses_its_own_thread(self):
        self.add_upload("up3", source_generation_id="g1")

        created = self.manager.create_for_library_item("u1", "up3", {"text": "x"})

        assert created["target"]["kind"] == "library_item"

    def test_a_copy_whose_source_output_was_deleted_falls_back_to_the_item(self):
        self.add_upload("up4", source_generation_id="g1", source_output_id="gone")

        created = self.manager.create_for_library_item("u1", "up4", {"text": "x"})

        assert created["target"]["kind"] == "library_item"
        assert self.manager.for_library_item("u1", "up4", None, None)["source"] is None

    def test_another_users_item_is_not_found(self):
        self.add_upload("up5", user_id="u2")

        with pytest.raises(LibraryItemNotFound):
            self.manager.for_library_item("u1", "up5", None, None)
        with pytest.raises(LibraryItemNotFound):
            self.manager.create_for_library_item("u1", "up5", {"text": "x"})

    def test_video_uploads_take_a_time(self):
        self.add_upload("up6", media_type="video")

        created = self.manager.create_for_library_item("u1", "up6", {"text": "x", "time": {"start_ms": 1000}})

        assert created["time"] == {"start_ms": 1000, "end_ms": 1000}


class TestNoteListing(ManagerTestBase):
    def test_a_generation_lists_every_output_with_counts(self):
        self.manager.create_for_output("u1", "f1", {"text": "a"})
        resolved = self.manager.create_for_output("u1", "f1", {"text": "b"})
        self.manager.patch("u1", resolved["id"], {"status": "resolved"})

        listing = self.manager.for_generation("u1", "g1", None, None)

        assert listing["counts"] == {"open": 1, "resolved": 1, "total": 2, "unread": 0}
        assert [o["output_id"] for o in listing["outputs"]] == ["f1", "f2"]
        assert [o["output_index"] for o in listing["outputs"]] == [0, 1]
        assert len(listing["outputs"][0]["notes"]) == 2 and listing["outputs"][1]["notes"] == []
        assert listing["outputs"][0]["thumbnail_url"] == "/api/media/files/f1?size=medium"

    def test_filters_narrow_the_notes_but_not_the_counts(self):
        self.manager.create_for_output("u1", "f1", {"text": "a", "tags": ["faces"]})
        self.manager.create_for_output("u1", "f1", {"text": "b", "tags": ["hands"]})

        listing = self.manager.for_output("u1", "f1", None, "hands")

        assert [n["text"] for n in listing["notes"]] == ["b"]
        assert listing["notes"][0]["number"] == 2
        assert listing["counts"]["total"] == 2

    def test_an_unknown_generation_is_not_found(self):
        with pytest.raises(GenerationNotFound):
            self.manager.for_generation("u1", "missing", None, None)

    def test_another_users_generation_is_not_found(self):
        self.add_generation("g2", user_id="u2")

        with pytest.raises(GenerationNotFound):
            self.manager.for_generation("u1", "g2", None, None)

    def test_the_inbox_pages_newest_first(self):
        for text in ("a", "b", "c"):
            self.manager.create_for_output("u1", "f1", {"text": text})

        first = self.manager.inbox("u1", limit=2)
        second = self.manager.inbox("u1", limit=2, cursor=first["next_cursor"])

        assert [n["text"] for n in first["notes"]] == ["c", "b"]
        assert [n["text"] for n in second["notes"]] == ["a"]
        assert second["next_cursor"] is None
        assert first["counts"]["open"] == 3

    def test_a_garbage_cursor_is_rejected(self):
        with pytest.raises(NoteInvalid):
            self.manager.inbox("u1", cursor="not-a-cursor")


class TestEditing(ManagerTestBase):
    def setUp(self):
        super().setUp()
        self.note = self.manager.create_for_output("u1", "f1", {"text": "a", "tags": ["faces"]})["id"]

    def test_patch_changes_only_what_is_sent(self):
        patched = self.manager.patch("u1", self.note, {"text": "b"})

        assert patched["text"] == "b" and patched["tags"] == ["faces"]

    def test_patch_can_clear_the_pin_and_the_time(self):
        video = self.manager.create_for_output(
            "u1", "v1", {"text": "x", "pin": {"kind": "point", "x": 0.1, "y": 0.1}, "time": {"start_ms": 1000}}
        )["id"]

        patched = self.manager.patch("u1", video, {"pin": None, "time": None})

        assert patched["pin"] is None and patched["time"] is None

    def test_removing_the_text_and_the_tags_is_refused(self):
        with pytest.raises(NoteInvalid):
            self.manager.patch("u1", self.note, {"text": "", "tags": []})

    def test_resolving_adds_a_thread_event_and_reopening_clears_it(self):
        resolved = self.manager.patch("u1", self.note, {"status": "resolved"})

        assert resolved["status"] == "resolved" and resolved["resolved_by"] == "user"
        assert resolved["resolved_at"] is not None
        assert [m["kind"] for m in resolved["thread"]] == ["resolve"]

        reopened = self.manager.patch("u1", self.note, {"status": "open"})

        assert reopened["resolved_by"] is None and reopened["resolved_at"] is None
        assert [m["kind"] for m in reopened["thread"]] == ["resolve", "reopen"]

    def test_setting_the_same_status_again_adds_nothing(self):
        self.manager.patch("u1", self.note, {"status": "open"})

        assert self.manager.get("u1", self.note)["thread"] == []

    def test_a_bad_status_is_rejected(self):
        with pytest.raises(NoteInvalid):
            self.manager.patch("u1", self.note, {"status": "closed"})

    def test_a_tag_deleted_from_the_list_stays_on_old_notes(self):
        self.manager.replace_tags("u1", [{"label": "Other"}])

        patched = self.manager.patch("u1", self.note, {"text": "kept"})

        assert patched["tags"] == ["faces"]
        with pytest.raises(NoteTagUnknown):
            self.manager.patch("u1", self.note, {"tags": ["hands"]})

    def test_delete_removes_the_note(self):
        self.manager.delete("u1", self.note)

        with pytest.raises(NoteNotFound):
            self.manager.get("u1", self.note)

    def test_another_users_note_is_not_found_for_every_operation(self):
        for call in (
            lambda: self.manager.get("u2", self.note),
            lambda: self.manager.patch("u2", self.note, {"text": "x"}),
            lambda: self.manager.delete("u2", self.note),
            lambda: self.manager.add_message("u2", self.note, "x"),
            lambda: self.manager.resolve("u2", self.note),
            lambda: self.manager.mark_read("u2", self.note),
        ):
            with pytest.raises(NoteNotFound):
                call()


class TestThread(ManagerTestBase):
    def setUp(self):
        super().setUp()
        self.note = self.manager.create_for_output("u1", "f1", {"text": "a"})["id"]

    def test_a_user_reply_is_read(self):
        message = self.manager.add_message("u1", self.note, "thanks")

        assert message["author"] == "user" and message["read"] is True and message["kind"] == "message"

    def test_an_mcp_reply_is_unread_with_its_label_until_the_note_is_read(self):
        self.manager.add_message("u1", self.note, "fixed it", actor=MCP)

        before = self.manager.get("u1", self.note)
        assert before["unread_count"] == 1 and before["has_unread_reply"] is True
        assert before["thread"][0]["origin_label"] == "Claude Desktop" and before["thread"][0]["read"] is False

        assert self.manager.mark_read("u1", self.note) == {"note_id": self.note, "unread_count": 0}

        after = self.manager.get("u1", self.note)
        assert after["unread_count"] == 0 and after["thread"][0]["read"] is True

    def test_reading_never_happens_on_get(self):
        self.manager.add_message("u1", self.note, "x", actor=MCP)

        self.manager.get("u1", self.note)

        assert self.manager.get("u1", self.note)["unread_count"] == 1

    def test_a_follow_up_generation_is_linked_and_reported(self):
        self.add_generation("g9")
        self.add_output("n9", "g9")

        message = self.manager.add_message("u1", self.note, "rerun", "g9", MCP)

        assert message["follow_up"] == {
            "generation_id": "g9", "status": message["follow_up"]["status"], "available": True,
            "thumbnail_url": "/api/media/files/n9?size=medium",
        }
        assert self.manager.get("u1", self.note)["linked_generation_ids"] == ["g9"]

    def test_a_follow_up_that_was_deleted_later_is_reported_unavailable(self):
        self.add_generation("g9")
        self.manager.add_message("u1", self.note, "rerun", "g9", MCP)
        with self.db.get_cursor() as cursor:
            cursor.execute("DELETE FROM generations WHERE id = 'g9'")

        follow_up = self.manager.get("u1", self.note)["thread"][0]["follow_up"]

        assert follow_up["available"] is False and follow_up["thumbnail_url"] is None

    def test_a_follow_up_must_be_the_users_own_generation(self):
        self.add_generation("g8", user_id="u2")

        for generation_id in ("missing", "g8"):
            with pytest.raises(NoteInvalid):
                self.manager.add_message("u1", self.note, "x", generation_id, MCP)

    def test_an_empty_reply_is_rejected(self):
        with pytest.raises(NoteInvalid):
            self.manager.add_message("u1", self.note, "  ")

    def test_a_reply_bumps_the_note_to_the_top_of_the_inbox(self):
        other = self.manager.create_for_output("u1", "f1", {"text": "newer"})["id"]

        self.manager.add_message("u1", self.note, "ping")

        assert [n["id"] for n in self.manager.inbox("u1")["notes"]] == [self.note, other]

    def test_resolving_over_mcp_is_labelled_and_idempotent(self):
        first = self.manager.resolve("u1", self.note, "done", None, MCP)
        again = self.manager.resolve("u1", self.note, "done", None, MCP)
        note = self.manager.get("u1", self.note)

        assert first == again == {"note_id": self.note, "status": "resolved"}
        assert note["resolved_by"] == "mcp" and note["resolved_by_label"] == "Claude Desktop"
        assert [(m["kind"], m["text"], m["author"]) for m in note["thread"]] == [("resolve", "done", "mcp")]

    def test_mark_read_many_counts_only_the_owners_notes(self):
        self.manager.add_message("u1", self.note, "x", actor=MCP)

        assert self.manager.mark_read_many("u1", [self.note, "missing"]) == {"updated": 1}
        assert self.manager.mark_read_many("u2", [self.note]) == {"updated": 0}
        assert self.manager.get("u1", self.note)["unread_count"] == 0

    def test_a_second_read_changes_nothing(self):
        self.manager.add_message("u1", self.note, "x", actor=MCP)
        self.manager.mark_read("u1", self.note)

        assert self.manager.mark_read_many("u1", [self.note]) == {"updated": 0}

    def test_resolving_an_already_resolved_note_still_keeps_the_closing_words_and_link(self):
        self.add_generation("g9")
        self.manager.resolve("u1", self.note, actor=MCP)

        self.manager.resolve("u1", self.note, "one more thing", "g9", MCP)

        detail = self.manager.get("u1", self.note)
        assert detail["status"] == "resolved"
        assert [(m["kind"], m["text"]) for m in detail["thread"]] == [("resolve", ""), ("message", "one more thing")]
        assert detail["linked_generation_ids"] == ["g9"]

    def test_mark_read_many_validates_its_input(self):
        with pytest.raises(NoteInvalid):
            self.manager.mark_read_many("u1", "x")
        with pytest.raises(NoteInvalid):
            self.manager.mark_read_many("u1", ["x"] * 201)


class TestObservers(ManagerTestBase):
    def test_every_write_is_announced_and_a_failing_observer_does_not_break_the_write(self):
        events = []
        self.manager.observe(lambda event, note, actor, message: (_ for _ in ()).throw(RuntimeError("boom")))
        self.manager.observe(lambda event, note, actor, message: events.append((event, message is not None)))

        note = self.manager.create_for_output("u1", "f1", {"text": "x"})["id"]
        self.manager.add_message("u1", note, "hi")
        self.manager.patch("u1", note, {"text": "y"})
        self.manager.add_message("u1", note, "from claude", actor=MCP)
        self.manager.mark_read("u1", note)
        self.manager.resolve("u1", note)
        self.manager.resolve("u1", note, "late words")
        self.manager.delete("u1", note)

        assert events == [
            ("created", False), ("message", True), ("updated", False), ("message", True), ("read", False),
            ("resolved", True), ("message", True), ("deleted", False),
        ]


class TestTags(ManagerTestBase):
    def test_tags_are_per_user(self):
        self.manager.replace_tags("u1", [{"label": "Mine"}])

        assert [t["key"] for t in self.manager.tags("u1")] == ["mine"]
        assert "faces" in [t["key"] for t in self.manager.tags("u2")]

    def test_an_empty_list_resets_to_the_defaults(self):
        self.manager.replace_tags("u1", [{"label": "Mine"}])

        assert "faces" in [t["key"] for t in self.manager.replace_tags("u1", [])]
