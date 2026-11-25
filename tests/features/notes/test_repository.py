from src.features.notes.records import NoteCounts
from tests.features.notes.support import NotesTestBase, at


class TestRepository(NotesTestBase):
    def setUp(self):
        super().setUp()
        self.add_generation("g1")
        self.add_output("f1", "g1")
        self.add_output("f2", "g1")

    def test_a_note_round_trips_its_json_columns(self):
        self.make_note("n1", output_id="f1", generation_id="g1", tags=["faces", "hands"],
                       pin={"kind": "box", "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4},
                       time_start_ms=1200, time_end_ms=2400)

        note = self.repository.get("u1", "n1")

        assert note.tags == ["faces", "hands"]
        assert note.pin == {"kind": "box", "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}
        assert (note.time_start_ms, note.time_end_ms) == (1200, 2400)
        assert note.created_at == at(0)

    def test_another_owner_cannot_read_update_or_delete_a_note(self):
        self.make_note("n1", output_id="f1", generation_id="g1")

        assert self.repository.get("u2", "n1") is None
        assert self.repository.update("u2", "n1", {"text": "x"}) is None
        assert self.repository.delete("u2", "n1") is False
        assert self.repository.get("u1", "n1").text == "text"

    def test_update_changes_only_the_named_columns(self):
        self.make_note("n1", output_id="f1", generation_id="g1", tags=["faces"])

        note = self.repository.update("u1", "n1", {"text": "new", "pin": {"kind": "point", "x": 0.5, "y": 0.5}}, now=at(5))

        assert note.text == "new"
        assert note.tags == ["faces"]
        assert note.pin["kind"] == "point"
        assert note.updated_at == at(5)

    def test_update_can_clear_the_pin(self):
        self.make_note("n1", output_id="f1", generation_id="g1", pin={"kind": "point", "x": 0.5, "y": 0.5})

        assert self.repository.update("u1", "n1", {"pin": None}).pin is None

    def test_update_rejects_unknown_columns(self):
        self.make_note("n1", output_id="f1", generation_id="g1")

        with self.assertRaises(ValueError):
            self.repository.update("u1", "n1", {"owner_user_id": "u2"})

    def test_notes_of_a_target_come_back_in_creation_order(self):
        self.make_note("b", output_id="f1", generation_id="g1", minutes=2)
        self.make_note("a", output_id="f1", generation_id="g1", minutes=1)
        self.make_note("c", output_id="f2", generation_id="g1", minutes=0)

        assert [n.id for n in self.repository.list_for_target("u1", output_id="f1")] == ["a", "b"]
        assert [n.id for n in self.repository.list_for_outputs("u1", ["f1", "f2"])] == ["c", "a", "b"]

    def test_a_library_target_unions_the_item_and_its_source_output(self):
        self.add_upload("up1", source_generation_id="g1", source_output_id="f1")
        self.make_note("own", library_item_id="up1", minutes=2)
        self.make_note("shared", output_id="f1", generation_id="g1", minutes=1)
        self.make_note("other", output_id="f2", generation_id="g1", minutes=0)

        notes = self.repository.list_for_target("u1", output_id="f1", library_item_id="up1")

        assert [n.id for n in notes] == ["shared", "own"]

    def test_other_owners_notes_are_never_listed(self):
        self.make_note("n1", owner="u2", output_id="f1", generation_id="g1")

        assert self.repository.list_for_outputs("u1", ["f1"]) == []
        assert self.repository.count_for_output("u1", "f1") == 0

    def test_count_for_output(self):
        self.make_note(output_id="f1", generation_id="g1")
        self.make_note(output_id="f1", generation_id="g1")

        assert self.repository.count_for_output("u1", "f1") == 2

    def test_messages_keep_order_and_drive_the_activity_summary(self):
        self.make_note("n1", output_id="f1", generation_id="g1")
        self.make_message("n1", author="user", minutes=1)
        self.make_message("n1", author="mcp", minutes=2, follow_up_generation_id="g9")
        self.make_message("n1", author="mcp", minutes=3, follow_up_generation_id="g9", read_at=at(4))

        activity = self.repository.activity(["n1"])["n1"]

        assert [m.author for m in self.repository.list_messages("n1")] == ["user", "mcp", "mcp"]
        assert (activity.messages, activity.unread, activity.follow_ups) == (3, 1, ["g9"])

    def test_an_mcp_note_counts_as_unread_until_seen(self):
        self.make_note("n1", output_id="f1", generation_id="g1", origin="mcp")
        self.make_message("n1", author="mcp")

        assert self.repository.unread_counts("u1", ["n1"]) == {"n1": 2}
        assert self.repository.mark_read("u1", ["n1"], at(9)) == ["n1"]
        assert self.repository.unread_counts("u1", ["n1"]) == {"n1": 0}
        assert self.repository.get("u1", "n1").seen_at == at(9)

    def test_marking_read_never_touches_another_owners_note(self):
        self.make_note("n1", owner="u2", output_id="f1", generation_id="g1", origin="mcp")

        assert self.repository.mark_read("u1", ["n1"], at(1)) == []
        assert self.repository.unread_counts("u2", ["n1"]) == {"n1": 1}

    def test_user_replies_are_never_unread(self):
        self.make_note("n1", output_id="f1", generation_id="g1")
        self.make_message("n1", author="user")

        assert self.repository.unread_counts("u1", ["n1"]) == {"n1": 0}

    def test_the_inbox_is_newest_activity_first_and_pages_by_cursor(self):
        for index in range(5):
            self.make_note(f"n{index}", output_id="f1", generation_id="g1", minutes=index)

        first, cursor = self.repository.list_inbox("u1", limit=2)
        second, cursor2 = self.repository.list_inbox("u1", limit=2, after=cursor)
        third, cursor3 = self.repository.list_inbox("u1", limit=2, after=cursor2)

        assert [n.id for n in first] == ["n4", "n3"]
        assert [n.id for n in second] == ["n2", "n1"]
        assert [n.id for n in third] == ["n0"]
        assert cursor3 is None

    def test_the_inbox_filters(self):
        self.add_generation("g2", preset_id="other", mode="video")
        self.add_output("f3", "g2")
        self.add_upload("up1")
        self.make_note("a", output_id="f1", generation_id="g1", tags=["faces"])
        self.make_note("b", output_id="f3", generation_id="g2", status="resolved", tags=["hands"])
        self.make_note("c", library_item_id="up1", origin="mcp")

        def ids(**kw):
            return sorted(n.id for n in self.repository.list_inbox("u1", **kw)[0])

        assert ids(source="history") == ["a", "b"]
        assert ids(source="library") == ["c"]
        assert ids(status="resolved") == ["b"]
        assert ids(preset="other") == ["b"]
        assert ids(mode="video") == ["b"]
        assert ids(tag="faces") == ["a"]
        assert ids(generation_id="g1") == ["a"]
        assert ids(has_unread=True) == ["c"]

    def test_the_inbox_never_returns_another_owners_notes(self):
        self.make_note("a", owner="u2", output_id="f1", generation_id="g1")

        assert self.repository.list_inbox("u1")[0] == []
        assert self.repository.inbox_counts("u1") == NoteCounts()

    def test_inbox_counts_split_by_status(self):
        self.make_note("a", output_id="f1", generation_id="g1")
        self.make_note("b", output_id="f1", generation_id="g1", status="resolved")
        self.make_note("c", output_id="f1", generation_id="g1", origin="mcp")

        counts = self.repository.inbox_counts("u1")

        assert (counts.open, counts.resolved, counts.total, counts.unread) == (2, 1, 3, 1)

    def test_generation_counts_are_grouped_and_owner_scoped(self):
        self.add_generation("g2")
        self.make_note(output_id="f1", generation_id="g1")
        self.make_note(output_id="f1", generation_id="g1", status="resolved")
        self.make_note(output_id="f2", generation_id="g1", origin="mcp")
        self.make_note(owner="u2", output_id="f2", generation_id="g1")

        counts = self.repository.counts_for_generations("u1", ["g1", "g2"])

        assert (counts["g1"].open, counts["g1"].resolved, counts["g1"].unread) == (2, 1, 1)
        assert "g2" not in counts

    def test_library_counts_include_the_source_output_thread(self):
        self.add_upload("up1", source_generation_id="g1", source_output_id="f1")
        self.add_upload("up2")
        self.make_note(library_item_id="up1")
        self.make_note(output_id="f1", generation_id="g1", origin="mcp")
        self.make_note(output_id="f2", generation_id="g1")
        self.make_note(library_item_id="up2", status="resolved")

        counts = self.repository.counts_for_library("u1", [("up1", "f1"), ("up2", None), ("up3", None)])

        assert (counts["up1"].open, counts["up1"].unread) == (2, 1)
        assert (counts["up2"].open, counts["up2"].resolved) == (0, 1)
        assert "up3" not in counts

    def test_tags_replace_in_order(self):
        self.repository.replace_tags("u1", [{"key": "b", "label": "B"}, {"key": "a", "label": "A", "scope": "video"}])

        tags = self.repository.list_tags("u1")

        assert [(t.key, t.scope, t.position) for t in tags] == [("b", "all", 0), ("a", "video", 1)]
        assert self.repository.list_tags("u2") == []

    def test_deleting_an_output_removes_its_notes(self):
        self.make_note("n1", output_id="f1", generation_id="g1")
        self.make_message("n1")

        with self.db.get_cursor() as cursor:
            cursor.execute("DELETE FROM files WHERE id = 'f1'")

        assert self.repository.get("u1", "n1") is None
        assert self.repository.list_messages("n1") == []
