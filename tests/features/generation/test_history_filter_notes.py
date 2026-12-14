from src.features.generation.history_filter import HistoryFilter, history_filter_query
from src.features.generation.history_query import GenerationHistoryQuery
from src.features.generation.repository import GenerationRepository
from tests.features.notes.support import NotesTestBase


class TestHistoryNotes(NotesTestBase):
    def setUp(self):
        super().setUp()
        self.generations = GenerationRepository()
        self.query = GenerationHistoryQuery(
            self.generations,
            note_counts=self.repository.counts_for_generations,
            note_facets=self.repository.open_generation_facets,
        )
        for generation_id in ("g-open", "g-resolved", "g-none", "g-unread"):
            self.add_generation(generation_id)
            self.add_output(f"f-{generation_id}", generation_id)
        self.make_note(output_id="f-g-open", generation_id="g-open")
        self.make_note(output_id="f-g-open", generation_id="g-open", status="resolved")
        self.make_note(output_id="f-g-resolved", generation_id="g-resolved", status="resolved")
        self.make_note(output_id="f-g-unread", generation_id="g-unread", origin="mcp")

    def ids(self, **filters):
        result = self.query.get_history(HistoryFilter(user_id="u1", **filters), limit=50)
        return {item["id"] for item in result["generations"]}, result

    def test_the_filter_keeps_only_generations_with_an_open_note(self):
        ids, result = self.ids(has_open_notes=True)

        assert ids == {"g-open", "g-unread"}
        assert result["total"] == 2

    def test_without_the_filter_everything_is_listed(self):
        ids, result = self.ids()

        assert ids == {"g-open", "g-resolved", "g-none", "g-unread"}
        assert result["total"] == 4

    def test_the_query_dependency_carries_the_flag(self):
        assert history_filter_query(has_open_notes=True).has_open_notes is True
        assert history_filter_query().has_open_notes is False

    def test_the_candidate_set_path_honours_the_filter(self):
        matching = self.generations.matching_generation_ids(
            ["g-open", "g-resolved", "g-none"], HistoryFilter(user_id="u1", has_open_notes=True)
        )

        assert matching == ["g-open"]

    def test_items_carry_their_counts_and_default_to_zero(self):
        _, result = self.ids()
        items = {item["id"]: item for item in result["generations"]}

        assert (items["g-open"]["notes_open"], items["g-open"]["notes_total"], items["g-open"]["has_unread_reply"]) == (1, 2, False)
        assert (items["g-resolved"]["notes_open"], items["g-resolved"]["notes_total"]) == (0, 1)
        assert (items["g-none"]["notes_open"], items["g-none"]["notes_total"], items["g-none"]["has_unread_reply"]) == (0, 0, False)
        assert items["g-unread"]["has_unread_reply"] is True

    def test_another_users_notes_are_never_counted(self):
        self.add_generation("g-theirs", user_id="u2")
        self.add_output("f-theirs", "g-theirs", user_id="u2")
        self.make_note(owner="u2", output_id="f-theirs", generation_id="g-theirs")
        self.make_note(owner="u2", output_id="f-g-open", generation_id="g-open")

        _, mine = self.ids()
        theirs = self.query.get_history(HistoryFilter(user_id="u2"), limit=50)["generations"]

        assert {i["id"]: i["notes_total"] for i in mine["generations"]}["g-open"] == 2
        assert [(i["id"], i["notes_open"]) for i in theirs] == [("g-theirs", 1)]

    def test_a_filter_for_one_user_ignores_the_other_users_notes_on_the_same_generation(self):
        self.make_note(owner="u2", output_id="f-g-none", generation_id="g-none")

        ids, _ = self.ids(has_open_notes=True)

        assert "g-none" not in ids

    def test_get_by_id_carries_the_same_fields(self):
        detail = self.query.get_by_id("g-open", "u1")

        assert (detail["notes_open"], detail["notes_total"], detail["has_unread_reply"]) == (1, 2, False)
        assert self.query.get_by_id("g-none", "u1")["notes_total"] == 0

    def test_facets_count_the_generations_with_open_notes(self):
        assert self.query.get_facets("u1")["notes"] == {"open_generations": 2}
        assert self.query.get_facets("u2")["notes"] == {"open_generations": 0}

    def test_without_note_sources_every_item_still_has_the_fields(self):
        bare = GenerationHistoryQuery(self.generations)

        item = bare.get_history(HistoryFilter(user_id="u1"), limit=1)["generations"][0]

        assert (item["notes_open"], item["notes_total"], item["has_unread_reply"]) == (0, 0, False)
        assert bare.get_facets("u1")["notes"] == {"open_generations": 0}


class TestNoteTagFilter(NotesTestBase):
    def setUp(self):
        super().setUp()
        self.generations = GenerationRepository()
        for generation_id in ("g-open-tag", "g-resolved-tag", "g-split", "g-other"):
            self.add_generation(generation_id)
            self.add_output(f"f-{generation_id}", generation_id)
        self.make_note(output_id="f-g-open-tag", generation_id="g-open-tag", tags=["faces"])
        self.make_note(output_id="f-g-resolved-tag", generation_id="g-resolved-tag", tags=["faces"], status="resolved")
        self.make_note(output_id="f-g-split", generation_id="g-split", tags=["faces"], status="resolved")
        self.make_note(output_id="f-g-split", generation_id="g-split", tags=["hands"])
        self.make_note(output_id="f-g-other", generation_id="g-other", tags=["hands"])

    def ids(self, **filters):
        return {g.id for g in self.generations.get_all(HistoryFilter(user_id="u1", **filters), limit=50)}

    def test_a_tag_alone_matches_any_note_with_the_tag(self):
        assert self.ids(note_tag="faces") == {"g-open-tag", "g-resolved-tag", "g-split"}

    def test_a_tag_with_open_notes_needs_one_open_note_carrying_the_tag(self):
        assert self.ids(note_tag="faces", has_open_notes=True) == {"g-open-tag"}

    def test_open_notes_alone_ignore_tags(self):
        assert self.ids(has_open_notes=True) == {"g-open-tag", "g-split", "g-other"}

    def test_another_users_tagged_notes_do_not_count(self):
        self.make_note(owner="u2", output_id="f-g-other", generation_id="g-other", tags=["faces"])

        assert "g-other" not in self.ids(note_tag="faces")
