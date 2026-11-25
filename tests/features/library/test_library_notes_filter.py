from types import SimpleNamespace

from src.features.library import operations
from src.features.library.collaborators import LibraryCollaborators
from src.features.library.repository import LibraryRepository
from src.features.media.upload_repository import UploadRepository
from tests.features.notes.support import NotesTestBase


class TestLibraryNotes(NotesTestBase):
    def setUp(self):
        super().setUp()
        self.add_generation("g1")
        self.add_output("f1", "g1")
        self.collaborators = LibraryCollaborators(
            repository=LibraryRepository(),
            upload_repository=UploadRepository(),
            tag_repository=SimpleNamespace(get_upload_tags_bulk=lambda ids: {}, get_upload_tags=lambda i: []),
            file_repository=None,
            file_resolver=None,
            file_store=None,
            storage_driver=None,
            note_counts=self.repository.counts_for_library,
        )
        self.add_upload("own")
        self.add_upload("copy", source_generation_id="g1", source_output_id="f1")
        self.add_upload("legacy", source_generation_id="g1")
        self.add_upload("quiet")
        self.add_upload("resolved")
        self.make_note(library_item_id="own")
        self.make_note(output_id="f1", generation_id="g1", origin="mcp")
        self.make_note(library_item_id="resolved", status="resolved")

    def listing(self, **kw):
        return operations.list_items(self.collaborators, "u1", **kw)

    def test_the_filter_keeps_items_with_an_open_note_of_their_own_or_of_their_source_output(self):
        result = self.listing(has_open_notes=True)

        assert {i.id for i in result.items} == {"own", "copy"}
        assert result.total == 2

    def test_a_legacy_copy_does_not_see_the_generation_thread(self):
        items = {i.id: i for i in self.listing().items}

        assert items["legacy"].notes_total == 0

    def test_items_carry_counts_and_the_source_output(self):
        items = {i.id: i for i in self.listing().items}

        assert (items["own"].notes_open, items["own"].notes_total, items["own"].has_unread_reply) == (1, 1, False)
        assert (items["copy"].notes_open, items["copy"].has_unread_reply, items["copy"].source_output_id) == (1, True, "f1")
        assert (items["resolved"].notes_open, items["resolved"].notes_total) == (0, 1)
        assert (items["quiet"].notes_open, items["quiet"].notes_total, items["quiet"].has_unread_reply) == (0, 0, False)

    def test_other_users_notes_are_not_counted(self):
        self.make_note(owner="u2", library_item_id="quiet")
        self.make_note(owner="u2", output_id="f1", generation_id="g1")

        items = {i.id: i for i in self.listing().items}

        assert items["quiet"].notes_total == 0
        assert items["copy"].notes_total == 1

    def test_facets_report_the_items_with_open_notes(self):
        assert operations.get_facets(self.collaborators, "u1").has_open_notes == 2
        assert operations.get_facets(self.collaborators, "u2").has_open_notes == 0

    def test_get_item_carries_the_counts(self):
        item = operations.get_item(self.collaborators, "copy", "u1")

        assert (item.notes_open, item.notes_total) == (1, 1)

    def test_without_a_note_source_the_fields_default(self):
        bare = LibraryCollaborators(**{**self.collaborators.__dict__, "note_counts": None})

        item = operations.list_items(bare, "u1").items[0]

        assert (item.notes_open, item.notes_total, item.has_unread_reply) == (0, 0, False)
