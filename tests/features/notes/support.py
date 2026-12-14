from datetime import datetime, timedelta, timezone

from src.features.notes.records import Note, NoteMessage
from src.features.notes.repository import NoteRepository
from tests.fixtures.persistence_base import PersistenceTestBase

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def at(minutes):
    return T0 + timedelta(minutes=minutes)


class NotesTestBase(PersistenceTestBase):
    def setUp(self):
        super().setUp()
        self.repository = NoteRepository()
        self.create_test_user("u1", "u1", "u1@example.com")
        self.create_test_user("u2", "u2", "u2@example.com")
        self.counter = 0

    def add_generation(self, generation_id, user_id="u1", preset_id="p", mode="txt2img"):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO generations (id, preset_id, form_data, user_id, mode) VALUES (?, ?, '{}', ?, ?)",
                (generation_id, preset_id, user_id, mode),
            )
        return generation_id

    def add_output(self, file_id, generation_id, user_id="u1", file_type="IMAGE", final=True, fps=None, duration=None):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO files (id, file_path, file_type, user_id, is_final, fps, duration_seconds, width, height) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 100, 50)",
                (file_id, f"generations/{generation_id}/{file_id}.png", file_type, user_id, int(final), fps, duration),
            )
            cursor.execute(
                "INSERT INTO generation_files (id, generation_id, file_id) VALUES (?, ?, ?)",
                (f"gf-{file_id}", generation_id, file_id),
            )
        return file_id

    def add_upload(self, upload_id, user_id="u1", source_generation_id=None, source_output_id=None, media_type="image"):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO uploads (id, user_id, filename, media_type, source_generation_id, source_output_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (upload_id, user_id, f"{upload_id}.png", media_type, source_generation_id, source_output_id),
            )
        return upload_id

    def make_note(self, note_id=None, owner="u1", output_id=None, generation_id=None, library_item_id=None,
                  minutes=0, **overrides):
        self.counter += 1
        values = dict(
            id=note_id or f"n{self.counter}",
            owner_user_id=owner,
            output_id=output_id,
            generation_id=generation_id,
            library_item_id=library_item_id,
            status="open",
            text="text",
            created_at=at(minutes),
            updated_at=at(minutes),
            last_activity_at=at(minutes),
        )
        values.update(overrides)
        return self.repository.insert(Note(**values))

    def make_message(self, note_id, author="mcp", kind="message", minutes=1, **overrides):
        self.counter += 1
        values = dict(id=f"m{self.counter}", note_id=note_id, author=author, kind=kind, text="reply",
                      created_at=at(minutes))
        values.update(overrides)
        return self.repository.add_message(NoteMessage(**values))


class ManagerTestBase(NotesTestBase):
    def setUp(self):
        super().setUp()
        from src.features.notes.manager import NoteManager
        from src.features.notes.presenter import NotePresenter
        from src.features.notes.subject_repository import NoteSubjects

        self.minute = 0
        self.key_names = {}
        self.subjects = NoteSubjects()
        self.presenter = NotePresenter(
            self.repository, self.subjects, key_names=lambda owner, ids: {i: self.key_names[i] for i in ids if i in self.key_names}
        )
        self.manager = NoteManager(self.repository, self.subjects, self.presenter, clock=self.tick)
        self.add_generation("g1")
        self.add_output("f1", "g1")
        self.add_output("f2", "g1")
        self.add_generation("gv")
        self.add_output("v1", "gv", file_type="VIDEO", fps=24.0, duration=5.0)

    def tick(self):
        self.minute += 1
        return at(self.minute)
