import contextlib
import io
import sqlite3

from tests.platform.database._support import MigrationCase


class TestMigration109GenerationNotes(MigrationCase):
    MIGRATION = "109_generation_notes"
    PREREQUISITES = ("001_baseline", "075_uploads_source_generation_id", "108_uploads_source_output_id")

    def pre_state(self):
        with self.db.get_cursor() as cursor:
            cursor.execute("INSERT INTO users (id, username, email, password_hash) VALUES ('u1', 'u1', 'u1@x.io', 'h')")
            cursor.execute("INSERT INTO generations (id, preset_id, form_data, user_id) VALUES ('g1', 'p', '{}', 'u1')")
            cursor.execute("INSERT INTO files (id, file_path, file_type, user_id) VALUES ('f1', 'a.png', 'IMAGE', 'u1')")
            cursor.execute("INSERT INTO generation_files (id, generation_id, file_id) VALUES ('gf1', 'g1', 'f1')")
            cursor.execute(
                "INSERT INTO uploads (id, user_id, filename, media_type) VALUES ('up1', 'u1', 'up1.png', 'image')"
            )

    def run_up(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.migration.up()

    def add_note(self, note_id, output_id, generation_id, library_item_id):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO generation_notes (id, owner_user_id, output_id, generation_id, library_item_id, text, "
                "created_at, updated_at, last_activity_at) VALUES (?, 'u1', ?, ?, ?, 't', 'x', 'x', 'x')",
                (note_id, output_id, generation_id, library_item_id),
            )

    def count(self, table):
        with self.db.get_cursor() as cursor:
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            return cursor.fetchone()[0]

    def test_it_creates_the_tables(self):
        self.run_up()

        assert {"id", "owner_user_id", "output_id", "status", "pin", "time_start_ms"} <= self.columns("generation_notes")
        assert {"note_id", "author", "kind", "follow_up_generation_id", "read_at"} <= self.columns("generation_note_messages")
        assert {"user_id", "key", "label", "scope", "position"} <= self.columns("note_tags")

    def test_it_runs_twice(self):
        self.run_up()
        self.run_up()

        assert self.count("generation_notes") == 0

    def test_a_note_targets_exactly_one_thing(self):
        self.run_up()
        self.add_note("n1", "f1", "g1", None)
        self.add_note("n2", None, None, "up1")

        for args in (("n3", None, None, None), ("n4", "f1", "g1", "up1"), ("n5", "f1", None, None)):
            with self.assertRaises(sqlite3.IntegrityError):
                self.add_note(*args)

    def test_deleting_the_output_removes_its_notes_and_messages(self):
        self.run_up()
        self.add_note("n1", "f1", "g1", None)
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO generation_note_messages (id, note_id, author, created_at) VALUES ('m1', 'n1', 'mcp', 'x')"
            )
            cursor.execute("DELETE FROM files WHERE id = 'f1'")

        assert self.count("generation_notes") == 0
        assert self.count("generation_note_messages") == 0

    def test_deleting_the_generation_removes_its_notes(self):
        self.run_up()
        self.add_note("n1", "f1", "g1", None)
        with self.db.get_cursor() as cursor:
            cursor.execute("DELETE FROM generations WHERE id = 'g1'")

        assert self.count("generation_notes") == 0

    def test_deleting_the_library_item_removes_its_notes(self):
        self.run_up()
        self.add_note("n1", None, None, "up1")
        with self.db.get_cursor() as cursor:
            cursor.execute("DELETE FROM uploads WHERE id = 'up1'")

        assert self.count("generation_notes") == 0

    def test_deleting_the_user_removes_notes_and_tags(self):
        self.run_up()
        self.add_note("n1", "f1", "g1", None)
        with self.db.get_cursor() as cursor:
            cursor.execute("INSERT INTO note_tags (user_id, key, label, position) VALUES ('u1', 'faces', 'Faces', 0)")
            cursor.execute("DELETE FROM users WHERE id = 'u1'")

        assert self.count("generation_notes") == 0
        assert self.count("note_tags") == 0
