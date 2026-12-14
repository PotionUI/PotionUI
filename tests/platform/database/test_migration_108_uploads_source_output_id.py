import contextlib
import io

from tests.platform.database._support import MigrationCase


class TestMigration108UploadsSourceOutputId(MigrationCase):
    MIGRATION = "108_uploads_source_output_id"
    PREREQUISITES = ("001_baseline", "075_uploads_source_generation_id")

    def pre_state(self):
        with self.db.get_cursor() as cursor:
            cursor.execute("INSERT INTO users (id, username, email, password_hash) VALUES ('u1', 'u1', 'u1@x.io', 'h')")
            cursor.execute("INSERT INTO generations (id, preset_id, form_data, user_id) VALUES ('g1', 'p', '{}', 'u1')")
            cursor.execute("INSERT INTO generations (id, preset_id, form_data, user_id) VALUES ('g2', 'p', '{}', 'u1')")
            cursor.execute("INSERT INTO generations (id, preset_id, form_data, user_id) VALUES ('g3', 'p', '{}', 'u1')")

    def run_up(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.migration.up()

    def add_file(self, file_id, generation_id, path, final):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO files (id, file_path, file_type, user_id, is_final) VALUES (?, ?, 'IMAGE', 'u1', ?)",
                (file_id, path, int(final)),
            )
            cursor.execute(
                "INSERT INTO generation_files (id, generation_id, file_id) VALUES (?, ?, ?)",
                (f"gf-{file_id}", generation_id, file_id),
            )

    def add_upload(self, upload_id, generation_id, original):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO uploads (id, user_id, filename, original_filename, media_type, source_generation_id) "
                "VALUES (?, 'u1', ?, ?, 'image', ?)",
                (upload_id, f"{upload_id}.png", original, generation_id),
            )

    def source_output(self, upload_id):
        with self.db.get_cursor() as cursor:
            cursor.execute("SELECT source_output_id FROM uploads WHERE id = ?", (upload_id,))
            return cursor.fetchone()[0]

    def test_it_adds_the_column(self):
        self.run_up()

        assert "source_output_id" in self.columns("uploads")

    def test_it_runs_twice(self):
        self.run_up()
        self.run_up()

        assert "source_output_id" in self.columns("uploads")

    def test_backfill_matches_the_output_by_filename(self):
        self.add_file("f1", "g1", "generations/g1/a.png", False)
        self.add_file("f2", "g1", "generations/g1/b.png", False)
        self.add_upload("up1", "g1", "b.png")

        self.run_up()

        assert self.source_output("up1") == "f2"

    def test_backfill_matches_windows_style_paths(self):
        self.add_file("f1", "g1", "generations\\g1\\a.png", False)
        self.add_file("f2", "g1", "generations\\g1\\b.png", False)
        self.add_upload("up1", "g1", "a.png")

        self.run_up()

        assert self.source_output("up1") == "f1"

    def test_backfill_falls_back_to_the_single_final_output(self):
        self.add_file("f1", "g2", "generations/g2/a.png", False)
        self.add_file("f2", "g2", "generations/g2/b.png", True)
        self.add_upload("up1", "g2", None)

        self.run_up()

        assert self.source_output("up1") == "f2"

    def test_a_named_copy_with_no_matching_output_stays_null_even_with_one_final(self):
        self.add_file("f1", "g2", "generations/g2/a.png", False)
        self.add_file("f2", "g2", "generations/g2/b.png", True)
        self.add_upload("up1", "g2", "a-renamed.png")

        self.run_up()

        assert self.source_output("up1") is None

    def test_ambiguous_rows_stay_null(self):
        self.add_file("f1", "g3", "generations/g3/a.png", True)
        self.add_file("f2", "g3", "generations/g3/b.png", True)
        self.add_upload("up1", "g3", "renamed.png")

        self.run_up()

        assert self.source_output("up1") is None

    def test_uploads_without_a_generation_stay_null(self):
        self.add_upload("up1", None, "a.png")

        self.run_up()

        assert self.source_output("up1") is None

    def test_an_existing_value_is_kept(self):
        self.add_file("f1", "g1", "generations/g1/a.png", True)
        self.add_upload("up1", "g1", "a.png")
        self.run_up()
        with self.db.get_cursor() as cursor:
            cursor.execute("UPDATE uploads SET source_output_id = 'manual' WHERE id = 'up1'")

        self.run_up()

        assert self.source_output("up1") == "manual"
