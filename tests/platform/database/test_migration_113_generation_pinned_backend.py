import contextlib
import io

from tests.platform.database._support import MigrationCase

USERS_KEY = "generation.backend_pin_users"
IDS_KEY = "generation.backend_pin_allowed_ids"


class TestMigration113GenerationPinnedBackend(MigrationCase):
    MIGRATION = "113_generation_pinned_backend"
    PREREQUISITES = ("001_baseline",)

    def run_up(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.migration.up()

    def setting(self, key):
        with self.db.get_cursor() as cursor:
            cursor.execute("SELECT value, value_type, type FROM settings WHERE key = ?", (key,))
            return cursor.fetchall()

    def test_adds_a_nullable_pinned_backend_column(self):
        self.assertNotIn("pinned_backend_id", self.columns("generations"))

        self.run_up()

        self.assertIn("pinned_backend_id", self.columns("generations"))

    def test_existing_rows_read_as_not_pinned(self):
        with self.db.get_cursor() as cursor:
            cursor.execute("PRAGMA foreign_keys = OFF")
            cursor.execute(
                "INSERT INTO generations (id, preset_id, preset_version, form_data, user_id, status, progress, mode) "
                "VALUES ('g1', 'p', '1', '{}', 'u', 'completed', 0, 'txt2img')"
            )

        self.run_up()

        with self.db.get_cursor() as cursor:
            cursor.execute("SELECT pinned_backend_id FROM generations WHERE id = 'g1'")
            self.assertIsNone(cursor.fetchone()[0])

    def test_seeds_both_settings_switched_off_and_admin_only(self):
        self.run_up()

        users = self.setting(USERS_KEY)
        ids = self.setting(IDS_KEY)
        self.assertEqual([(r["value"], r["value_type"], r["type"]) for r in users], [("false", "boolean", "SYSTEM")])
        self.assertEqual([(r["value"], r["value_type"], r["type"]) for r in ids], [("[]", "json", "SYSTEM")])

    def test_runs_twice_without_duplicating_or_resetting_anything(self):
        self.run_up()
        with self.db.get_cursor() as cursor:
            cursor.execute("UPDATE settings SET value = 'true' WHERE key = ?", (USERS_KEY,))
        self.run_up()

        self.assertEqual([r["value"] for r in self.setting(USERS_KEY)], ["true"])
        self.assertEqual(len(self.setting(IDS_KEY)), 1)
