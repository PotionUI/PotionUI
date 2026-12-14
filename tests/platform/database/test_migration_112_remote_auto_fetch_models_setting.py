import contextlib
import io

from tests.platform.database._support import MigrationCase


class TestMigration112RemoteAutoFetchModelsSetting(MigrationCase):
    MIGRATION = "112_remote_auto_fetch_models_setting"
    PREREQUISITES = ("001_baseline",)

    def run_up(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.migration.up()

    def setting_rows(self):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "SELECT value, value_type, type, description FROM settings WHERE key = 'remote.auto_fetch_models'"
            )
            return cursor.fetchall()

    def test_seeds_the_setting_switched_on(self):
        self.run_up()

        rows = self.setting_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["value"], "true")
        self.assertEqual(rows[0]["value_type"], "boolean")
        self.assertEqual(rows[0]["type"], "SYSTEM")
        self.assertEqual(rows[0]["description"], "Remote GPUs download the models a generation needs on their own.")

    def test_runs_twice_without_duplicating_or_resetting_the_value(self):
        self.run_up()
        with self.db.get_cursor() as cursor:
            cursor.execute("UPDATE settings SET value = 'false' WHERE key = 'remote.auto_fetch_models'")
        self.run_up()

        rows = self.setting_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["value"], "false")
