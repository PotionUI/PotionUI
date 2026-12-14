import contextlib
import io

from tests.platform.database._support import MigrationCase


class TestMigration110ProvisioningIdleStopSetting(MigrationCase):
    MIGRATION = "110_provisioning_idle_stop_setting"
    PREREQUISITES = ("001_baseline",)

    def run_up(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.migration.up()

    def setting_rows(self):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "SELECT value, value_type, type FROM settings WHERE key = 'provisioning.idle_stop_minutes'"
            )
            return cursor.fetchall()

    def test_seeds_the_setting_switched_off(self):
        self.run_up()

        rows = self.setting_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["value"], "0")
        self.assertEqual(rows[0]["value_type"], "integer")
        self.assertEqual(rows[0]["type"], "SYSTEM")

    def test_runs_twice_without_duplicating_or_resetting_the_value(self):
        self.run_up()
        with self.db.get_cursor() as cursor:
            cursor.execute("UPDATE settings SET value = '30' WHERE key = 'provisioning.idle_stop_minutes'")
        self.run_up()

        rows = self.setting_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["value"], "30")
