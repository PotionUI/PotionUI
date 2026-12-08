import contextlib
import io

from tests.platform.database._support import MigrationCase


class TestMigration117McpPushSettings(MigrationCase):
    MIGRATION = "117_mcp_push_settings"
    PREREQUISITES = ("001_baseline",)

    def run_up(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.migration.up()

    def rows(self):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "SELECT key, value, value_type, type FROM settings WHERE key LIKE 'mcp.push_%' ORDER BY key"
            )
            return [tuple(row) for row in cursor.fetchall()]

    def test_seeds_the_admin_ceiling_on_and_the_user_switch_off(self):
        self.run_up()

        self.assertEqual(
            self.rows(),
            [
                ("mcp.push_allowed", "true", "boolean", "SYSTEM"),
                ("mcp.push_enabled", "false", "boolean", "USER"),
            ],
        )

    def test_runs_twice_without_resetting_values(self):
        self.run_up()
        with self.db.get_cursor() as cursor:
            cursor.execute("UPDATE settings SET value = 'false' WHERE key = 'mcp.push_allowed'")
        self.run_up()

        self.assertEqual(dict((r[0], r[1]) for r in self.rows())["mcp.push_allowed"], "false")
        self.assertEqual(len(self.rows()), 2)
