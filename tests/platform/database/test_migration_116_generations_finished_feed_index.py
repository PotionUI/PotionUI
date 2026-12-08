import contextlib
import io

from tests.platform.database._support import MigrationCase


class TestMigration116GenerationsFinishedFeedIndex(MigrationCase):
    MIGRATION = "116_generations_finished_feed_index"
    PREREQUISITES = ("001_baseline",)

    def run_up(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.migration.up()

    def index_columns(self):
        with self.db.get_cursor() as cursor:
            cursor.execute("PRAGMA index_list(generations)")
            names = [row[1] for row in cursor.fetchall()]
            if "idx_generations_user_completed" not in names:
                return None
            cursor.execute("PRAGMA index_info(idx_generations_user_completed)")
            return [row[2] for row in sorted(cursor.fetchall(), key=lambda row: row[0])]

    def test_creates_the_index_on_user_completed_at_and_id(self):
        self.assertIsNone(self.index_columns())

        self.run_up()

        self.assertEqual(self.index_columns(), ["user_id", "completed_at", "id"])

    def test_runs_twice(self):
        self.run_up()
        self.run_up()

        self.assertEqual(self.index_columns(), ["user_id", "completed_at", "id"])
