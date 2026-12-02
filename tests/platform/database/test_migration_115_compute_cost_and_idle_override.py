import contextlib
import io

from tests.platform.database._support import MigrationCase

NEW_COLUMNS = {
    "price_per_hour", "stopped_price_per_hour", "started_at", "billed_since", "accrued_cost",
    "idle_stop_minutes", "idle_since", "idle_stop_at", "package_progress",
}


class TestMigration115ComputeCostAndIdleOverride(MigrationCase):
    MIGRATION = "115_compute_cost_and_idle_override"
    PREREQUISITES = ("001_baseline", "004_provisioned_compute", "007_provisioned_compute_liveness")

    def run_up(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.migration.up()

    def table_exists(self, name):
        with self.db.get_cursor() as cursor:
            cursor.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?", (name,))
            return cursor.fetchone() is not None

    def test_adds_every_column_and_the_spend_ledger(self):
        self.assertFalse(NEW_COLUMNS & set(self.columns("provisioned_compute")))
        self.assertFalse(self.table_exists("compute_spend_ledger"))

        self.run_up()

        self.assertTrue(NEW_COLUMNS <= set(self.columns("provisioned_compute")))
        self.assertTrue(self.table_exists("compute_spend_ledger"))

    def test_existing_rows_read_as_unpriced_with_nothing_accrued(self):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO provisioned_compute (id, provider_id, handle, profile_name, status) "
                "VALUES ('old', 'fake', 'h', 'p', 'running')"
            )

        self.run_up()

        with self.db.get_cursor() as cursor:
            cursor.execute(
                "SELECT price_per_hour, accrued_cost, idle_stop_minutes FROM provisioned_compute WHERE id = 'old'"
            )
            row = cursor.fetchone()
        self.assertIsNone(row["price_per_hour"])
        self.assertEqual(row["accrued_cost"], 0)
        self.assertIsNone(row["idle_stop_minutes"])

    def test_second_run_is_a_no_op(self):
        self.run_up()
        before = set(self.columns("provisioned_compute"))

        self.run_up()

        self.assertEqual(set(self.columns("provisioned_compute")), before)
