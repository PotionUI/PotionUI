from tests.platform.database._support import MigrationCase


class TestMigration111ProvisionedComputeSubmittedValues(MigrationCase):
    MIGRATION = "111_provisioned_compute_submitted_values"
    PREREQUISITES = ("001_baseline", "004_provisioned_compute", "007_provisioned_compute_liveness")

    def _columns(self):
        with self.db.get_cursor() as cursor:
            cursor.execute("PRAGMA table_info(provisioned_compute)")
            return {row[1]: row for row in cursor.fetchall()}

    def test_adds_a_nullable_column_existing_rows_read_as_null(self):
        with self.db.get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO provisioned_compute (id, provider_id, handle, profile_name, status) "
                "VALUES ('old', 'fake', 'h', 'p', 'running')"
            )

        self.migration.up()

        column = self._columns()["submitted_values"]
        self.assertEqual(column[2], "TEXT")
        self.assertEqual(column[3], 0)
        with self.db.get_cursor() as cursor:
            cursor.execute("SELECT submitted_values FROM provisioned_compute WHERE id = 'old'")
            self.assertIsNone(cursor.fetchone()["submitted_values"])

    def test_second_run_is_a_no_op(self):
        self.migration.up()
        before = set(self._columns())

        self.migration.up()

        self.assertEqual(set(self._columns()), before)
