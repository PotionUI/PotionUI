from tests.features.provisioning.test_repository import ProvisionedComputeRepositoryTestBase


class TestPackageIdsStorage(ProvisionedComputeRepositoryTestBase):
    def test_package_ids_round_trip(self):
        row = self.repo.create(
            provider_id="fake", handle="prof-1", profile_name="prof-1", status="running",
            package_ids=["pkg-a", "pkg-b"],
        )

        self.assertEqual(self.repo.get_by_id(row.id).package_ids, ["pkg-a", "pkg-b"])
        self.assertEqual(self.repo.get_by_id(row.id).to_dict()["package_ids"], ["pkg-a", "pkg-b"])

    def test_a_row_created_without_packages_reads_as_an_empty_list(self):
        row = self.repo.create(provider_id="fake", handle="prof-1", profile_name="prof-1", status="running")

        self.assertEqual(self.repo.get_by_id(row.id).package_ids, [])

    def test_a_row_with_a_null_package_column_reads_as_an_empty_list(self):
        row = self.repo.create(provider_id="fake", handle="prof-1", profile_name="prof-1", status="running")
        with self.db.get_cursor() as cursor:
            cursor.execute("UPDATE provisioned_compute SET package_ids = '' WHERE id = ?", (row.id,))

        self.assertEqual(self.repo.get_by_id(row.id).package_ids, [])
