import importlib

import pytest

from tests.fixtures.persistence_base import PersistenceTestBase

from src.features.model_packages.repository import ModelPackageNameTaken, ModelPackageRepository

ITEMS = [
    {"kind": "mode", "preset_id": "flux/dev", "modes": ["txt2img"]},
    {"kind": "model", "model_id": "m-1"},
]


class ModelPackageRepositoryTestBase(PersistenceTestBase):
    def setUp(self):
        super().setUp()
        importlib.import_module("src.features.model_packages.repository").db = self.db
        self.repo = ModelPackageRepository()


class TestModelPackageRepository(ModelPackageRepositoryTestBase):
    def test_create_round_trips_items_and_stamps(self):
        package = self.repo.create("Flux starter", "the basics", ITEMS)

        fetched = self.repo.get_by_id(package.id)

        self.assertEqual(fetched.name, "Flux starter")
        self.assertEqual(fetched.description, "the basics")
        self.assertEqual(fetched.items, ITEMS)
        self.assertEqual(fetched.to_dict()["created_at"], fetched.to_dict()["updated_at"])
        self.assertIsNotNone(fetched.created_at)

    def test_a_stored_legacy_single_mode_row_is_read_as_modes(self):
        legacy = [{"kind": "mode", "preset_id": "flux/dev", "mode": "txt2img"}, {"kind": "model", "model_id": "m-1"}]
        package = self.repo.create("Old", "", legacy)

        self.assertEqual(package.items, ITEMS)
        self.assertEqual(self.repo.list_all()[0].items, ITEMS)

    def test_names_are_unique_ignoring_case(self):
        self.repo.create("Flux starter", "", [])

        with pytest.raises(ModelPackageNameTaken):
            self.repo.create("flux STARTER", "", [])

    def test_update_replaces_the_fields_and_refuses_a_taken_name(self):
        first = self.repo.create("One", "", [])
        second = self.repo.create("Two", "", [])

        updated = self.repo.update(first.id, "One renamed", "d", ITEMS)

        self.assertEqual((updated.name, updated.description, updated.items), ("One renamed", "d", ITEMS))
        with pytest.raises(ModelPackageNameTaken):
            self.repo.update(second.id, "one RENAMED", "", [])
        self.assertEqual(self.repo.get_by_id(second.id).name, "Two")

    def test_update_of_a_missing_package_returns_none(self):
        self.assertIsNone(self.repo.update("nope", "x", "", []))

    def test_list_is_sorted_by_name_and_delete_removes(self):
        self.repo.create("beta", "", [])
        gone = self.repo.create("Alpha", "", [])

        self.assertEqual([p.name for p in self.repo.list_all()], ["Alpha", "beta"])
        self.assertTrue(self.repo.delete(gone.id))
        self.assertFalse(self.repo.delete(gone.id))
        self.assertEqual([p.name for p in self.repo.list_all()], ["beta"])
