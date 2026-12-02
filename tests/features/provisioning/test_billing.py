import importlib
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from src.features.provisioning.billing import accrued_between, billing_rate
from src.features.provisioning.repository import ProvisionedComputeRepository
from tests.fixtures.persistence_base import PersistenceTestBase

START = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "status,has_handle,expected",
    [
        ("running", True, 0.6),
        ("unreachable", True, 0.6),
        ("starting", True, 0.6),
        ("unknown", True, 0.6),
        ("stopped", True, 0.01),
        ("paused", True, 0.01),
        ("failed", True, 0.01),
        ("failed", False, 0.0),
        ("missing", True, 0.0),
    ],
)
def test_the_rate_follows_what_the_state_still_bills(status, has_handle, expected):
    assert billing_rate(status, has_handle, 0.6, 0.01) == expected


def test_an_unpriced_row_bills_nothing_in_any_state():
    assert billing_rate("running", True, None, None) == 0.0
    assert billing_rate("stopped", True, None, None) == 0.0


def test_accrual_is_rate_times_hours_and_never_negative():
    assert accrued_between(0.6, START, START + timedelta(hours=2)) == pytest.approx(1.2)
    assert accrued_between(0.6, START, START - timedelta(hours=2)) == 0.0
    assert accrued_between(0.6, None, START) == 0.0
    assert accrued_between(0.0, START, START + timedelta(hours=2)) == 0.0


class _Clock:
    def __init__(self, moment):
        self.moment = moment

    def __call__(self):
        return self.moment

    def advance(self, **delta):
        self.moment += timedelta(**delta)


class BillingRepositoryTestBase(PersistenceTestBase):
    def setUp(self):
        super().setUp()
        importlib.import_module("src.features.provisioning.repository").db = self.db
        self.repo = ProvisionedComputeRepository()
        self.clock = _Clock(START)
        patcher = patch("src.features.provisioning.repository._now", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

    def running_row(self):
        row = self.repo.create(provider_id="fake", handle="h", profile_name="p", status="running")
        self.repo.update_billing(row.id, price_per_hour=0.6, stopped_price_per_hour=0.01)
        return row


class TestAccrual(BillingRepositoryTestBase):
    def test_a_running_row_accrues_at_its_rate_until_the_next_update(self):
        row = self.running_row()

        self.clock.advance(hours=2)
        self.repo.update_status(row.id, "running")

        self.assertAlmostEqual(self.repo.get_by_id(row.id).accrued_cost, 1.2)

    def test_a_stopped_row_accrues_only_its_storage_rate(self):
        row = self.running_row()
        self.clock.advance(hours=1)
        self.repo.update_status(row.id, "stopped")

        self.clock.advance(hours=10)
        self.repo.update_status(row.id, "stopped")

        self.assertAlmostEqual(self.repo.get_by_id(row.id).accrued_cost, 0.6 + 0.1)

    def test_a_rate_change_charges_the_elapsed_time_at_the_old_rate(self):
        row = self.running_row()

        self.clock.advance(hours=1)
        self.repo.update_billing(row.id, price_per_hour=1.0)
        self.clock.advance(hours=1)
        self.repo.update_status(row.id, "running")

        self.assertAlmostEqual(self.repo.get_by_id(row.id).accrued_cost, 0.6 + 1.0)

    def test_a_row_with_no_price_never_accrues(self):
        row = self.repo.create(provider_id="fake", handle="h", profile_name="p", status="running")

        self.clock.advance(hours=5)
        self.repo.update_status(row.id, "running")

        fetched = self.repo.get_by_id(row.id)
        self.assertEqual(fetched.accrued_cost, 0.0)
        self.assertIsNone(fetched.to_dict()["accrued_cost"])
        self.assertIsNone(fetched.to_dict()["billing_rate"])

    def test_serialising_adds_the_time_since_the_last_update(self):
        row = self.running_row()
        self.clock.advance(hours=1)
        self.repo.update_status(row.id, "running")

        accrued_at = self.repo.get_by_id(row.id).accrued_cost_at(START + timedelta(hours=2))

        self.assertAlmostEqual(accrued_at, 1.2)

    def test_a_missing_row_changes_nothing(self):
        self.assertFalse(self.repo.update_billing("nope", price_per_hour=1.0))
        self.assertFalse(self.repo.update_billing(self.running_row().id))


class TestStartedAt(BillingRepositoryTestBase):
    def test_reaching_running_stamps_the_start_and_stopping_clears_it(self):
        row = self.repo.create(provider_id="fake", handle="h", profile_name="p", status="starting")

        self.repo.update_status(row.id, "running")
        self.assertEqual(self.repo.get_by_id(row.id).started_at, START)

        self.clock.advance(hours=1)
        self.repo.update_status(row.id, "running")
        self.assertEqual(self.repo.get_by_id(row.id).started_at, START)

        self.repo.update_status(row.id, "stopped")
        self.assertIsNone(self.repo.get_by_id(row.id).started_at)

    def test_the_provider_reported_start_wins(self):
        row = self.repo.create(provider_id="fake", handle="h", profile_name="p", status="starting")
        self.repo.update_status(row.id, "running")
        reported = START - timedelta(minutes=45)

        self.repo.update_billing(row.id, started_at=reported)

        self.assertEqual(self.repo.get_by_id(row.id).started_at, reported)


class TestSpendLedger(BillingRepositoryTestBase):
    def test_spend_is_split_into_today_and_this_month(self):
        self.clock.moment = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
        earlier = self.running_row()
        self.clock.advance(hours=1)
        self.repo.update_status(earlier.id, "running")
        self.clock.moment = datetime(2026, 3, 20, 12, 0, tzinfo=timezone.utc)
        later = self.running_row()
        self.clock.advance(hours=1)
        self.repo.update_status(later.id, "running")

        totals = self.repo.spend_totals(self.clock.moment)

        self.assertAlmostEqual(totals["today"], 0.6)
        self.assertAlmostEqual(totals["month"], 1.2)

    def test_spend_from_an_earlier_month_is_not_counted(self):
        self.clock.moment = datetime(2026, 2, 10, 12, 0, tzinfo=timezone.utc)
        row = self.running_row()
        self.clock.advance(hours=1)
        self.repo.update_status(row.id, "running")

        totals = self.repo.spend_totals(datetime(2026, 3, 15, 12, 0, tzinfo=timezone.utc))

        self.assertEqual(totals, {"today": 0.0, "month": 0.0})

    def test_spend_survives_the_row_being_deleted(self):
        row = self.running_row()
        self.clock.advance(hours=2)
        self.repo.update_status(row.id, "running")

        self.repo.delete(row.id)

        self.assertAlmostEqual(self.repo.spend_totals(self.clock.moment)["today"], 1.2)


class TestIdleColumns(BillingRepositoryTestBase):
    def test_the_override_is_stored_on_create_and_can_be_changed(self):
        row = self.repo.create(
            provider_id="fake", handle="h", profile_name="p", status="running", idle_stop_minutes=15,
        )
        self.assertEqual(self.repo.get_by_id(row.id).idle_stop_minutes, 15)

        self.repo.set_idle(row.id, START, START + timedelta(minutes=15))
        self.repo.set_idle_stop_minutes(row.id, 0)

        fetched = self.repo.get_by_id(row.id)
        self.assertEqual(fetched.idle_stop_minutes, 0)
        self.assertIsNone(fetched.idle_since)
        self.assertIsNone(fetched.idle_stop_at)

    def test_a_row_without_an_override_reads_as_none(self):
        row = self.repo.create(provider_id="fake", handle="h", profile_name="p", status="running")

        self.assertIsNone(self.repo.get_by_id(row.id).idle_stop_minutes)

    def test_idle_timestamps_round_trip(self):
        row = self.repo.create(provider_id="fake", handle="h", profile_name="p", status="running")

        self.repo.set_idle(row.id, START, START + timedelta(minutes=30))

        fetched = self.repo.get_by_id(row.id)
        self.assertEqual(fetched.idle_since, START)
        self.assertEqual(fetched.idle_stop_at, START + timedelta(minutes=30))

    def test_package_progress_round_trips_and_clears(self):
        row = self.repo.create(provider_id="fake", handle="h", profile_name="p", status="running")

        self.repo.set_package_progress(row.id, {"total": 2, "finished": 1, "files": []})
        self.assertEqual(self.repo.get_by_id(row.id).package_progress["finished"], 1)

        self.repo.set_package_progress(row.id, None)
        self.assertIsNone(self.repo.get_by_id(row.id).package_progress)


class TestWireShape(BillingRepositoryTestBase):
    def test_serialising_keeps_every_earlier_key_and_adds_the_new_ones(self):
        row = self.running_row()

        data = self.repo.get_by_id(row.id).to_dict()

        earlier = {
            "id", "provider_id", "handle", "profile_name", "status", "backend_id", "resource_ref",
            "gpu_type_id", "region", "created_by", "status_detail", "status_checked_at", "progress",
            "created_at", "updated_at", "package_ids", "rental_type", "bid_price",
        }
        added = {
            "price_per_hour", "stopped_price_per_hour", "billing_rate", "started_at", "billed_since",
            "accrued_cost", "idle_stop_minutes", "idle_since", "idle_stop_at", "package_progress",
        }
        self.assertTrue(earlier <= set(data))
        self.assertTrue(added <= set(data))
        self.assertEqual(data["billing_rate"], 0.6)
