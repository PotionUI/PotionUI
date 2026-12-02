"""Repository for `provisioned_compute` rows (migrations 004 + 007)."""

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.platform.util.ids import generate_ulid
from src.features.provisioning.billing import UPTIME_RESET_STATES, accrued_between, billing_rate, parse_moment
from src.features.provisioning.contracts import STATE_RUNNING
from src.features.provisioning.records import ProvisionedCompute
from src.platform.database import get_cursor

#: Oldest progress entries are dropped past this many - a provisioner that
#: reports every poll of a slow bring-up must not grow the row without bound.
PROGRESS_CAP = 50


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _local_day(moment: datetime) -> str:
    return moment.astimezone().date().isoformat()


class ProvisionedComputeRepository:
    def create(
        self,
        *,
        provider_id: str,
        handle: str,
        profile_name: str,
        status: str,
        backend_id: Optional[str] = None,
        resource_ref: Optional[str] = None,
        gpu_type_id: Optional[str] = None,
        region: Optional[str] = None,
        created_by: Optional[str] = None,
        status_detail: Optional[str] = None,
        submitted_values: Optional[Dict[str, Any]] = None,
        package_ids: Optional[List[str]] = None,
        idle_stop_minutes: Optional[int] = None,
    ) -> ProvisionedCompute:
        row_id = generate_ulid()
        with get_cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO provisioned_compute (
                    id, provider_id, handle, profile_name, status, backend_id,
                    resource_ref, gpu_type_id, region, created_by, status_detail, progress, submitted_values,
                    package_ids, idle_stop_minutes, billed_since
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, ?, ?)
                """,
                (
                    row_id, provider_id, handle, profile_name, status, backend_id,
                    resource_ref, gpu_type_id, region, created_by, status_detail,
                    json.dumps(submitted_values) if submitted_values else None,
                    json.dumps(list(package_ids or [])),
                    idle_stop_minutes,
                    _now().isoformat(),
                ),
            )
        return self.get_by_id(row_id)

    def get_by_id(self, row_id: str) -> Optional[ProvisionedCompute]:
        with get_cursor() as cursor:
            cursor.execute("SELECT * FROM provisioned_compute WHERE id = ?", (row_id,))
            row = cursor.fetchone()
            return ProvisionedCompute.from_row(row) if row else None

    def get_by_backend_id(self, backend_id: str) -> Optional[ProvisionedCompute]:
        with get_cursor() as cursor:
            cursor.execute("SELECT * FROM provisioned_compute WHERE backend_id = ?", (backend_id,))
            row = cursor.fetchone()
            return ProvisionedCompute.from_row(row) if row else None

    def list_all(self) -> List[ProvisionedCompute]:
        # `id DESC` as a tiebreaker, not just `created_at`: SQLite's
        # CURRENT_TIMESTAMP has one-second resolution, and a ULID sorts
        # lexicographically by its own embedded creation time, so two rows
        # created within the same second still land newest-first.
        with get_cursor() as cursor:
            cursor.execute("SELECT * FROM provisioned_compute ORDER BY created_at DESC, id DESC")
            return [ProvisionedCompute.from_row(row) for row in cursor.fetchall()]

    def update_status(
        self,
        row_id: str,
        status: str,
        detail: Optional[str] = None,
        checked_at: Optional[datetime] = None,
    ) -> bool:
        """`detail` always overwrites (None clears it - a state with no reason
        must not keep the previous state's). `checked_at` is only written when
        given: the bring-up job sets a status without having asked the
        provider, the monitor sets both."""
        with get_cursor() as cursor:
            self._settle(cursor, row_id, _now(), status=status)
            if checked_at is None:
                cursor.execute(
                    "UPDATE provisioned_compute SET status = ?, status_detail = ?, "
                    "updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (status, detail, row_id),
                )
            else:
                cursor.execute(
                    "UPDATE provisioned_compute SET status = ?, status_detail = ?, status_checked_at = ?, "
                    "updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                    (status, detail, checked_at.isoformat(), row_id),
                )
            return cursor.rowcount > 0

    def update_billing(
        self,
        row_id: str,
        *,
        price_per_hour: Optional[float] = None,
        stopped_price_per_hour: Optional[float] = None,
        started_at: Optional[datetime] = None,
    ) -> bool:
        if price_per_hour is None and stopped_price_per_hour is None and started_at is None:
            return False
        with get_cursor() as cursor:
            return self._settle(
                cursor, row_id, _now(),
                price_per_hour=price_per_hour,
                stopped_price_per_hour=stopped_price_per_hour,
                started_at=started_at,
            )

    @staticmethod
    def _settle(
        cursor,
        row_id: str,
        now: datetime,
        *,
        status: Optional[str] = None,
        price_per_hour: Optional[float] = None,
        stopped_price_per_hour: Optional[float] = None,
        started_at: Optional[datetime] = None,
    ) -> bool:
        cursor.execute(
            "SELECT provider_id, status, handle, price_per_hour, stopped_price_per_hour, accrued_cost, "
            "billed_since, started_at FROM provisioned_compute WHERE id = ?",
            (row_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return False
        rate = billing_rate(row["status"], bool(row["handle"]), row["price_per_hour"], row["stopped_price_per_hour"])
        delta = accrued_between(rate, parse_moment(row["billed_since"]), now)
        if delta > 0:
            cursor.execute(
                "INSERT INTO compute_spend_ledger (day, provider_id, amount) VALUES (?, ?, ?) "
                "ON CONFLICT(day, provider_id) DO UPDATE SET amount = amount + excluded.amount",
                (_local_day(now), row["provider_id"], delta),
            )
        new_started = row["started_at"]
        if started_at is not None:
            new_started = started_at.isoformat()
        elif status is not None:
            if status in UPTIME_RESET_STATES:
                new_started = None
            elif status == STATE_RUNNING and row["status"] != STATE_RUNNING:
                new_started = now.isoformat()
        cursor.execute(
            "UPDATE provisioned_compute SET accrued_cost = accrued_cost + ?, billed_since = ?, started_at = ?, "
            "price_per_hour = COALESCE(?, price_per_hour), "
            "stopped_price_per_hour = COALESCE(?, stopped_price_per_hour) WHERE id = ?",
            (delta, now.isoformat(), new_started, price_per_hour, stopped_price_per_hour, row_id),
        )
        return True

    def spend_totals(self, now: Optional[datetime] = None) -> Dict[str, float]:
        moment = now or _now()
        today = _local_day(moment)
        month_start = today[:8] + "01"
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT COALESCE(SUM(CASE WHEN day = ? THEN amount ELSE 0 END), 0) AS today, "
                "COALESCE(SUM(CASE WHEN day >= ? AND day <= ? THEN amount ELSE 0 END), 0) AS month "
                "FROM compute_spend_ledger",
                (today, month_start, today),
            )
            row = cursor.fetchone()
            return {"today": float(row["today"]), "month": float(row["month"])}

    def set_idle(self, row_id: str, idle_since: Optional[datetime], idle_stop_at: Optional[datetime]) -> bool:
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE provisioned_compute SET idle_since = ?, idle_stop_at = ? WHERE id = ?",
                (
                    idle_since.isoformat() if idle_since else None,
                    idle_stop_at.isoformat() if idle_stop_at else None,
                    row_id,
                ),
            )
            return cursor.rowcount > 0

    def set_idle_stop_minutes(self, row_id: str, minutes: Optional[int]) -> bool:
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE provisioned_compute SET idle_stop_minutes = ?, idle_since = NULL, idle_stop_at = NULL, "
                "updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (minutes, row_id),
            )
            return cursor.rowcount > 0

    def set_package_progress(self, row_id: str, snapshot: Optional[Dict[str, Any]]) -> bool:
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE provisioned_compute SET package_progress = ? WHERE id = ?",
                (json.dumps(snapshot) if snapshot is not None else None, row_id),
            )
            return cursor.rowcount > 0

    def update_handle(self, row_id: str, handle: str, resource_ref: Optional[str] = None) -> bool:
        """Written once, when the bring-up job's `provision()` returns and the
        provisioner's own identifier for the resource is finally known."""
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE provisioned_compute SET handle = ?, resource_ref = ?, updated_at = CURRENT_TIMESTAMP "
                "WHERE id = ?",
                (handle, resource_ref, row_id),
            )
            return cursor.rowcount > 0

    def merge_submitted_values(self, row_id: str, values: Dict[str, Any]) -> bool:
        if not values:
            return False
        with get_cursor() as cursor:
            cursor.execute("SELECT submitted_values FROM provisioned_compute WHERE id = ?", (row_id,))
            row = cursor.fetchone()
            if row is None:
                return False
            merged = {**(json.loads(row["submitted_values"]) if row["submitted_values"] else {}), **values}
            cursor.execute(
                "UPDATE provisioned_compute SET submitted_values = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (json.dumps(merged), row_id),
            )
            return cursor.rowcount > 0

    def append_progress(self, row_id: str, entry: Dict[str, Any]) -> bool:
        """Append one bring-up step (keeping the newest `PROGRESS_CAP`) and
        mirror its message into `status_detail`, so the row's one-line detail
        is always the latest thing that happened."""
        with get_cursor() as cursor:
            cursor.execute("SELECT progress FROM provisioned_compute WHERE id = ?", (row_id,))
            row = cursor.fetchone()
            if row is None:
                return False
            entries = json.loads(row["progress"]) if row["progress"] else []
            entries.append(entry)
            entries = entries[-PROGRESS_CAP:]
            cursor.execute(
                "UPDATE provisioned_compute SET progress = ?, status_detail = ?, updated_at = CURRENT_TIMESTAMP "
                "WHERE id = ?",
                (json.dumps(entries), entry.get("message"), row_id),
            )
            return cursor.rowcount > 0

    def clear_progress(self, row_id: str) -> bool:
        """Empty the timeline so a fresh bring-up (a `start()` of a stopped
        resource) starts clean instead of appending to the original one."""
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE provisioned_compute SET progress = '[]', updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (row_id,),
            )
            return cursor.rowcount > 0

    def delete(self, row_id: str) -> bool:
        with get_cursor() as cursor:
            cursor.execute("DELETE FROM provisioned_compute WHERE id = ?", (row_id,))
            return cursor.rowcount > 0
