import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.features.provisioning.billing import accrued_between, billing_rate, parse_moment
from src.platform.database.rows import dt_column, dt_iso, json_column, row_get


@dataclass
class ProvisionedCompute:
    """One rented compute resource provisioned through a `ComputeProvisioner`,
    and the `native.remote` backend row core created for it (see
    `src.features.provisioning.operations.provision_compute`)."""
    id: str
    provider_id: str
    handle: str  # Opaque to core - echoed back to the provisioner unchanged. "" until provision() returns.
    profile_name: str
    status: str  # One of contracts.COMPUTE_STATES
    backend_id: Optional[str] = None  # Linked native.remote backend row, if any
    resource_ref: Optional[str] = None  # Provider's own display id (e.g. a pod id) - never used to address the provisioner
    gpu_type_id: Optional[str] = None
    region: Optional[str] = None
    created_by: Optional[str] = None
    status_detail: Optional[str] = None  # Provider-facing reason behind `status`, or the latest progress message
    status_checked_at: Optional[datetime] = None  # Last time `status` was reconciled against the provider
    progress: List[Dict[str, Any]] = field(default_factory=list)  # Bring-up timeline: {stage, message, percent, at}
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    submitted_values: Dict[str, Any] = field(default_factory=dict)
    package_ids: List[str] = field(default_factory=list)
    price_per_hour: Optional[float] = None
    stopped_price_per_hour: Optional[float] = None
    started_at: Optional[datetime] = None
    billed_since: Optional[datetime] = None
    accrued_cost: float = 0.0
    idle_stop_minutes: Optional[int] = None
    idle_since: Optional[datetime] = None
    idle_stop_at: Optional[datetime] = None
    package_progress: Optional[Dict[str, Any]] = None

    @classmethod
    def from_row(cls, row) -> "ProvisionedCompute":
        raw_progress = row_get(row, "progress")
        raw_values = row_get(row, "submitted_values")
        return cls(
            id=row["id"],
            provider_id=row["provider_id"],
            handle=row["handle"],
            profile_name=row["profile_name"],
            status=row["status"],
            backend_id=row_get(row, "backend_id"),
            resource_ref=row_get(row, "resource_ref"),
            gpu_type_id=row_get(row, "gpu_type_id"),
            region=row_get(row, "region"),
            created_by=row_get(row, "created_by"),
            status_detail=row_get(row, "status_detail"),
            status_checked_at=dt_column(row_get(row, "status_checked_at")),
            progress=json.loads(raw_progress) if raw_progress else [],
            created_at=dt_column(row_get(row, "created_at")),
            updated_at=dt_column(row_get(row, "updated_at")),
            submitted_values=json.loads(raw_values) if raw_values else {},
            package_ids=json_column(row_get(row, "package_ids"), []),
            price_per_hour=row_get(row, "price_per_hour"),
            stopped_price_per_hour=row_get(row, "stopped_price_per_hour"),
            started_at=parse_moment(row_get(row, "started_at")),
            billed_since=parse_moment(row_get(row, "billed_since")),
            accrued_cost=float(row_get(row, "accrued_cost") or 0.0),
            idle_stop_minutes=row_get(row, "idle_stop_minutes"),
            idle_since=parse_moment(row_get(row, "idle_since")),
            idle_stop_at=parse_moment(row_get(row, "idle_stop_at")),
            package_progress=json_column(row_get(row, "package_progress"), None),
        )

    def current_rate(self) -> float:
        return billing_rate(self.status, bool(self.handle), self.price_per_hour, self.stopped_price_per_hour)

    def accrued_cost_at(self, now: datetime) -> float:
        return self.accrued_cost + accrued_between(self.current_rate(), self.billed_since, now)

    def to_dict(self) -> dict:
        now = datetime.now(timezone.utc)
        priced = self.price_per_hour is not None or self.stopped_price_per_hour is not None
        return {
            "id": self.id,
            "provider_id": self.provider_id,
            "handle": self.handle,
            "profile_name": self.profile_name,
            "status": self.status,
            "backend_id": self.backend_id,
            "resource_ref": self.resource_ref,
            "gpu_type_id": self.gpu_type_id,
            "region": self.region,
            "created_by": self.created_by,
            "status_detail": self.status_detail,
            "status_checked_at": dt_iso(self.status_checked_at),
            "progress": list(self.progress),
            "created_at": dt_iso(self.created_at),
            "updated_at": dt_iso(self.updated_at),
            "package_ids": list(self.package_ids),
            "rental_type": self.submitted_values.get("rental_type"),
            "bid_price": self.submitted_values.get("bid_price"),
            "price_per_hour": self.price_per_hour,
            "stopped_price_per_hour": self.stopped_price_per_hour,
            "billing_rate": self.current_rate() if priced else None,
            "started_at": dt_iso(self.started_at),
            "billed_since": dt_iso(self.billed_since),
            "accrued_cost": self.accrued_cost_at(now) if priced else None,
            "idle_stop_minutes": self.idle_stop_minutes,
            "idle_since": dt_iso(self.idle_since),
            "idle_stop_at": dt_iso(self.idle_stop_at),
            "package_progress": self.package_progress,
        }
