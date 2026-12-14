"""Compute-provisioning DTOs for request/response models."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ProvisionProgressEntry(BaseModel):
    stage: str
    message: str
    percent: Optional[int] = None
    at: str


class ProvisionComputeRequest(BaseModel):
    """Request model for provisioning compute through a registered provider,
    into an EXISTING `native.remote` backend (`backend_id`). `values` holds
    the provider's own fields, keyed and typed as described by that
    provider's `POST providers/{id}/fields` - core validates them against
    those descriptors before calling the provisioner. `name` (the
    provisioner's `profile_name`) is optional and defaults to the target
    backend's own name."""
    provider_id: str
    backend_id: str
    name: Optional[str] = None
    values: Dict[str, Any] = Field(default_factory=dict)
    package_ids: List[str] = Field(default_factory=list)
    idle_stop_minutes: Optional[int] = Field(default=None, ge=0)


class RentComputeRequest(BaseModel):
    provider_id: str
    name: Optional[str] = None
    values: Dict[str, Any] = Field(default_factory=dict)
    package_ids: List[str] = Field(default_factory=list)
    idle_stop_minutes: Optional[int] = Field(default=None, ge=0)


class IdleStopRequest(BaseModel):
    idle_stop_minutes: Optional[int] = Field(default=None, ge=0)


class CloneComputeRequest(BaseModel):
    name: Optional[str] = None


class ChangeBidRequest(BaseModel):
    price: float = Field(gt=0)


class ProviderFieldsRequest(BaseModel):
    """Body for `POST providers/{id}/fields`. `values` is whatever the form
    has been filled in with so far (possibly partial, possibly empty) - a
    provisioner with dependent fields (`ComputeFieldDescriptorV1.depends_on`)
    uses it to resolve a dependent field's options."""
    values: Dict[str, Any] = Field(default_factory=dict)


class ProvisionedComputeResponse(BaseModel):
    id: str
    provider_id: str
    handle: str
    profile_name: str
    status: str
    backend_id: Optional[str]
    resource_ref: Optional[str]
    gpu_type_id: Optional[str]
    region: Optional[str]
    created_by: Optional[str]
    status_detail: Optional[str]
    status_checked_at: Optional[str]
    progress: List[ProvisionProgressEntry]
    created_at: Optional[str]
    updated_at: Optional[str]
    package_ids: List[str] = Field(default_factory=list)
    rental_type: Optional[str] = None
    bid_price: Optional[float] = None
    price_per_hour: Optional[float] = None
    stopped_price_per_hour: Optional[float] = None
    billing_rate: Optional[float] = None
    started_at: Optional[str] = None
    billed_since: Optional[str] = None
    accrued_cost: Optional[float] = None
    idle_stop_minutes: Optional[int] = None
    idle_since: Optional[str] = None
    idle_stop_at: Optional[str] = None
    package_progress: Optional[Dict[str, Any]] = None
