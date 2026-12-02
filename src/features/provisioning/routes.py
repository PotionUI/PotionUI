"""Compute-provisioning controller and admin router.

Every route is admin-only - provisioning infrastructure and spending a
provider's credits is not a regular-user action.
"""

from typing import TYPE_CHECKING, Any, Dict, Optional

from fastapi import APIRouter, Depends

from src.platform.http.base_controller import BaseController, APIResponse
from src.platform.security.api_scopes import ApiScope, key_access
from src.platform.security.current_user import get_current_admin_user
from src.platform.security.user import User
from src.features.backends.backend_registry import BackendRegistry
from src.features.provisioning import operations
from src.features.provisioning.contracts import ComputeProvisionerError
from src.features.provisioning.dto import ChangeBidRequest, CloneComputeRequest, IdleStopRequest, ProviderFieldsRequest, ProvisionComputeRequest, RentComputeRequest
from src.features.provisioning.operations import (
    BackendAlreadyProvisionedError,
    BackendNotFoundError,
    ComputeBidNotSupportedError,
    ComputeNameInUseError,
    ComputeNotCloneableError,
    ComputeNotStartableError,
    ComputeProvisioningJobs,
    ConnectionTestNotSupportedError,
    InvalidProvisionValuesError,
    NotARemoteBackendError,
    ProvisionedComputeNotFoundError,
    UnknownProviderError,
)
from src.features.provisioning.registry import ComputeProvisionerRegistry
from src.features.provisioning.repository import ProvisionedComputeRepository

if TYPE_CHECKING:
    from src.bootstrap.container import AppContainer


def _option_dict(option) -> dict:
    data = {
        "value": option.value,
        "label": option.label,
        "detail": option.detail,
        "badges": [{"label": b.label, "tone": b.tone} for b in option.badges],
    }
    if option.cells is not None:
        data["cells"] = dict(option.cells)
    if option.group is not None:
        data["group"] = option.group
    return data


def _field_dict(descriptor) -> dict:
    data = {
        "key": descriptor.key,
        "label": descriptor.label,
        "type": descriptor.type,
        "required": descriptor.required,
        "default": descriptor.default,
        "help_text": descriptor.help_text,
        "depends_on": list(descriptor.depends_on),
        "visible_when": descriptor.visible_when,
        "min": descriptor.min_value,
        "unit": descriptor.unit,
        "options": [_option_dict(o) for o in descriptor.options] if descriptor.options else None,
    }
    if descriptor.display is not None:
        data["display"] = descriptor.display
    if descriptor.columns is not None:
        data["columns"] = [{"key": c.key, "label": c.label, "kind": c.kind} for c in descriptor.columns]
    if descriptor.groups is not None:
        data["groups"] = [{"key": g.key, "label": g.label, "detail": g.detail} for g in descriptor.groups]
    if descriptor.group is not None:
        data["group"] = descriptor.group
    return data


class ProvisioningController(BaseController):
    def __init__(
        self,
        registry: ComputeProvisionerRegistry,
        repository: ProvisionedComputeRepository,
        backend_registry: BackendRegistry,
        jobs: ComputeProvisioningJobs,
        hub,
    ):
        super().__init__()
        self.registry = registry
        self.repository = repository
        self.backend_registry = backend_registry
        self.jobs = jobs
        self.hub = hub

    async def list_providers(self) -> APIResponse:
        providers = operations.list_providers(self.registry)
        return self.success_response(data={
            "providers": [
                {
                    "provider_id": p.provider_id,
                    "label": p.label or p.provider_id,
                    "signup_url": p.signup_url,
                    "signup_note": p.signup_note,
                }
                for p in providers
            ]
        })

    async def describe_fields(self, provider_id: str, values: Dict[str, Any]) -> APIResponse:
        try:
            fields = await operations.describe_fields(self.registry, provider_id, values)
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        except ComputeProvisionerError as e:
            return self.error_api_response(error="provider_unavailable", message=str(e))
        return self.success_response(data={"fields": [_field_dict(f) for f in fields]})

    async def check_connection(self, provider_id: str) -> APIResponse:
        try:
            result = await operations.check_connection(self.registry, provider_id)
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        except ConnectionTestNotSupportedError as e:
            return self.error_response(error="connection_test_not_supported", message=str(e), status_code=409)
        return self.success_response(data={"ok": result.ok, "summary": result.summary})

    async def setting_options(self, provider_id: str, name: str) -> APIResponse:
        try:
            options = await operations.setting_options(self.registry, provider_id, name)
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        except ComputeProvisionerError as e:
            return self.error_api_response(error="provider_unavailable", message=str(e))
        return self.success_response(data={"options": [
            {
                "value": o.value,
                "label": o.label,
                "detail": o.detail,
                "badges": [{"label": b.label, "tone": b.tone} for b in o.badges],
            }
            for o in options
        ]})

    async def list_provisioned(self) -> APIResponse:
        rows = self.repository.list_all()
        return self.success_response(data={"items": [row.to_dict() for row in rows]})

    async def spend(self) -> APIResponse:
        return self.success_response(data={**self.repository.spend_totals(), "currency": "USD"})

    async def set_idle_stop(self, row_id: str, request: IdleStopRequest) -> APIResponse:
        try:
            row = await operations.set_idle_stop(self.repository, self.hub, row_id, request.idle_stop_minutes)
        except ProvisionedComputeNotFoundError as e:
            return self.error_api_response(error="not_found", message=str(e))
        return self.success_response(data=row.to_dict())

    async def get_by_backend(self, backend_id: str) -> APIResponse:
        row = self.repository.get_by_backend_id(backend_id)
        if row is None:
            return self.error_response(
                error="not_found",
                message=f"No provisioned compute linked to backend '{backend_id}'",
                status_code=404,
            )
        return self.success_response(data=row.to_dict())

    async def provision(self, request: ProvisionComputeRequest, user: User) -> APIResponse:
        try:
            row = await operations.provision_compute(
                self.registry,
                self.repository,
                self.backend_registry,
                self.jobs,
                provider_id=request.provider_id,
                backend_id=request.backend_id,
                profile_name=request.name,
                values=request.values,
                package_ids=request.package_ids,
                idle_stop_minutes=request.idle_stop_minutes,
                created_by=user.id,
            )
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        except BackendNotFoundError as e:
            return self.error_api_response(error="backend_not_found", message=str(e))
        except NotARemoteBackendError as e:
            return self.error_api_response(error="not_a_remote_backend", message=str(e))
        except BackendAlreadyProvisionedError as e:
            return self.error_api_response(error="backend_already_provisioned", message=str(e))
        except ComputeNameInUseError as e:
            return self.error_api_response(error="compute_name_in_use", message=str(e))
        except InvalidProvisionValuesError as e:
            return self.error_api_response(error="invalid_values", message=str(e))
        except ComputeProvisionerError as e:
            # Raised by describe_fields() before the job starts (a rejected API
            # key, an unreachable catalog, ...) - its message is provider-facing
            # and safe to show verbatim, unlike handle_exception's default (which
            # never echoes str(e), since an arbitrary exception can carry paths or
            # connection strings). Failures inside provision() itself land on the
            # row as status "failed" instead.
            return self.error_api_response(error="provision_failed", message=str(e))
        except Exception as e:
            self.handle_exception(e, error_code="provision_failed")
        return self.success_response(data=row.to_dict())

    async def rent(self, request: RentComputeRequest, user: User) -> APIResponse:
        try:
            row = await operations.rent_compute(
                self.registry,
                self.repository,
                self.backend_registry,
                self.jobs,
                provider_id=request.provider_id,
                values=request.values,
                package_ids=request.package_ids,
                idle_stop_minutes=request.idle_stop_minutes,
                name=request.name,
                created_by=user.id,
            )
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        except BackendNotFoundError as e:
            return self.error_api_response(error="backend_not_found", message=str(e))
        except NotARemoteBackendError as e:
            return self.error_api_response(error="not_a_remote_backend", message=str(e))
        except BackendAlreadyProvisionedError as e:
            return self.error_api_response(error="backend_already_provisioned", message=str(e))
        except ComputeNameInUseError as e:
            return self.error_api_response(error="compute_name_in_use", message=str(e))
        except InvalidProvisionValuesError as e:
            return self.error_api_response(error="invalid_values", message=str(e))
        except ComputeProvisionerError as e:
            return self.error_api_response(error="provision_failed", message=str(e))
        except Exception as e:
            self.handle_exception(e, error_code="provision_failed")
        return self.success_response(data=row.to_dict())

    async def clone(self, row_id: str, request: CloneComputeRequest, user: User) -> APIResponse:
        try:
            row = await operations.clone_compute(
                self.registry,
                self.repository,
                self.backend_registry,
                self.jobs,
                row_id,
                name=request.name,
                created_by=user.id,
            )
        except ProvisionedComputeNotFoundError as e:
            return self.error_api_response(error="not_found", message=str(e))
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        except BackendNotFoundError as e:
            return self.error_api_response(error="backend_not_found", message=str(e))
        except NotARemoteBackendError as e:
            return self.error_api_response(error="not_a_remote_backend", message=str(e))
        except ComputeNotCloneableError as e:
            return self.error_response(error="not_cloneable", message=str(e), status_code=409)
        except ComputeNameInUseError as e:
            return self.error_api_response(error="compute_name_in_use", message=str(e))
        except InvalidProvisionValuesError as e:
            return self.error_api_response(error="invalid_values", message=str(e))
        except ComputeProvisionerError as e:
            return self.error_api_response(error="provision_failed", message=str(e))
        except Exception as e:
            self.handle_exception(e, error_code="provision_failed")
        return self.success_response(data=row.to_dict())

    async def refresh_status(self, row_id: str) -> APIResponse:
        try:
            row = await operations.refresh_status(
                self.registry, self.repository, self.hub, row_id, self.backend_registry
            )
        except ProvisionedComputeNotFoundError as e:
            return self.error_api_response(error="not_found", message=str(e))
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        except ComputeProvisionerError as e:
            return self.error_api_response(error="provider_unavailable", message=str(e))
        return self.success_response(data=row.to_dict())

    async def stop(self, row_id: str) -> APIResponse:
        try:
            row = await operations.stop_compute(
                self.registry, self.repository, self.backend_registry, self.hub, row_id
            )
        except ProvisionedComputeNotFoundError as e:
            return self.error_api_response(error="not_found", message=str(e))
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        return self.success_response(data=row.to_dict())

    async def start(self, row_id: str) -> APIResponse:
        try:
            row = await operations.start_compute(
                self.registry, self.repository, self.backend_registry, self.hub, self.jobs, row_id
            )
        except ProvisionedComputeNotFoundError as e:
            return self.error_api_response(error="not_found", message=str(e))
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        except ComputeNotStartableError as e:
            return self.error_response(error="not_startable", message=str(e), status_code=409)
        return self.success_response(data=row.to_dict())

    async def change_bid(self, row_id: str, request: ChangeBidRequest) -> APIResponse:
        try:
            row = await operations.change_bid(self.registry, self.repository, self.hub, row_id, request.price)
        except ProvisionedComputeNotFoundError as e:
            return self.error_api_response(error="not_found", message=str(e))
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        except ComputeBidNotSupportedError as e:
            return self.error_response(error="bid_not_supported", message=str(e), status_code=409)
        except ComputeProvisionerError as e:
            return self.error_api_response(error="provider_unavailable", message=str(e))
        return self.success_response(data=row.to_dict())

    async def terminate(self, row_id: str) -> APIResponse:
        try:
            await operations.terminate_compute(
                self.registry, self.repository, self.backend_registry, self.hub, self.jobs, row_id
            )
        except ProvisionedComputeNotFoundError as e:
            return self.error_api_response(error="not_found", message=str(e))
        except UnknownProviderError as e:
            return self.error_api_response(error="unknown_provider", message=str(e))
        return self.success_response(data={"terminated": row_id})


def build_admin_router(container: "AppContainer") -> APIRouter:
    controller = container.provisioning_controller
    router = APIRouter(
        prefix="/api/admin/provisioning",
        tags=["Compute Provisioning"],
        dependencies=[Depends(get_current_admin_user), key_access(read=ApiScope.ADMIN, write=ApiScope.ADMIN)],
    )

    @router.get("/providers", response_model=APIResponse, summary="List Compute Providers")
    async def list_providers() -> APIResponse:
        return await controller.list_providers()

    @router.post("/providers/{provider_id}/fields", response_model=APIResponse, summary="Describe Provider Fields")
    async def describe_fields(provider_id: str, body: ProviderFieldsRequest) -> APIResponse:
        return await controller.describe_fields(provider_id, body.values)

    @router.post("/providers/{provider_id}/test-connection", response_model=APIResponse, summary="Test A Provider Connection")
    async def check_connection(provider_id: str) -> APIResponse:
        return await controller.check_connection(provider_id)

    @router.get("/providers/{provider_id}/settings/{name}/options", response_model=APIResponse, summary="List Live Options For A Provider Setting")
    async def setting_options(provider_id: str, name: str) -> APIResponse:
        return await controller.setting_options(provider_id, name)

    @router.get("", response_model=APIResponse, summary="List Provisioned Compute")
    async def list_provisioned() -> APIResponse:
        return await controller.list_provisioned()

    @router.get("/spend", response_model=APIResponse, summary="Rented GPU Spend Today And This Month")
    async def spend() -> APIResponse:
        return await controller.spend()

    @router.get("/by-backend/{backend_id}", response_model=APIResponse, summary="Get Provisioned Compute By Backend")
    async def get_by_backend(backend_id: str) -> APIResponse:
        return await controller.get_by_backend(backend_id)

    @router.post("", response_model=APIResponse, summary="Provision Compute (starts a background bring-up)")
    async def provision(
        request: ProvisionComputeRequest,
        current_user: User = Depends(get_current_admin_user),
    ) -> APIResponse:
        return await controller.provision(request, current_user)

    @router.post("/rent", response_model=APIResponse, summary="Rent Compute On A New Backend (starts a background bring-up)")
    async def rent(
        request: RentComputeRequest,
        current_user: User = Depends(get_current_admin_user),
    ) -> APIResponse:
        return await controller.rent(request, current_user)

    @router.post("/{row_id}/clone", response_model=APIResponse, summary="Rent Another Like This (starts a background bring-up)")
    async def clone(
        row_id: str,
        request: Optional[CloneComputeRequest] = None,
        current_user: User = Depends(get_current_admin_user),
    ) -> APIResponse:
        return await controller.clone(row_id, request or CloneComputeRequest(), current_user)

    @router.get("/{row_id}", response_model=APIResponse, summary="Refresh Provisioned Compute Status")
    async def refresh_status(row_id: str) -> APIResponse:
        return await controller.refresh_status(row_id)

    @router.post("/{row_id}/stop", response_model=APIResponse, summary="Stop Provisioned Compute")
    async def stop(row_id: str) -> APIResponse:
        return await controller.stop(row_id)

    @router.post("/{row_id}/start", response_model=APIResponse, summary="Start Provisioned Compute (background)")
    async def start(row_id: str) -> APIResponse:
        return await controller.start(row_id)

    @router.put("/{row_id}/idle-stop", response_model=APIResponse, summary="Set Or Clear The Stop-When-Idle Override")
    async def set_idle_stop(row_id: str, body: IdleStopRequest) -> APIResponse:
        return await controller.set_idle_stop(row_id, body)

    @router.post("/{row_id}/bid", response_model=APIResponse, summary="Change The Bid Of Interruptible Compute")
    async def change_bid(row_id: str, body: ChangeBidRequest) -> APIResponse:
        return await controller.change_bid(row_id, body)

    @router.post("/{row_id}/terminate", response_model=APIResponse, summary="Terminate Provisioned Compute")
    async def terminate(row_id: str) -> APIResponse:
        return await controller.terminate(row_id)

    return router
