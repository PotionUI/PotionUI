from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, Response

from src.features.model_packages.dto import ModelPackageRequest
from src.features.model_packages.manager import ModelPackageInvalid, ModelPackageManager, ModelPackageNotFound
from src.platform.http.base_controller import APIResponse, BaseController
from src.platform.security.api_scopes import ApiScope, key_access
from src.platform.security.current_user import get_current_admin_user

if TYPE_CHECKING:
    from src.bootstrap.container import AppContainer


class ModelPackageController(BaseController):
    failure_message = "Model package request failed"

    def __init__(self, manager: ModelPackageManager):
        super().__init__()
        self.manager = manager

    async def list_packages(self) -> APIResponse:
        return self.success_response(data={"packages": [package.to_dict() for package in self.manager.list_packages()]})

    async def create_package(self, request: ModelPackageRequest) -> APIResponse:
        try:
            package = self.manager.create_package(request)
        except ModelPackageInvalid as exc:
            self.error_response(error="invalid_package", message=str(exc), status_code=422)
        return self.success_response(data=package.to_dict())

    async def update_package(self, package_id: str, request: ModelPackageRequest) -> APIResponse:
        try:
            package = self.manager.update_package(package_id, request)
        except ModelPackageNotFound as exc:
            self.error_response(error="not_found", message=str(exc), status_code=404)
        except ModelPackageInvalid as exc:
            self.error_response(error="invalid_package", message=str(exc), status_code=422)
        return self.success_response(data=package.to_dict())

    async def delete_package(self, package_id: str) -> Response:
        try:
            self.manager.delete_package(package_id)
        except ModelPackageNotFound as exc:
            self.error_response(error="not_found", message=str(exc), status_code=404)
        return Response(status_code=204)


def build_admin_router(container: "AppContainer") -> APIRouter:
    controller = container.model_package_controller
    router = APIRouter(
        prefix="/api/admin/model-packages",
        tags=["Model Packages"],
        dependencies=[Depends(get_current_admin_user), key_access(read=ApiScope.ADMIN, write=ApiScope.ADMIN)],
    )

    @router.get("", response_model=APIResponse, summary="List Model Packages")
    async def list_packages() -> APIResponse:
        return await controller.list_packages()

    @router.post("", response_model=APIResponse, summary="Create Model Package")
    async def create_package(request: ModelPackageRequest) -> APIResponse:
        return await controller.create_package(request)

    @router.put("/{package_id}", response_model=APIResponse, summary="Update Model Package")
    async def update_package(package_id: str, request: ModelPackageRequest) -> APIResponse:
        return await controller.update_package(package_id, request)

    @router.delete("/{package_id}", status_code=204, summary="Delete Model Package")
    async def delete_package(package_id: str) -> Response:
        return await controller.delete_package(package_id)

    return router
