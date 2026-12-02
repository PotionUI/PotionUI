import re
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from src.features.downloads.exceptions import UnsafeFilenameException
from src.features.downloads.utils import safe_download_name
from src.features.model_packages.dto import ModelPackageRequest
from src.features.model_packages.records import LINK_KIND, MODE_KIND, MODEL_KIND, ModelPackage, merge_items
from src.features.model_packages.repository import ModelPackageNameTaken, ModelPackageRepository
from src.platform.filesystem.model_types import is_model_type

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ModelPackageNotFound(LookupError):
    pass


class ModelPackageInvalid(ValueError):
    pass


class ModelPackageManager:
    def __init__(self, repository: ModelPackageRepository, mode_planner: Any, model_repository: Any):
        self._repository = repository
        self._planner = mode_planner
        self._models = model_repository

    def list_packages(self) -> List[ModelPackage]:
        return self._repository.list_all()

    def get_package(self, package_id: str) -> ModelPackage:
        package = self._repository.get_by_id(package_id)
        if package is None:
            raise ModelPackageNotFound(f"No model package with id '{package_id}'")
        return package

    def create_package(self, request: ModelPackageRequest) -> ModelPackage:
        items = self._checked_items(request)
        try:
            return self._repository.create(request.name, request.description, items)
        except ModelPackageNameTaken as exc:
            raise ModelPackageInvalid(f"A package named '{request.name}' already exists") from exc

    def update_package(self, package_id: str, request: ModelPackageRequest) -> ModelPackage:
        items = self._checked_items(request)
        try:
            package = self._repository.update(package_id, request.name, request.description, items)
        except ModelPackageNameTaken as exc:
            raise ModelPackageInvalid(f"A package named '{request.name}' already exists") from exc
        if package is None:
            raise ModelPackageNotFound(f"No model package with id '{package_id}'")
        return package

    def delete_package(self, package_id: str) -> None:
        if not self._repository.delete(package_id):
            raise ModelPackageNotFound(f"No model package with id '{package_id}'")

    def _checked_items(self, request: ModelPackageRequest) -> List[Dict[str, Any]]:
        items = merge_items([item.model_dump(exclude_none=True) for item in request.items])
        for data in items:
            if data["kind"] == MODE_KIND:
                self._check_modes(data["preset_id"], data["modes"])
            elif data["kind"] == MODEL_KIND:
                self._check_model(data["model_id"])
                if "url" in data:
                    self._check_url(data["url"])
            elif data["kind"] == LINK_KIND:
                self._check_link(data)
        return items

    def _check_link(self, data: Dict[str, Any]) -> None:
        self._check_url(data["url"])
        if not is_model_type(data["model_type"]):
            raise ModelPackageInvalid(f"'{data['model_type']}' is not a model type")
        filename = data.get("filename")
        if filename:
            try:
                safe_download_name(filename)
            except UnsafeFilenameException as exc:
                raise ModelPackageInvalid(f"'{filename}' is not a usable file name") from exc
        sha256 = data.get("sha256")
        if sha256:
            data["sha256"] = sha256.lower()
            if not _SHA256.match(data["sha256"]):
                raise ModelPackageInvalid("The SHA-256 must be 64 hexadecimal characters")

    @staticmethod
    def _check_url(url: Optional[str]) -> None:
        parsed = urlparse(url or "")
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ModelPackageInvalid(f"'{url}' is not an http or https link")

    def _check_modes(self, preset_id: str, modes: List[str]) -> None:
        plan = self._planner.slot_plan(preset_id)
        if plan is None:
            raise ModelPackageInvalid(f"Preset '{preset_id}' does not exist")
        for mode in modes:
            if mode not in plan.modes:
                raise ModelPackageInvalid(f"Preset '{preset_id}' has no mode '{mode}'")

    def _check_model(self, model_id: str) -> None:
        if self._models.get_by_id(model_id, include_providers=False, include_tags=False) is None:
            raise ModelPackageInvalid(f"Model '{model_id}' does not exist")
