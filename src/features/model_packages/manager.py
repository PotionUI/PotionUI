from typing import Any, Dict, List

from src.features.model_packages.dto import ModelPackageRequest
from src.features.model_packages.records import MODE_KIND, MODEL_KIND, ModelPackage
from src.features.model_packages.repository import ModelPackageNameTaken, ModelPackageRepository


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
        items: List[Dict[str, Any]] = []
        seen = set()
        for item in request.items:
            data = item.model_dump()
            key = tuple(sorted(data.items()))
            if key in seen:
                continue
            seen.add(key)
            if data["kind"] == MODE_KIND:
                self._check_mode(data["preset_id"], data["mode"])
            elif data["kind"] == MODEL_KIND:
                self._check_model(data["model_id"])
            items.append(data)
        return items

    def _check_mode(self, preset_id: str, mode: str) -> None:
        plan = self._planner.slot_plan(preset_id)
        if plan is None:
            raise ModelPackageInvalid(f"Preset '{preset_id}' does not exist")
        if mode not in plan.modes:
            raise ModelPackageInvalid(f"Preset '{preset_id}' has no mode '{mode}'")

    def _check_model(self, model_id: str) -> None:
        if self._models.get_by_id(model_id, include_providers=False, include_tags=False) is None:
            raise ModelPackageInvalid(f"Model '{model_id}' does not exist")
