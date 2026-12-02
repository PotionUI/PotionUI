from typing import Annotated, Any, List, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class ModePackageItem(BaseModel):
    kind: Literal["mode"]
    preset_id: str = Field(min_length=1)
    modes: List[str] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_mode(cls, data: Any) -> Any:
        if isinstance(data, dict) and "mode" in data:
            data = dict(data)
            legacy = data.pop("mode")
            if not data.get("modes") and legacy:
                data["modes"] = [legacy]
        return data

    @field_validator("modes")
    @classmethod
    def _distinct_modes(cls, value: List[str]) -> List[str]:
        cleaned = list(dict.fromkeys(mode for mode in value if mode))
        if not cleaned:
            raise ValueError("A mode item needs at least one mode")
        return cleaned


class ModelPackageItem(BaseModel):
    kind: Literal["model"]
    model_id: str = Field(min_length=1)


PackageItem = Annotated[Union[ModePackageItem, ModelPackageItem], Field(discriminator="kind")]


class ModelPackageRequest(BaseModel):
    name: str
    description: str = ""
    items: List[PackageItem] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _named(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("A package needs a name")
        return stripped
