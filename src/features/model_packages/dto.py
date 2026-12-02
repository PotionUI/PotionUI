from typing import Annotated, Any, List, Literal, Optional, Union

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


def _blank_to_none(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip() or None
    return value


class ModelPackageItem(BaseModel):
    kind: Literal["model"]
    model_id: str = Field(min_length=1)
    url: Optional[str] = None

    @field_validator("url", mode="before")
    @classmethod
    def _clean_url(cls, value: Any) -> Any:
        return _blank_to_none(value)


class LinkPackageItem(BaseModel):
    kind: Literal["link"]
    url: str = Field(min_length=1)
    model_type: str = Field(min_length=1)
    filename: Optional[str] = None
    sha256: Optional[str] = None

    @field_validator("url", "model_type", mode="before")
    @classmethod
    def _strip(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("filename", "sha256", mode="before")
    @classmethod
    def _clean_optional(cls, value: Any) -> Any:
        return _blank_to_none(value)


PackageItem = Annotated[Union[ModePackageItem, ModelPackageItem, LinkPackageItem], Field(discriminator="kind")]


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
