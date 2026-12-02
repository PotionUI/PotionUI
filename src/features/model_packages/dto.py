from typing import Annotated, List, Literal, Union

from pydantic import BaseModel, Field, field_validator


class ModePackageItem(BaseModel):
    kind: Literal["mode"]
    preset_id: str = Field(min_length=1)
    mode: str = Field(min_length=1)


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
