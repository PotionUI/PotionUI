from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.platform.database.rows import dt_column, dt_iso, json_column

MODE_KIND = "mode"
MODEL_KIND = "model"
LINK_KIND = "link"


def normalize_item(item: Dict[str, Any]) -> Dict[str, Any]:
    if item.get("kind") != MODE_KIND:
        return dict(item)
    modes = list(item.get("modes") or [])
    legacy = item.get("mode")
    if legacy:
        modes.append(legacy)
    return {"kind": MODE_KIND, "preset_id": item.get("preset_id"), "modes": list(dict.fromkeys(modes))}


def merge_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    mode_items: Dict[str, Dict[str, Any]] = {}
    seen_models = set()
    for raw in items:
        item = normalize_item(raw)
        if item["kind"] == MODE_KIND:
            existing = mode_items.get(item["preset_id"])
            if existing is None:
                mode_items[item["preset_id"]] = item
                merged.append(item)
            else:
                existing["modes"] = list(dict.fromkeys(existing["modes"] + item["modes"]))
            continue
        key = tuple(sorted(item.items()))
        if key in seen_models:
            continue
        seen_models.add(key)
        merged.append(item)
    return merged


@dataclass
class ModelPackage:
    id: str
    name: str
    description: str = ""
    items: List[Dict[str, Any]] = field(default_factory=list)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    @classmethod
    def from_row(cls, row) -> "ModelPackage":
        return cls(
            id=row["id"],
            name=row["name"],
            description=row["description"] or "",
            items=[normalize_item(item) for item in json_column(row["items"], [])],
            created_at=dt_column(row["created_at"]),
            updated_at=dt_column(row["updated_at"]),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "items": list(self.items),
            "created_at": dt_iso(self.created_at),
            "updated_at": dt_iso(self.updated_at),
        }
