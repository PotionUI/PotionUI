from pathlib import Path
from typing import Any, Dict, List, Optional

from src.plugin_api.cloud import CloudModelSpec, MediaInputSpec, ParamSpec

CATALOG_FILE = Path(__file__).resolve().parents[1] / "cloud_models.yml"
VENDOR = "Kling AI"
PICTURE_FORMATS = ("jpeg", "jpg", "png")
KINDS = ("video", "image")
RAW_KEYS = ("routes", "limits")


def _duration(item: Dict[str, Any]) -> Optional[ParamSpec]:
    entry = item.get("durations")
    if not isinstance(entry, dict):
        return None
    label = "Duration (seconds)"
    description = "How long the clip runs. Longer clips cost more."
    if entry.get("values"):
        return ParamSpec(
            name="duration_s", kind="enum", values=tuple(entry["values"]),
            default=entry.get("default"), label=label, description=description,
        )
    return ParamSpec(
        name="duration_s", kind="range", minimum=float(entry["minimum"]), maximum=float(entry["maximum"]),
        step=1.0, integer=True, default=float(entry["default"]) if entry.get("default") is not None else None,
        label=label, description=description,
    )


def _aspect(item: Dict[str, Any], tasks: frozenset) -> Optional[ParamSpec]:
    values = tuple(item.get("aspect_ratios") or ())
    if not values:
        return None
    applies = frozenset(task for task in tasks if task != "img2video")
    note = "auto lets Kling choose the shape from the prompt." if "auto" in values else (
        "adaptive lets Kling choose the shape from the prompt." if "adaptive" in values else None
    )
    return ParamSpec(
        name="aspect_ratio", kind="enum", values=values, default=item.get("default_aspect_ratio", values[0]),
        label="Aspect ratio", description=note, tasks=frozenset() if applies == tasks else applies,
    )


def _extra(entry: Dict[str, Any]) -> ParamSpec:
    return ParamSpec(
        name=entry["name"], kind=entry["kind"], values=tuple(entry.get("values") or ()),
        default=entry.get("default"), label=entry.get("label"), description=entry.get("description"),
    )


def _params(item: Dict[str, Any], tasks: frozenset) -> List[ParamSpec]:
    params: List[ParamSpec] = []
    duration = _duration(item)
    if duration is not None:
        params.append(duration)
    aspect = _aspect(item, tasks)
    if aspect is not None:
        params.append(aspect)
    resolutions = tuple(item.get("resolutions") or ())
    if resolutions:
        params.append(ParamSpec(
            name="resolution", kind="enum", values=resolutions, default=item.get("default_resolution", resolutions[0]),
            label="Resolution", description="Larger sizes cost more." if len(resolutions) > 1 else None,
        ))
    if item.get("audio"):
        params.append(ParamSpec(
            name="generate_audio", kind="boolean", default=False, label="Generate audio",
            description="Also make a soundtrack. Audio costs more.",
        ))
    params.extend(_extra(entry) for entry in item.get("extras") or [])
    return sorted(params, key=lambda spec: spec.name)


def _inputs(item: Dict[str, Any]) -> List[MediaInputSpec]:
    specs: List[MediaInputSpec] = []
    for entry in item.get("inputs") or []:
        tasks = frozenset(entry.get("tasks") or ())
        start_only = entry["role"] == "first_frame" and tasks == frozenset({"img2video"})
        specs.append(MediaInputSpec(
            role=entry["role"], modality="image", min_items=int(entry.get("min_items", 1 if start_only else 0)),
            max_items=int(entry.get("max_items", 1)), max_bytes=entry.get("max_bytes"),
            formats=PICTURE_FORMATS, tasks=tasks,
        ))
    return specs


def model_spec(item: Any) -> Optional[CloudModelSpec]:
    if not isinstance(item, dict) or not isinstance(item.get("id"), str) or item.get("kind") not in KINDS:
        return None
    tasks = frozenset(task for task in item.get("tasks") or [] if isinstance(task, str))
    raw = {key: item[key] for key in RAW_KEYS if key in item}
    raw["slug"] = item.get("slug") or item["id"]
    raw["kind"] = item["kind"]
    return CloudModelSpec(
        provider_model_id=item["id"],
        label=str(item.get("label") or item["id"]),
        vendor=VENDOR,
        description=item.get("description"),
        tasks=tasks,
        outputs=frozenset({item["kind"]}),
        params=tuple(_params(item, tasks)),
        inputs=tuple(_inputs(item)),
        max_outputs_per_job=int(item.get("max_outputs_per_job", 1)),
        raw=raw,
    )


def catalog_specs(data: Dict[str, Any]) -> List[CloudModelSpec]:
    return [spec for spec in (model_spec(item) for item in data.get("models") or []) if spec is not None]
