from __future__ import annotations

import logging
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

from src.platform.util.path_resolution import resolve_within

logger = logging.getLogger(__name__)

_EXTENSION_KINDS = {
    **dict.fromkeys((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".avif", ".tif", ".tiff"), "image"),
    **dict.fromkeys((".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"), "video"),
    **dict.fromkeys((".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus"), "audio"),
}
_MEDIA_FIELD_TYPES = frozenset({"image", "video", "audio", "media"})
_STORAGE_ROOTS = ("uploads", "generations", "tmp")
_SECRET_KEY = re.compile(r"secret|token|password|api_?key|credential", re.IGNORECASE)
_MAX_REFERENCES = 64


def _kind_of(name: str, declared: Any) -> Optional[str]:
    if isinstance(declared, str):
        head = declared.split("/", 1)[0].lower()
        if head in ("image", "video", "audio"):
            return head
    return _EXTENSION_KINDS.get(PurePosixPath(name.split("?", 1)[0]).suffix.lower())


def _source_of(item: Any) -> Tuple[Optional[str], Dict[str, Any]]:
    if isinstance(item, str):
        return item, {}
    if isinstance(item, dict):
        for key in ("relative_path", "path", "url"):
            value = item.get(key)
            if isinstance(value, str) and value:
                if key == "path" and (value.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", value)):
                    continue
                return value, item
    return None, {}


def _served(source: str, storage_dir: Optional[Path]) -> Optional[Tuple[str, bool]]:
    if source.startswith("data:"):
        return None
    if re.match(r"^https?://", source, re.IGNORECASE):
        return source, True
    relative = source.replace("\\", "/").lstrip("/")
    if relative.startswith("api/media/"):
        relative = relative[len("api/media/"):]
    parts = PurePosixPath(relative).parts
    if not parts or parts[0] not in _STORAGE_ROOTS or ".." in parts or len(parts) < 2:
        return None
    if parts[0] == "generations":
        if len(parts) < 3:
            return None
        url = f"/api/media/generations/{parts[-2]}/{parts[-1]}"
    else:
        url = f"/api/media/{parts[0]}/{parts[-1]}"
    available = False
    if storage_dir is not None:
        resolved = resolve_within(storage_dir.resolve(), relative, must_exist=True)
        available = resolved is not None and resolved.is_file()
    return url, available


def _items(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    return [value]


def collect_references(
    form_data: Any,
    storage_dir: Optional[Path],
    labels: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    if not isinstance(form_data, dict):
        return []
    labels = labels or {}
    found: List[Dict[str, Any]] = []
    for field, value in form_data.items():
        if not isinstance(field, str) or field.endswith("__origin") or _SECRET_KEY.search(field):
            continue
        for item in _items(value):
            source, meta = _source_of(item)
            if source is None:
                continue
            served = _served(source, storage_dir)
            if served is None:
                continue
            url, available = served
            name = meta.get("name") if isinstance(meta.get("name"), str) and meta.get("name") else None
            display = name or PurePosixPath(source.split("?", 1)[0]).name
            kind = _kind_of(display, meta.get("type")) or _kind_of(source, None)
            if kind is None:
                continue
            reference = {
                "field": field,
                "label": labels.get(field) or field,
                "kind": kind,
                "url": url,
                "name": display,
                "available": available,
            }
            caption = meta.get("label")
            if isinstance(caption, str) and caption.strip():
                reference["caption"] = caption.strip()
            found.append(reference)
            if len(found) >= _MAX_REFERENCES:
                return found
    return found


def media_field_labels(preset_loader: Any, preset_id: Optional[str], mode: Optional[str], form_name: Optional[str]) -> Dict[str, str]:
    if preset_loader is None or not preset_id or not mode:
        return {}
    from src.features.presets.templates import default_form_name, find_mode, sorted_forms

    try:
        preset = preset_loader.get(preset_id)
        mode_template = find_mode(preset, mode) if preset is not None else None
        forms = sorted_forms(mode_template) if mode_template is not None else []
        if not forms:
            return {}
        target = form_name or default_form_name(mode_template)
        form = next((f for f in forms if f.name == target), forms[0])
    except Exception:
        logger.exception("preset lookup failed while labelling generation references")
        return {}

    labels: Dict[str, str] = {}

    def walk(fields: Any) -> None:
        for field in fields or []:
            if field.name and field.type in _MEDIA_FIELD_TYPES and field.label:
                labels[field.name] = field.label
            if isinstance(field.children, list):
                walk(field.children)

    walk(form.fields)
    return labels
