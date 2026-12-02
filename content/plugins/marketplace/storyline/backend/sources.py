import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

from . import core_bridge
from .errors import StorylineError, invalid, not_found

logger = logging.getLogger("plugins.storyline")

MEDIA_FILES = "/api/media/files"
PENDING_STATES = ("pending", "running", "queued", "starting")
FAILED_STATES = ("failed", "cancelled", "canceled")


@dataclass
class ResolvedSource:
    state: str
    media_type: str
    output_id: Optional[str] = None
    library_item_id: Optional[str] = None
    generation_id: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    duration_ms: Optional[int] = None
    url: Optional[str] = None
    thumbnail_url: Optional[str] = None
    seed: Optional[int] = None


def output_urls(output_id: str) -> Dict[str, str]:
    return {"url": f"{MEDIA_FILES}/{output_id}", "thumbnail_url": f"{MEDIA_FILES}/{output_id}?size=medium"}


def _kind(entry: Dict[str, Any]) -> str:
    value = str(entry.get("file_type") or "").lower()
    return value if value in ("image", "video") else ""


def _from_entry(user: Any, generation_id: str, entry: Dict[str, Any]) -> ResolvedSource:
    media_type = _kind(entry)
    if not media_type:
        raise invalid("the file is neither an image nor a video", "source")
    seconds = entry.get("duration_seconds")
    return ResolvedSource(
        state="ready",
        media_type=media_type,
        output_id=entry["id"],
        generation_id=generation_id,
        width=entry.get("width"),
        height=entry.get("height"),
        duration_ms=int(round(seconds * 1000)) if isinstance(seconds, (int, float)) and seconds > 0 else None,
        seed=core_bridge.generation_seed(user, generation_id),
        **output_urls(entry["id"]),
    )


def _from_output(user: Any, output_id: str, generation_id: Optional[str]) -> ResolvedSource:
    owner_generation = generation_id or core_bridge.generation_of_output(output_id)
    if not owner_generation:
        raise not_found("The picture or video was not found")
    try:
        files = core_bridge.generation_files(user, owner_generation, final_only=False)
    except core_bridge.GenerationNotFoundException:
        raise not_found("The picture or video was not found") from None
    entry = next((item for item in files if item.get("id") == output_id), None)
    if entry is None:
        raise not_found("The picture or video was not found")
    return _from_entry(user, owner_generation, entry)


def _from_library(user: Any, item_id: str) -> ResolvedSource:
    ref = {"kind": "library", "item_id": item_id}
    try:
        resolved = core_bridge.resolve_media(user, ref)
    except core_bridge.MediaRefError:
        raise not_found("The library item was not found") from None
    media_type = resolved["media_type"]
    if media_type not in ("image", "video"):
        raise invalid("the library item is neither an image nor a video", "source")
    width = height = duration = None
    try:
        path = core_bridge.local_media_path(user, ref)
    except core_bridge.MediaRefError:
        path = None
    if path is not None:
        if media_type == "image":
            size = core_bridge.image_size(path)
            width, height = size if size else (None, None)
        else:
            probe = core_bridge.probe_video(path)
            if probe is not None:
                width, height, duration = probe.width, probe.height, int(round(probe.duration * 1000))
    url = f"/api/media/{resolved['value']}"
    return ResolvedSource(
        state="ready",
        media_type=media_type,
        library_item_id=item_id,
        width=width,
        height=height,
        duration_ms=duration,
        url=url,
        thumbnail_url=url,
    )


def _from_generation(user: Any, generation_id: str, expected: str) -> ResolvedSource:
    status = core_bridge.generation_status(user, generation_id)
    if status is None:
        raise not_found("The generation was not found")
    if status in FAILED_STATES:
        return ResolvedSource(state="failed", media_type=expected, generation_id=generation_id)
    if status != "completed":
        return ResolvedSource(state="pending", media_type=expected, generation_id=generation_id)
    files = [item for item in core_bridge.generation_files(user, generation_id) if _kind(item)]
    if not files:
        return ResolvedSource(state="failed", media_type=expected, generation_id=generation_id)
    matching = [item for item in files if _kind(item) == expected]
    return _from_entry(user, generation_id, (matching or files)[0])


def resolve(user: Any, source: Any, expected: str) -> ResolvedSource:
    if not isinstance(source, dict):
        raise invalid("must be an object with output_id, library_item_id or generation_id", "source")
    output_id = source.get("output_id")
    library_item_id = source.get("library_item_id")
    generation_id = source.get("generation_id")
    for name, value in (("output_id", output_id), ("library_item_id", library_item_id), ("generation_id", generation_id)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise invalid("must be a non-empty string", f"source.{name}")
    if output_id:
        resolved = _from_output(user, output_id, generation_id)
    elif library_item_id:
        resolved = _from_library(user, library_item_id)
    elif generation_id:
        resolved = _from_generation(user, generation_id, expected)
    else:
        raise invalid("needs output_id, library_item_id or generation_id", "source")
    if resolved.media_type != expected:
        raise StorylineError(422, "wrong_media_type", f"This needs {'a picture' if expected == 'image' else 'a video'}, not {'a picture' if resolved.media_type == 'image' else 'a video'}")
    return resolved
