from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from PIL import Image

from src.plugin_api.cloud import CloudError, CloudModelSpec, CloudRequest, LocalMedia, encode_media

IMAGE_TO_VIDEO = "image-to-video"
TEXT_TO_VIDEO = "text-to-video"
IMAGE_ROUTE = "image-generation"
IMAGE_TASKS = frozenset({"txt2img", "img_edit"})
EXTRA_PREFIX = "x."
MIN_SIDE = 300
MAX_STRETCH = 2.5
SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
MEDIA_TYPES = frozenset({"image/jpeg", "image/png"})
MAX_IMAGES_PER_JOB = 9


def _refuse(message: str, detail: str = "") -> CloudError:
    return CloudError("invalid_request", message, detail=detail, request_sent=False)


def input_spec(spec: CloudModelSpec, role: str, task: str) -> Any:
    for item in spec.inputs:
        if item.role == role and (not item.tasks or task in item.tasks):
            return item
    return None


def _check_prompt(prompt: str, limits: Any, label: str) -> None:
    if not limits:
        return
    english = sum(1 for char in prompt if ord(char) < 128)
    other = len(prompt) - english
    if english / float(limits[0]) + other / float(limits[1]) > 1:
        raise _refuse(
            f"The prompt is too long for {label}. Shorten it.",
            f"{len(prompt)} characters against limits {limits[0]} (English) and {limits[1]} (other)",
        )


def picture(media: LocalMedia, limit: Optional[int], label: str) -> str:
    path = Path(media.path)
    kind = (media.media_type or "").lower()
    if path.suffix.lower() not in SUFFIXES and kind not in MEDIA_TYPES:
        raise _refuse("Kling takes only JPEG or PNG pictures.", f"{label}: {path.suffix or kind}")
    if limit is not None and media.size > limit:
        raise _refuse(
            f"A picture is larger than Kling accepts ({limit // (1024 * 1024)} MB).", f"{label}: {media.size} bytes",
        )
    try:
        with Image.open(path) as opened:
            width, height = opened.size
    except (OSError, ValueError):
        raise _refuse("A picture could not be read.", f"{label}: unreadable image") from None
    if min(width, height) < MIN_SIDE:
        raise _refuse(f"Kling needs pictures at least {MIN_SIDE} pixels wide and tall.", f"{label}: {width}x{height}")
    if width / height > MAX_STRETCH or height / width > MAX_STRETCH:
        raise _refuse("A picture is too wide or too tall for Kling (at most 5 to 2).", f"{label}: {width}x{height}")
    return encode_media(path)


def _media(request: CloudRequest, role: str) -> List[LocalMedia]:
    return list(request.inputs.get(role) or [])


def _limit_for(request: CloudRequest, role: str) -> Optional[int]:
    item = input_spec(request.model, role, request.task)
    return item.max_bytes if item is not None else None


def _duration(request: CloudRequest) -> Optional[int]:
    param = next((item for item in request.model.params if item.name == "duration_s"), None)
    if param is None:
        return None
    value = request.params.get("duration_s")
    if value is None or value == "":
        value = param.default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        raise _refuse("The video length is not a number of seconds.") from None


def _default(request: CloudRequest, name: str) -> Any:
    value = request.params.get(name)
    if value is not None and value != "":
        return value
    return next((item.default for item in request.model.params if item.name == name), None)


def _settings(request: CloudRequest, route: str, has_first: bool, has_last: bool) -> Dict[str, Any]:
    spec = request.model
    limits = spec.raw.get("limits") or {}
    settings: Dict[str, Any] = {}
    duration = _duration(request)
    if duration is not None:
        settings["duration"] = duration
    resolution = _default(request, "resolution")
    if resolution:
        settings["resolution"] = str(resolution)
    if route != IMAGE_TO_VIDEO and not has_first:
        aspect = _default(request, "aspect_ratio")
        if aspect:
            settings["aspect_ratio"] = str(aspect)
    audio = request.params.get("generate_audio")
    if isinstance(audio, bool) and any(item.name == "generate_audio" for item in spec.params):
        settings["audio"] = "native" if audio else "off"
    for name, value in request.params.items():
        if name.startswith(EXTRA_PREFIX) and value is not None and value != "":
            settings[name[len(EXTRA_PREFIX):]] = value
    _check_combination(settings, limits, has_first, has_last)
    return settings


def _check_combination(settings: Mapping[str, Any], limits: Mapping[str, Any], has_first: bool, has_last: bool) -> None:
    resolution = settings.get("resolution")
    if settings.get("dynamic_range") == "hdr" and resolution not in (limits.get("hdr_resolutions") or [resolution]):
        raise _refuse("HDR needs 1080p or 4k. Pick a larger size or standard dynamic range.", f"hdr with {resolution}")
    if settings.get("audio") == "native":
        if resolution not in (limits.get("audio_resolutions") or [resolution]):
            raise _refuse("This model makes audio only at 1080p. Pick 1080p or turn audio off.", f"audio with {resolution}")
        if has_last and limits.get("audio_blocks_last_frame"):
            raise _refuse("This model cannot make audio when you add an end picture. Remove one or the other.", "audio with last_frame")
    if has_last and resolution not in (limits.get("last_frame_resolutions") or [resolution]):
        raise _refuse("An end picture needs 1080p with this model. Pick 1080p or remove the end picture.", f"last_frame with {resolution}")
    only = limits.get("first_frame_only_durations")
    if has_first and not has_last and only and settings.get("duration") not in only:
        raise _refuse(
            "With only a start picture this model makes clips of " + " or ".join(str(item) for item in only) + " seconds.",
            f"first_frame with duration {settings.get('duration')}",
        )


def _frames(request: CloudRequest, route: str) -> Tuple[List[LocalMedia], List[LocalMedia]]:
    first = _media(request, "first_frame")[:1]
    last = _media(request, "last_frame")[:1]
    label = request.model.label
    if request.task == "img2video" and not first:
        raise _refuse("Add the picture the video should start from.", "img2video without first_frame")
    if request.task == "txt2video" and (first or last):
        raise _refuse("Text to video takes no pictures.", "txt2video with pictures")
    if last and not first:
        raise _refuse("An end picture needs a start picture as well.", "last_frame without first_frame")
    if last and input_spec(request.model, "last_frame", request.task) is None:
        raise _refuse(f"{label} takes no end picture. Remove it or choose another model.", "last_frame not offered")
    if first and input_spec(request.model, "first_frame", request.task) is None:
        raise _refuse(f"{label} takes no start picture for this task.", "first_frame not offered")
    return first, last


def _references(request: CloudRequest) -> List[LocalMedia]:
    references = _media(request, "reference")
    if not references:
        return []
    item = input_spec(request.model, "reference", request.task)
    if item is None:
        raise _refuse(f"{request.model.label} takes no reference pictures for this task.", "reference not offered")
    if len(references) > item.max_items:
        raise _refuse(
            f"{request.model.label} takes at most {item.max_items} reference pictures.",
            f"{len(references)} references",
        )
    return references


def _contents(request: CloudRequest, first: List[LocalMedia], last: List[LocalMedia], references: List[LocalMedia]) -> List[Dict[str, Any]]:
    contents: List[Dict[str, Any]] = []
    if request.prompt:
        contents.append({"type": "prompt", "text": request.prompt})
    for media in first:
        contents.append({"type": "first_frame", "url": picture(media, _limit_for(request, "first_frame"), "first_frame")})
    for index, media in enumerate(references, start=1):
        contents.append({
            "type": "refer_image", "url": picture(media, _limit_for(request, "reference"), f"reference {index}"),
            "id": f"image_{index}",
        })
    for media in last:
        contents.append({"type": "last_frame", "url": picture(media, _limit_for(request, "last_frame"), "last_frame")})
    return contents


def _video_body(request: CloudRequest, route: str) -> Dict[str, Any]:
    limits = request.model.raw.get("limits") or {}
    first, last = _frames(request, route)
    references = _references(request) if request.task == "ref2video" else []
    if request.task == "ref2video" and not references:
        raise _refuse("Add at least one reference picture.", "ref2video without references")
    if request.task != "ref2video" and _media(request, "reference"):
        raise _refuse("This task takes no reference pictures.", "reference with " + request.task)
    if not request.prompt and request.task == "txt2video":
        raise _refuse("Write a prompt first.", "empty prompt")
    _check_prompt(request.prompt, limits.get("prompt"), request.model.label)
    settings = _settings(request, route, bool(first), bool(last))
    if route == TEXT_TO_VIDEO:
        return {"prompt": request.prompt, "settings": settings}
    return {"contents": _contents(request, first, last, references), "settings": settings}


def _image_body(request: CloudRequest) -> Dict[str, Any]:
    limits = request.model.raw.get("limits") or {}
    references = _references(request) if request.task == "img_edit" else []
    if request.task == "img_edit" and not references:
        raise _refuse("Add at least one picture to edit.", "img_edit without references")
    if not request.prompt:
        raise _refuse("Write a prompt first.", "empty prompt")
    crowded = limits.get("crowded_references")
    heavy = bool(crowded) and len(references) >= int(crowded)
    _check_prompt(request.prompt, limits.get("crowded_prompt") if heavy else limits.get("prompt"), request.model.label)
    if not 1 <= request.count <= MAX_IMAGES_PER_JOB:
        raise _refuse(f"Kling makes 1 to {MAX_IMAGES_PER_JOB} pictures per request.", f"count {request.count}")
    settings: Dict[str, Any] = {"result_type": "single", "n": int(request.count)}
    for name in ("resolution", "aspect_ratio"):
        value = _default(request, name)
        if value:
            settings[name] = str(value)
    return {"contents": _contents(request, [], [], references), "settings": settings}


def build_request(request: CloudRequest) -> Tuple[str, Dict[str, Any]]:
    spec = request.model
    routes = spec.raw.get("routes") or {}
    route = routes.get(request.task)
    if not route:
        raise _refuse(f"{spec.label} cannot do {request.task}. Choose a model that supports it.", f"no route for {request.task}")
    path = f"/{route}/{spec.raw.get('slug') or spec.provider_model_id}"
    if request.task in IMAGE_TASKS:
        return path, _image_body(request)
    return path, _video_body(request, route)
