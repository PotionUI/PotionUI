"""
Validation + canonicalization for the "Video Director" wire document.

The frontend submits `form_data.video_director` as a free-form JSON document
describing one of several composition modes (t2v/i2v/flf/director). The
"director" mode is capability-shaped, not name-shaped: a preset that declares
`segment_routing` runs it as a routed multi-segment chain (Wan -- per-segment
frames/loras/sub-types), a preset that does not runs it as one keyframe/audio
timeline generation (LTX). This module is the single gate between that document
and the pipes that consume it:
it never talks to models or the filesystem beyond resolving media paths, and it
never knows about specific model families - what's allowed in a given mode
comes entirely from the `capabilities` dict derived from the preset's
`vars.video_director`. The one exception is `derive_ltx_media_fields`'s
handling of a timeline shot's video-typed continuation reference, which reads
the referenced video file to extract and cache its last frame as an image (see
that function's docstring) -- there is no way to turn a rendered video output
into the image-typed leading-frame conditioning LTX's loader accepts without
decoding it somewhere, and this is the single gate the document already
passes through.

Like `src/features/prompt/expander.py`, this is intentionally a bag of plain
functions rather than a class: there is no state to carry between calls, and a
validator gains nothing from being an object.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.pipelines.pipes._shared.media.frame_extract import extract_frame
from src.features.prompt.reference_pool import build_reference_pool
from src.features.prompt.resource_sources import BundleMembersResolver
from src.features.video_director.shot_references import derive_shot_references
from src.platform.util.latents import generate_seed
from src.platform.util.path_resolution import (
    apply_preset_mode_overlay,
    merge_capability_overlay,
    resolve_media_ref as _resolve_media_ref,
)

logger = logging.getLogger(__name__)

_MEDIA_ROLES = {"first", "last", "keyframe"}
_CONTINUATION_SOURCES = {"tail_frames", "last_frame"}
# How a family's pipes consume an audio track: `condition` feeds it into the
# generation, `mux` lays it onto the finished video track. The normalizer only
# validates the value; which of the two a preset can actually honour is the
# pipe's business (LTX muxes, a native audio-conditioned family conditions).
_AUDIO_ROLES = {"condition", "mux"}

_SUB_TYPES = ("t2v", "i2v", "flf", "chain")
_RENDER_SCOPES = ("film", "shots")
# Which loaded checkpoint SET each resolved sub-type draws from. t2v shots run
# on the plain (16-channel) t2v experts; every image-conditioned shot -- a fresh
# start image (i2v), a start+end pair (flf), or a continuation of the previous
# segment's tail frames (chain) -- runs on the concat-i2v (36-channel) experts.
_I2V_SUB_TYPES = frozenset({"i2v", "flf", "chain"})

# Wan's chain generators (generator/{txt2vid_wan22,img2vid_wan22,
# chain_video_wan22}/main.py) cap PipeConfigSpec("frames", ...) at 257.
_CHAIN_MAX_FRAMES_HARD_CAP = 257
_CHAIN_STEPS_RANGE = (1, 150)
_CHAIN_CFG_RANGE = (0, 30)
# Every native video generator's PipeConfigSpec("fps", ...) caps at 1.0-60.0 --
# generator/{video_ltx,txt2vid_ltx,txt2vid_wan22,img2vid_wan22,
# chain_video_wan22}/main.py all agree, so this bound is safe to enforce
# regardless of preset/mode. The frame-COUNT ceiling is not: it differs per
# family (LTX 1001 vs Wan's 257 above), so it isn't hardcoded here -- a preset
# opts a non-chain mode into that check by declaring `limits.max_frames` (see
# content/presets/marketplace/LTX-2/preset.yml, mirroring generator/video_ltx +
# generator/txt2vid_ltx's PipeConfigSpec("frames", ..., max_value=1001)).
_FPS_RANGE = (1.0, 60.0)
# Mirrors the LTX causal VAE's temporal chunking (a valid frame count is
# 1 + k*8 -- see _TEMPORAL_DOWNSCALE / snap_frame_count in
# generator/txt2vid_ltx/main.py). Only exercised once `limits.max_frames`
# triggers the frame-count check below, so it never applies to Wan.
_LTX_TEMPORAL_DOWNSCALE = 8


class VideoDirectorValidationError(ValueError):
    """Raised with every problem found in a document, not just the first."""

    def __init__(self, errors: List[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))

    def __str__(self) -> str:
        return "; ".join(self.errors)


def derive_segment_sub_type(
    *, index: int, has_first_media: bool, has_last_media: bool, override: Optional[str]
) -> str:
    """Resolve one Director segment to its generation sub-type -- the SINGLE
    source of truth the pipeline, the pipes and the frontend all mirror.

    Contract (deterministic, so the frontend can display the same per-segment
    badge it would render without asking the server):

      1. an explicit ``override`` (segment ``sub_type``, one of t2v/i2v/flf/chain)
         always wins -- this is how a prompt-only later segment is forced to a
         fresh cut instead of continuing the previous one;
      2. else a segment carrying both a start and an end image is ``flf``;
      3. else a segment carrying a start image is ``i2v``;
      4. else the FIRST segment (index 0), prompt-only, is a fresh ``t2v`` shot;
      5. else a prompt-only LATER segment defaults to ``chain`` -- a continuation
         of the previous segment's tail frames.
    """
    if override in _SUB_TYPES:
        return override
    if has_first_media and has_last_media:
        return "flf"
    if has_first_media:
        return "i2v"
    if index == 0:
        return "t2v"
    return "chain"


def wan_model_set_for(sub_type: str) -> str:
    """Map a resolved sub-type to the checkpoint set that runs it: ``"i2v"`` for
    the concat-conditioned sub-types (i2v/flf/chain), ``"t2v"`` otherwise."""
    return "i2v" if sub_type in _I2V_SUB_TYPES else "t2v"


def derive_segment_routing(
    segments: List[Dict[str, Any]], media: List[Dict[str, Any]], *, continuation_disabled: bool = False,
) -> Dict[str, Any]:
    """Attach a resolved ``sub_type`` to every segment (in place) and return the
    document-level ``{needs_t2v_set, needs_i2v_set}`` flags the pipeline's
    conditional model-set loading branches on. ``segments[i]["sub_type"]`` is
    read as the per-segment override before deriving (see
    :func:`derive_segment_sub_type`).

    ``continuation_disabled`` coerces a DERIVED (un-overridden) ``"chain"``
    result to ``"t2v"`` -- a hard cut instead of a continuation. This is the
    silent half of the references/continuation incompatibility (see
    `normalize_video_director`'s ``chain_continuation_disabled``): a
    prompt-only later segment that would normally continue the previous one
    simply becomes an independent shot instead. An EXPLICIT ``sub_type:
    "chain"`` override under the same capability is rejected outright before
    this ever runs (`_normalize_segments`) -- this function only ever sees
    documents that already passed that check.
    """
    first_by_segment = {m.get("segment_id") for m in media if m.get("role") == "first"}
    last_by_segment = {m.get("segment_id") for m in media if m.get("role") == "last"}

    needs_t2v = needs_i2v = False
    for index, segment in enumerate(segments):
        seg_id = segment.get("id")
        sub_type = derive_segment_sub_type(
            index=index,
            has_first_media=seg_id in first_by_segment,
            has_last_media=seg_id in last_by_segment,
            override=segment.get("sub_type"),
        )
        if continuation_disabled and sub_type == "chain":
            sub_type = "t2v"
        segment["sub_type"] = sub_type
        if wan_model_set_for(sub_type) == "i2v":
            needs_i2v = True
        else:
            needs_t2v = True

    return {"needs_t2v_set": needs_t2v, "needs_i2v_set": needs_i2v}


_LIST_KEYS = ("segments", "media", "audio", "ic_lora")


def document_shape_errors(document: Any) -> List[str]:
    if not isinstance(document, Mapping):
        return [f"the document must be an object, got {type(document).__name__}"]
    errors: List[str] = []
    mode = document.get("mode")
    if mode is not None and not isinstance(mode, str):
        errors.append(f"mode must be a string, got {type(mode).__name__}")
    settings = document.get("settings")
    if settings is not None and not isinstance(settings, Mapping):
        errors.append(f"settings must be an object, got {type(settings).__name__}")
    for key in _LIST_KEYS:
        value = document.get(key)
        if value is not None and not isinstance(value, list):
            errors.append(f"{key} must be a list, got {type(value).__name__}")
    return errors


def normalize_video_director(
    document: Dict[str, Any],
    capabilities: Dict[str, Any],
    storage_dir: str,
    form_data: Optional[Dict[str, Any]] = None,
    prompt_resources: Optional[Sequence[Mapping[str, Any]]] = None,
    bundle_members: Optional[BundleMembersResolver] = None,
) -> Dict[str, Any]:
    """
    Validate `document` against `capabilities` and return a NEW canonical dict.

    `capabilities` is expected to already be the EFFECTIVE, post-overlay set
    (see `apply_preset_mode_overlay`) -- this function does not apply an
    overlay itself, it only reads the merged result. `form_data` is the
    submitting user's bound form values, needed only to build the reference
    pool a `per_shot` segment's prompt markers cite (see
    `shot_references.derive_shot_references`, fed `prompt_resources`);
    every other document shape ignores both.

    Raises `VideoDirectorValidationError` carrying every error found. Never
    mutates `document`; unknown top-level keys are preserved verbatim, unknown
    keys inside known structures are dropped.
    """
    shape_errors = document_shape_errors(document)
    if shape_errors:
        raise VideoDirectorValidationError(shape_errors)
    errors: List[str] = []
    capabilities = capabilities or {}
    form_data = form_data or {}
    modes = capabilities.get("modes") or {}
    limits = capabilities.get("limits") or {}
    routing_enabled = bool(capabilities.get("segment_routing"))
    references_capability = capabilities.get("references")
    reference_fields = capabilities.get("reference_fields") or []
    reference_pool, reference_pool_problems = build_reference_pool(
        reference_fields, form_data, prompt_resources or [], bundle_members,
    )
    storage_path = Path(storage_dir).resolve()

    out: Dict[str, Any] = {
        key: value
        for key, value in document.items()
        if key not in {"schema_version", "mode", "settings", "segments", "media", "audio", "ic_lora", "shot", "render"}
    }

    schema_version = document.get("schema_version")
    if schema_version is None:
        errors.append("missing schema_version")
    elif schema_version != 1:
        errors.append(
            f"unsupported schema_version {schema_version!r}: this server only understands schema_version 1 "
            "(the document was produced by a newer client than this server supports)"
        )

    mode = document.get("mode")
    # Lenient read of pre-director stored documents: the retired Wan "chain"
    # sub-mode is the routed "director" sub-mode now. Remap only when this
    # preset exposes a routed director mode; the canonical output always
    # carries the new mode string, never "chain".
    if mode == "chain" and "chain" not in modes and "director" in modes and routing_enabled:
        mode = "director"
    if mode not in modes:
        allowed = sorted(modes.keys())
        errors.append(f"unsupported mode {mode!r}: allowed modes are {allowed}")
        # Nothing else can be meaningfully validated without a known mode.
        raise VideoDirectorValidationError(errors)

    mode_caps = modes.get(mode) or {}
    if mode == "director" and references_capability == "per_shot":
        errors.extend(reference_pool_problems)
    # The "director" sub-mode's shape comes from capabilities, not its name: a
    # preset declaring segment_routing runs it as a routed multi-segment chain
    # (Wan), one that doesn't as a single keyframe/audio timeline generation
    # (LTX). Every branch below keys off these two flags, never the mode string.
    chain_style = mode == "director" and routing_enabled
    timeline_style = mode == "director" and not routing_enabled
    out["schema_version"] = 1
    out["mode"] = mode

    # A chain style whose mode declares `continuation` EXPLICITLY as `null`
    # (the key present, not merely absent -- see apply_preset_mode_overlay)
    # cannot combine continuation with whatever this mode is doing instead
    # (MiniMax-H3's `refs` mode: continuation's condition-row overlay has no
    # layout that also carries a reference-conditioned prefix). Absence of
    # the key changes nothing -- most chain presets never declare it at all
    # and keep their normal continuation behaviour.
    chain_continuation_disabled = (
        chain_style and "continuation" in mode_caps and mode_caps.get("continuation") is None
    )

    settings, duration = _normalize_settings(
        document.get("settings") or {}, chain_style, limits, mode_caps, errors,
        continuation_disabled=chain_continuation_disabled,
    )
    out["settings"] = settings

    segments = _normalize_segments(
        document.get("segments") or [], chain_style, timeline_style, mode_caps, duration, errors, routing_enabled,
        references_capability=references_capability if mode == "director" else None,
        reference_pool=reference_pool,
        prompt_resources=prompt_resources or [],
        continuation_disabled=chain_continuation_disabled,
        fps=settings.get("fps"),
        durations=allowed_durations(limits),
    )
    out["segments"] = segments
    segment_ids = {segment["id"] for segment in segments}

    media = _normalize_media(
        document.get("media") or [], mode, chain_style, timeline_style, mode_caps, duration,
        settings.get("fps"), segments, segment_ids, storage_path, errors,
        i2v_declared="i2v" in modes, flf_declared="flf" in modes,
    )
    out["media"] = media

    out["audio"] = _normalize_audio(document.get("audio") or [], mode_caps, storage_path, errors)
    out["ic_lora"] = _normalize_ic_lora(document.get("ic_lora") or [], timeline_style, mode_caps, storage_path, errors)

    shot = _normalize_shot(document.get("shot"), errors)
    if shot is not None:
        out["shot"] = shot

    render = _normalize_render(document.get("render"), segment_ids, errors)
    if render is not None:
        out["render"] = render

    if errors:
        raise VideoDirectorValidationError(errors)

    if routing_enabled:
        out.update(derive_segment_routing(
            out["segments"], out["media"], continuation_disabled=chain_continuation_disabled,
        ))

    out.update(derive_ltx_media_fields(out["media"], out["ic_lora"], out["settings"].get("fps"), storage_path))

    return out


def apply_model_overlay(capabilities: Dict[str, Any], overlay: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(overlay, dict):
        return dict(capabilities or {})
    return merge_capability_overlay(capabilities, overlay, add_modes=False)


def allowed_durations(limits: Mapping[str, Any]) -> List[float]:
    raw = (limits or {}).get("durations")
    if not isinstance(raw, (list, tuple)):
        return []
    return sorted({
        float(value) for value in raw
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
    })


def _matches_duration(seconds: float, durations: Sequence[float]) -> bool:
    return any(abs(float(seconds) - allowed) < 1e-6 for allowed in durations)


def _seconds_text(seconds: float) -> str:
    return f"{float(seconds):g}s"


def _durations_text(durations: Sequence[float]) -> str:
    labels = [f"{value:g}" for value in durations]
    if len(labels) == 1:
        return f"{labels[0]} seconds"
    return f"{', '.join(labels[:-1])} or {labels[-1]} seconds"


def _segment_length_problem(frames: int, fps: Any, durations: Sequence[float]) -> Optional[str]:
    if not durations or not isinstance(fps, (int, float)) or isinstance(fps, bool) or fps <= 0:
        return None
    if any(abs(frames - allowed * fps) <= 0.5 for allowed in durations):
        return None
    return (
        f"{_seconds_text(round(frames / fps, 3))} ({frames} frames at {fps:g} fps) is not a length this model "
        f"makes -- choose {_durations_text(durations)}"
    )


def round_half_up_common(value: float) -> int:
    """Match Jinja's default `round` filter (`method='common'`): halves round
    away from zero, unlike Python's banker's-rounding builtin `round()`."""
    import math

    return math.floor(value + 0.5) if value >= 0 else -math.floor(-value + 0.5)


def _media_ref_is_image(media_ref: Optional[Dict[str, Any]]) -> bool:
    """A resolved `{path, type, ...}` media reference is image-typed unless it
    explicitly says `type: "video"` (the default when `type` is absent, per
    the wire document's MediaRef contract)."""
    return ((media_ref or {}).get("type") or "image") != "video"


def _extract_last_video_frame_as_image(video_path: str, storage_path: Path) -> str:
    """Extract `video_path`'s (already resolved to an existing file inside
    `storage_path`) LAST frame and write it to a cached PNG under the storage
    root, returning that PNG's absolute path -- the shape
    `derive_ltx_media_fields` needs to place a director timeline shot's
    continuation reference (its predecessor shot's own rendered output
    video, see `frontend/src/lib/utils/directorContinuation.ts`) exactly
    like an image-typed 'first' entry.

    Delegates the actual decode to `extract_frame` (`_shared/media/
    frame_extract.py`, shared with the RIFE/FLF
    pipes that already extract a clip's last frame for chained conditioning)
    rather than re-deriving cv2 seek/fallback logic here. Cached by a digest
    of the source path + size + mtime so re-normalizing the same submission
    doesn't re-decode or accumulate duplicate files. Raises
    `VideoDirectorValidationError` if the file can't be opened or has no
    readable frames -- a continuation join must fail the generation
    explicitly, never silently fall back to a fresh cut.
    """
    import hashlib

    stat = Path(video_path).stat()
    digest = hashlib.sha1(f"{video_path}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")).hexdigest()[:24]
    cache_dir = storage_path / "generations" / "_director_continuation"
    cached_path = cache_dir / f"{digest}.png"
    if cached_path.exists():
        return str(cached_path)

    try:
        frame = extract_frame(video_path, index=-1)
    except ValueError as exc:
        raise VideoDirectorValidationError([f"media: continuation video {video_path!r} could not be read: {exc}"]) from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    frame.save(cached_path)
    return str(cached_path)


def derive_ltx_media_fields(
    media: List[Dict[str, Any]], ic_lora: List[Dict[str, Any]], fps: Any, storage_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Precompute the three lists the native LTX-2 pipeline
    (`content/presets/marketplace/LTX-2/modes/video/pipeline.yml`) needs but can no
    longer build itself: the strict/native template evaluator requires
    `@loop`'s `items:` to already BE a list, so the imperative
    `{% set ns = namespace() %}{% for %}...{{ ns.items | tojson }}` idiom that
    used to build one at render time can't run anymore (the boundary owns
    materialization, the YAML stays declarative).

    `media_images`: ordered list of resolved paths for 'first' (image-typed
    as-is; video-typed -- a director timeline shot's continuation reference,
    already validated to only occur there, see `_normalize_media` -- resolved
    to its LAST decoded frame via `_extract_last_video_frame_as_image`),
    then image-typed 'last', then image-typed 'keyframe' entries sorted by
    `at` (stable sort keeps original order for ties), then image-typed
    `ic_lora[].reference` entries (document order).

    `media_videos`: ordered list of resolved paths for video-typed 'last'
    (placed with `frame: "end"`, so the clip ends on the last frame), then
    video-typed 'keyframe' entries sorted by `at` (the clip starts there),
    then video-typed `ic_lora[].reference` entries (document order). Video
    keyframes only get here when the mode declares `video_keyframes`.

    `media_placements`: the SAME traversals (so each `index` stays aligned
    with the load order of whichever of `media_images`/`media_videos` its
    `source` names), each entry pre-shaped to `generator/video_ltx`'s
    `media_placements` config (`source`/`index`/`frame`/`strength`/`role`).
    Every `ic_lora` entry carrying a `reference` gets one `role: "reference"`
    placement, routed by ITS OWN media type -- an image reference is a
    `source: "image"` placement indexing into `media_images` (appended after
    the keyframe entries above); a video reference is a `source: "video"`
    placement indexing into `media_videos`. This is what makes an
    image-typed IC-LoRA reference work at all: the video loader
    (`_load_video_frames`, cv2-backed) cannot read a still image file, so a
    reference clip MUST be routed to the loader that matches its actual
    media type rather than being hardcoded to "video".
    """

    firsts = [m for m in media if m.get("role") == "first" and m.get("media") is not None]
    lasts = [m for m in media if m.get("role") == "last" and _media_ref_is_image(m.get("media"))]
    keyframes = sorted(
        (m for m in media if m.get("role") == "keyframe" and _media_ref_is_image(m.get("media"))),
        key=lambda m: m.get("at") or 0,
    )
    video_lasts = [
        m for m in media
        if m.get("role") == "last" and m.get("media") is not None and not _media_ref_is_image(m.get("media"))
    ]
    video_keyframes = sorted(
        (
            m for m in media
            if m.get("role") == "keyframe" and m.get("media") is not None and not _media_ref_is_image(m.get("media"))
        ),
        key=lambda m: m.get("at") or 0,
    )

    def _first_path(m: Dict[str, Any]) -> str:
        media_ref = m["media"]
        if _media_ref_is_image(media_ref):
            return media_ref["path"]
        if storage_path is None:
            # Every caller that can ever hand this function a video-typed
            # 'first' entry (a timeline director shot, gated by
            # `_normalize_media`'s `video_first_is_continuation`) also has a
            # storage path to cache the extracted frame under -- the only
            # caller that doesn't (`compile_shot_plan`, chain-style-only) can
            # never produce one (see that module's docstring). Reaching here
            # means a caller-contract was violated, not a user input problem.
            raise VideoDirectorValidationError(
                ["media: continuation video 'first' entry requires a storage path to resolve"]
            )
        return _extract_last_video_frame_as_image(media_ref["path"], storage_path)

    media_images = [_first_path(m) for m in firsts] + [m["media"]["path"] for m in lasts + keyframes]

    placements: List[Dict[str, Any]] = []
    index = 0
    for m in firsts:
        placements.append({"source": "image", "index": index, "frame": "first", "strength": m.get("strength", 1.0), "role": "keyframe"})
        index += 1
    for m in lasts:
        placements.append({"source": "image", "index": index, "frame": "last", "strength": m.get("strength", 1.0), "role": "keyframe"})
        index += 1
    for m in keyframes:
        frame = round_half_up_common((m.get("at") or 0) * (fps or 0))
        placements.append({"source": "image", "index": index, "frame": frame, "strength": m.get("strength", 1.0), "role": "keyframe"})
        index += 1

    media_videos: List[str] = []
    for m in video_lasts + video_keyframes:
        frame = "end" if m.get("role") == "last" else round_half_up_common((m.get("at") or 0) * (fps or 0))
        placements.append({"source": "video", "index": len(media_videos), "frame": frame, "strength": m.get("strength", 1.0), "role": "keyframe"})
        media_videos.append(m["media"]["path"])

    reference_clips = [ic for ic in ic_lora if ic.get("reference")]
    for ic in reference_clips:
        reference = ic["reference"]
        strength = ic.get("strength", 1.0)
        if _media_ref_is_image(reference):
            media_images.append(reference["path"])
            placements.append({"source": "image", "index": index, "frame": "first", "strength": strength, "role": "reference"})
            index += 1
        else:
            placements.append({"source": "video", "index": len(media_videos), "frame": "first", "strength": strength, "role": "reference"})
            media_videos.append(reference["path"])

    return {"media_images": media_images, "media_videos": media_videos, "media_placements": placements}


def _normalize_settings(
    settings: Dict[str, Any],
    chain_style: bool,
    limits: Dict[str, Any],
    mode_caps: Dict[str, Any],
    errors: List[str],
    *,
    continuation_disabled: bool = False,
) -> tuple:
    out: Dict[str, Any] = {}

    fps = settings.get("fps")
    if fps is None:
        fps = limits.get("default_fps", 24)
    fps_valid = isinstance(fps, (int, float)) and (_FPS_RANGE[0] <= fps <= _FPS_RANGE[1])
    if not fps_valid:
        errors.append(f"settings.fps must be between {_FPS_RANGE[0]} and {_FPS_RANGE[1]}, got {fps!r}")
    out["fps"] = fps

    duration = settings.get("duration")
    # A chain-style director derives its total duration from per-segment frame
    # counts, so its top-level duration is advisory (and may be absent); every
    # other shape validates a single clip duration against the preset's cap,
    # and (below) against the generator's real frame-count ceiling.
    if not chain_style:
        if duration is None:
            duration = limits.get("default_duration", 5.0)
        max_duration = limits.get("max_duration")
        duration_valid = isinstance(duration, (int, float)) and duration > 0
        if not duration_valid:
            errors.append(f"settings.duration must be > 0, got {duration!r}")
        elif max_duration is not None and duration > max_duration:
            duration = max_duration

        durations = allowed_durations(limits)
        if duration_valid and durations and not _matches_duration(duration, durations):
            errors.append(
                f"settings.duration: {_seconds_text(duration)} is not a length this model makes -- "
                f"choose {_durations_text(durations)}"
            )

        max_frames = limits.get("max_frames")
        if duration_valid and fps_valid and max_frames is not None:
            raw_frames = round_half_up_common(duration * fps)
            if raw_frames > max_frames:
                duration = max_frames / fps
                raw_frames = max_frames
            from src.platform.runtime.native.resolution import snap_frame_count

            frame_count = snap_frame_count(raw_frames, _LTX_TEMPORAL_DOWNSCALE)
            out["frame_count"] = frame_count
            out["effective_duration"] = frame_count / fps
    out["duration"] = duration

    out["resolution"] = settings.get("resolution") or ""

    seed = settings.get("seed")
    if seed is None or seed == -1:
        seed = generate_seed(-1)
    out["seed"] = seed

    continuation = settings.get("continuation")
    if continuation is not None and continuation_disabled:
        errors.append(
            "settings.continuation: this preset's current mode has no layout that combines a "
            "reference-conditioned prefix with continuation's own condition-row overlay -- drop "
            "settings.continuation (every shot becomes an independent cut) or switch out of this mode"
        )
        out["continuation"] = None
    elif continuation is not None:
        if not isinstance(continuation, dict):
            errors.append("settings.continuation must be an object")
        else:
            source = continuation.get("source")
            if source is not None and source not in _CONTINUATION_SOURCES:
                errors.append(f"settings.continuation.source must be one of {sorted(_CONTINUATION_SOURCES)}, got {source!r}")
            overlap_frames = continuation.get("overlap_frames", 0)
            max_overlap_frames = mode_caps.get("max_overlap_frames")
            if not isinstance(overlap_frames, int) or overlap_frames < 0:
                errors.append(f"settings.continuation.overlap_frames must be a non-negative int, got {overlap_frames!r}")
            elif max_overlap_frames is not None and overlap_frames > max_overlap_frames:
                errors.append(
                    f"settings.continuation.overlap_frames {overlap_frames} exceeds this mode's "
                    f"max_overlap_frames {max_overlap_frames}"
                )
            out["continuation"] = {
                "source": source,
                "overlap_frames": overlap_frames,
                "stitch": bool(continuation.get("stitch", True)),
            }
    else:
        out["continuation"] = None

    return out, out["duration"]


def _normalize_loras(loras: Any, allow: bool, context: str, errors: List[str]) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    if loras is None:
        return None
    if not allow:
        errors.append(f"{context}: loras are not supported by this preset")
        return None
    if not isinstance(loras, dict):
        errors.append(f"{context}: loras must be an object with 'high'/'low' lists")
        return None

    out: Dict[str, List[Dict[str, Any]]] = {}
    for bucket in ("high", "low"):
        items = loras.get(bucket) or []
        if not isinstance(items, list):
            errors.append(f"{context}: loras.{bucket} must be a list")
            continue
        normalized_items = []
        for i, item in enumerate(items):
            if not isinstance(item, dict) or not item.get("model"):
                errors.append(f"{context}: loras.{bucket}[{i}] requires a 'model'")
                continue
            strength = item.get("strength", 1.0)
            if not isinstance(strength, (int, float)):
                errors.append(f"{context}: loras.{bucket}[{i}].strength must be numeric")
                strength = 1.0
            normalized_items.append({"model": item["model"], "strength": max(0.0, min(4.0, float(strength)))})
        out[bucket] = normalized_items
    return out


def _normalize_segments(
    segments: List[Dict[str, Any]],
    chain_style: bool,
    timeline_style: bool,
    mode_caps: Dict[str, Any],
    duration: Any,
    errors: List[str],
    routing_enabled: bool = False,
    *,
    references_capability: Optional[str] = None,
    reference_pool: Optional[List[Tuple[str, Any]]] = None,
    prompt_resources: Sequence[Mapping[str, Any]] = (),
    continuation_disabled: bool = False,
    fps: Any = None,
    durations: Sequence[float] = (),
) -> List[Dict[str, Any]]:
    reference_pool = reference_pool or []
    if not segments:
        errors.append("segments: at least one segment is required")
        return []

    is_chain = chain_style
    is_director = timeline_style
    max_segments = mode_caps.get("max_segments", 8) if is_chain else None
    max_frames_per_segment = mode_caps.get("max_frames_per_segment") if is_chain else None
    per_segment_loras = bool(mode_caps.get("per_segment_loras")) if is_chain else False

    if is_chain and max_segments is not None and len(segments) > max_segments:
        errors.append(f"segments: chain mode allows at most {max_segments} segments, got {len(segments)}")

    out: List[Dict[str, Any]] = []
    for i, segment in enumerate(segments):
        context = f"segments[{i}]"
        if not isinstance(segment, dict):
            errors.append(f"{context}: must be an object")
            continue

        segment_id = segment.get("id") or f"seg-{i}"
        normalized: Dict[str, Any] = {
            "id": segment_id,
            "prompt": segment.get("prompt") or "",
            "negative_prompt": segment.get("negative_prompt") or "",
            "start": segment.get("start"),
            "end": segment.get("end"),
            "frames": segment.get("frames"),
            "seed": segment.get("seed"),
            "steps": segment.get("steps"),
            "cfg": segment.get("cfg"),
            "loras": segment.get("loras"),
        }

        if routing_enabled:
            # Per-segment sub-type OVERRIDE only; the final resolved value is
            # filled by derive_segment_routing() once media is known. Preserve
            # None here so the derivation runs for un-overridden segments.
            override = segment.get("sub_type")
            if override is not None and override not in _SUB_TYPES:
                errors.append(f"{context}: sub_type must be one of {list(_SUB_TYPES)}, got {override!r}")
                override = None
            elif continuation_disabled and override == "chain":
                errors.append(
                    f"{context}: continues the previous window (sub_type 'chain'), but this preset's "
                    "current mode has no layout that combines a reference-conditioned prefix with "
                    "continuation's own condition-row overlay -- make this segment a cut (drop 'chain') "
                    "or switch out of this mode"
                )
            normalized["sub_type"] = override

        if is_director:
            start, end = segment.get("start"), segment.get("end")
            if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                errors.append(f"{context}: start/end are required numbers in director mode")
            elif not (0 <= start < end):
                errors.append(f"{context}: start must be >= 0 and < end, got start={start} end={end}")
            elif isinstance(duration, (int, float)) and end > duration:
                errors.append(f"{context}: end {end} exceeds settings.duration {duration}")

        if is_chain:
            frames = segment.get("frames")
            # A mode that declares max_frames_per_segment owns its per-segment
            # ceiling outright (H3 windows legitimately run past Wan's 257);
            # the Wan-derived hard cap only bounds modes that declare nothing.
            frames_cap = max_frames_per_segment if max_frames_per_segment is not None else _CHAIN_MAX_FRAMES_HARD_CAP
            if not isinstance(frames, int) or frames < 1:
                errors.append(f"{context}: frames must be a positive int, got {frames!r}")
            else:
                if frames > frames_cap:
                    normalized["frames"] = frames_cap
                problem = _segment_length_problem(normalized["frames"], fps, durations)
                if problem:
                    errors.append(f"{context}: {problem}")

            steps = segment.get("steps")
            if steps is not None and (not isinstance(steps, int) or not (_CHAIN_STEPS_RANGE[0] <= steps <= _CHAIN_STEPS_RANGE[1])):
                errors.append(f"{context}: steps must be between {_CHAIN_STEPS_RANGE[0]} and {_CHAIN_STEPS_RANGE[1]}, got {steps!r}")

            cfg = segment.get("cfg")
            if cfg is not None and (not isinstance(cfg, (int, float)) or not (_CHAIN_CFG_RANGE[0] <= cfg <= _CHAIN_CFG_RANGE[1])):
                errors.append(f"{context}: cfg must be between {_CHAIN_CFG_RANGE[0]} and {_CHAIN_CFG_RANGE[1]}, got {cfg!r}")

            normalized["loras"] = _normalize_loras(segment.get("loras"), per_segment_loras, context, errors)
        else:
            for field in ("loras", "frames", "steps", "cfg"):
                if segment.get(field) is not None:
                    errors.append(f"{context}: '{field}' is only valid in a segment-chained director mode")
            normalized["loras"] = None
            normalized["frames"] = None
            normalized["steps"] = None
            normalized["cfg"] = None

        normalized["reference_indices"] = None
        if references_capability == "per_shot":
            derived = derive_shot_references(
                [normalized["prompt"], normalized["negative_prompt"]], reference_pool, prompt_resources,
            )
            normalized["prompt"], normalized["negative_prompt"] = derived.texts
            normalized["reference_indices"] = derived.indices
            errors.extend(f"{context}.prompt: {problem}" for problem in derived.problems)
            if derived.kinds and set(derived.kinds) == {"audio"}:
                errors.append(
                    f"{context}.prompt: cites only audio references -- an audio reference has to be cited "
                    "together with at least one picture or video reference"
                )

        out.append(normalized)

    if is_director:
        # Sort by start; touching edges are fine, overlaps are not.
        sortable = [s for s in out if isinstance(s.get("start"), (int, float))]
        sortable.sort(key=lambda s: s["start"])
        previous_end = None
        for s in sortable:
            if previous_end is not None and s["start"] < previous_end:
                errors.append(f"segments: '{s['id']}' overlaps the previous segment (starts at {s['start']} before {previous_end} ends)")
            previous_end = s.get("end", previous_end)
        unsortable = [s for s in out if not isinstance(s.get("start"), (int, float))]
        out = sortable + unsortable

    return out


def _normalize_media(
    media: List[Dict[str, Any]],
    mode: str,
    chain_style: bool,
    timeline_style: bool,
    mode_caps: Dict[str, Any],
    duration: Any,
    fps: Any,
    segments: List[Dict[str, Any]],
    segment_ids: set,
    storage_path: Path,
    errors: List[str],
    *,
    i2v_declared: bool = False,
    flf_declared: bool = False,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen_first: Dict[str, str] = {}
    seen_last: Dict[str, str] = {}
    keyframe_count = 0
    chain_keyframes_first_only = chain_style and mode_caps.get("keyframes") == "first_only"
    # A chain-style director places keyframes only when its preset says the
    # family can honour one anywhere along the chain, not just at the opening
    # shot ("first_only"). Its timeline is the concatenation of the segments, so
    # the window a keyframe's `at` falls in comes from the per-segment frame
    # counts rather than settings.duration (which chain style never validates).
    chain_keyframes_anywhere = chain_style and mode_caps.get("keyframes") == "anywhere"
    keyframes_allowed = timeline_style or chain_keyframes_anywhere
    max_keyframes = (mode_caps.get("max_keyframes", 8) if keyframes_allowed else None)
    # Per-segment index/dict, needed by the join-aware edge-role checks below
    # (chain style only -- a fresh open/close is a property of a segment's
    # RESOLVED sub_type, not its position in the list).
    segment_by_id = {s.get("id"): s for s in segments if isinstance(s, dict)}
    index_by_id = {s.get("id"): i for i, s in enumerate(segments) if isinstance(s, dict)}

    # Edge-role capability gate for a `director`-mode document (chain or
    # timeline): `keyframes_allowed` above IS freePlacementAllowed (docs/
    # video-director.md) -- a director that admits a keyframe anywhere along
    # its timeline trivially admits the two fixed positions too. `i2v`/`flf`
    # declared each independently grant a leading edge (the family already
    # conditions on a start image for those single-shot modes); only `flf`
    # grants a trailing edge (a chain segment resolving to the `flf` sub-type
    # needs both -- see derive_segment_sub_type). Only meaningful for
    # mode == "director": t2v/i2v/flf documents are governed by the
    # mode-specific count/role rules above and below instead, and reaching
    # THIS mode at all already implies the matching capability is declared.
    #
    # This is a DOCUMENT-level "is the role admitted AT ALL" gate -- which
    # SEGMENT may actually carry one, for chain style, is a join-aware,
    # per-segment question the checks after the main loop below answer
    # (`derive_segment_sub_type`-driven, not tied to segment index -- see
    # their comment). `first_only` no longer means "segment 0 only": it means
    # "no free-floating keyframe timeline" (that's `chain_keyframes_anywhere`
    # /`keyframes_allowed`), distinct from where a segment's OWN edges land.
    leading_edge_allowed = i2v_declared or flf_declared or keyframes_allowed or chain_keyframes_first_only
    trailing_edge_allowed = flf_declared or keyframes_allowed

    keyframe_window = duration
    keyframe_window_label = "settings.duration"
    if chain_keyframes_anywhere:
        chain_frames = sum(s["frames"] for s in segments if isinstance(s.get("frames"), int))
        usable_fps = fps if isinstance(fps, (int, float)) and fps > 0 else None
        keyframe_window = (chain_frames / usable_fps) if usable_fps else None
        keyframe_window_label = "the chain's total duration"

    if mode == "t2v" and media:
        errors.append("media: t2v mode does not accept media references")
    if mode == "i2v" and len(media) != 1:
        errors.append(f"media: i2v mode requires exactly one media reference, got {len(media)}")
    if mode == "flf" and len(media) != 2:
        errors.append(f"media: flf mode requires exactly two media references (first + last), got {len(media)}")

    for i, item in enumerate(media):
        context = f"media[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{context}: must be an object")
            continue

        role = item.get("role")
        if role not in _MEDIA_ROLES:
            errors.append(f"{context}: role must be one of {sorted(_MEDIA_ROLES)}, got {role!r}")
            continue

        segment_id = item.get("segment_id")

        if role == "keyframe":
            if not keyframes_allowed:
                errors.append(f"{context}: keyframe media is only valid in a timeline director mode")
            at = item.get("at")
            if not isinstance(at, (int, float)) or at < 0 or (isinstance(keyframe_window, (int, float)) and at > keyframe_window):
                errors.append(f"{context}: at must be within [0, {keyframe_window_label}], got {at!r}")
            keyframe_count += 1
        else:
            if segment_id not in segment_ids:
                errors.append(f"{context}: segment_id {segment_id!r} does not reference an existing segment")
            elif role == "first":
                if mode == "director" and not leading_edge_allowed:
                    errors.append(f"{context}: this preset's director capabilities do not allow 'first' media")
                if segment_id in seen_first:
                    errors.append(f"{context}: segment {segment_id!r} already has a 'first' media reference")
                seen_first[segment_id] = item.get("id", context)
            elif role == "last":
                if mode == "director" and not trailing_edge_allowed:
                    errors.append(f"{context}: this preset's director capabilities do not allow 'last' media")
                if segment_id in seen_last:
                    errors.append(f"{context}: segment {segment_id!r} already has a 'last' media reference")
                seen_last[segment_id] = item.get("id", context)

        if mode == "i2v" and role != "first":
            errors.append(f"{context}: i2v mode only accepts the 'first' role")

        if mode == "flf" and role not in {"first", "last"}:
            errors.append(f"{context}: flf mode only accepts 'first'/'last' roles")

        strength = item.get("strength", 1.0)
        if not isinstance(strength, (int, float)):
            strength = 1.0
        strength = max(0.0, min(1.0, float(strength)))

        media_ref = _resolve_media_ref(item.get("media"), storage_path, context, errors)

        chain_video_first = role == "first" and chain_style and bool(mode_caps.get("continue_from_video"))
        video_first_is_continuation = (role == "first" and timeline_style) or chain_video_first
        video_keyframe = role in {"keyframe", "last"} and timeline_style and bool(mode_caps.get("video_keyframes"))
        if (
            role in {"keyframe", "first", "last"}
            and media_ref is not None
            and not _media_ref_is_image(media_ref)
            and not video_first_is_continuation
            and not video_keyframe
        ):
            errors.append(
                f"{context}: {role} media type {media_ref.get('type')!r} is not supported -- "
                "only image media is supported today"
            )
        elif chain_video_first and media_ref is not None and not _media_ref_is_image(media_ref):
            try:
                frame_path = _extract_last_video_frame_as_image(media_ref["path"], storage_path)
            except VideoDirectorValidationError as exc:
                errors.extend(f"{context}: {problem}" for problem in exc.errors)
            else:
                media_ref = {**media_ref, "type": "image", "path": frame_path, "source_video": media_ref["path"]}

        out.append({
            "id": item.get("id"),
            "role": role,
            "segment_id": segment_id,
            "at": item.get("at"),
            "strength": strength,
            "media": media_ref,
        })

    if mode == "flf" and out:
        roles = {entry["role"] for entry in out}
        seg_ids = {entry["segment_id"] for entry in out}
        if roles != {"first", "last"} or len(seg_ids) != 1:
            errors.append("media: flf mode requires one 'first' and one 'last' media reference on the same segment")

    # Join-aware edge-role checks for a routed chain (Wan/H3-style): a segment
    # is not pinned by INDEX to hold 'first'/'last' media -- any segment may,
    # as long as the media it's given is actually consumed. `derive_segment_sub_type`
    # is the single source of truth both here and in `derive_segment_routing`
    # (run later, on the same document) -- these two checks are the dead-knob
    # guard for the two ways this can go wrong:
    #  - 'first' media on a segment an explicit `sub_type: "chain"` override
    #    forces to continue instead -- the override always wins in
    #    `derive_segment_sub_type`, so the attached start image would be
    #    silently ignored.
    #  - 'last' media on a segment that won't resolve to 'flf' -- a trailing
    #    frame is only ever consumed paired with a leading one on the SAME
    #    segment (see generator/chain_video_wan22/main.py's `end = (...  if
    #    sub_type == "flf" and has_last else None)`); a segment carrying only
    #    the 'last' role has no effect at all.
    # Both are independent of `chain_keyframes_first_only` vs `_anywhere`: once
    # a mode admits an-edge-at-all (`leading_edge_allowed`/`trailing_edge_allowed`
    # above), which SEGMENT may carry it is a property of that segment's own
    # resolved sub_type, not its position in the list.
    if chain_style:
        for segment_id in seen_first:
            seg = segment_by_id.get(segment_id) or {}
            resolved = derive_segment_sub_type(
                index=index_by_id.get(segment_id, 0),
                has_first_media=True,
                has_last_media=segment_id in seen_last,
                override=seg.get("sub_type"),
            )
            if resolved == "chain":
                errors.append(
                    f"media: segment {segment_id!r} carries 'first' media but its sub_type is explicitly "
                    "'chain' -- a segment forced to continue from the previous one cannot also open on "
                    "its own frame"
                )
        for segment_id in seen_last:
            seg = segment_by_id.get(segment_id) or {}
            resolved = derive_segment_sub_type(
                index=index_by_id.get(segment_id, 0),
                has_first_media=segment_id in seen_first,
                has_last_media=True,
                override=seg.get("sub_type"),
            )
            if resolved != "flf":
                errors.append(
                    f"media: segment {segment_id!r} carries 'last' media but does not resolve to the "
                    "'flf' sub-type -- a trailing frame only has an effect on a segment that ALSO carries "
                    "a 'first' media reference"
                )

    if max_keyframes is not None and keyframe_count > max_keyframes:
        errors.append(f"media: at most {max_keyframes} keyframes are allowed, got {keyframe_count}")

    return out


def _normalize_audio(
    audio: List[Dict[str, Any]],
    mode_caps: Dict[str, Any],
    storage_path: Path,
    errors: List[str],
) -> List[Dict[str, Any]]:
    if not audio:
        return []

    if not mode_caps.get("audio"):
        errors.append("audio: audio tracks are only supported in a mode declaring the 'audio' capability")
        return []

    out: List[Dict[str, Any]] = []
    for i, item in enumerate(audio):
        context = f"audio[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{context}: must be an object")
            continue

        start = item.get("start", 0.0)
        if not isinstance(start, (int, float)) or start < 0:
            errors.append(f"{context}: start must be >= 0, got {start!r}")

        length = item.get("length")
        if not isinstance(length, (int, float)) or length <= 0:
            errors.append(f"{context}: length must be > 0, got {length!r}")

        trim_start = item.get("trim_start", 0.0)
        if not isinstance(trim_start, (int, float)) or trim_start < 0:
            errors.append(f"{context}: trim_start must be >= 0, got {trim_start!r}")

        role = item.get("role")
        if role is None:
            role = "condition"
        elif role not in _AUDIO_ROLES:
            errors.append(f"{context}: role must be one of {sorted(_AUDIO_ROLES)}, got {role!r}")
            role = "condition"

        media_ref = _resolve_media_ref(item.get("media"), storage_path, context, errors)
        if media_ref is None:
            errors.append(f"{context}: media is required")

        out.append({
            "id": item.get("id"),
            "role": role,
            "start": start,
            "trim_start": trim_start,
            "length": length,
            "media": media_ref,
        })

    return out


def _normalize_ic_lora(
    ic_lora: List[Dict[str, Any]],
    timeline_style: bool,
    mode_caps: Dict[str, Any],
    storage_path: Path,
    errors: List[str],
) -> List[Dict[str, Any]]:
    if not ic_lora:
        return []

    if not timeline_style or not mode_caps.get("ic_lora"):
        errors.append("ic_lora: ic_lora is only supported in a timeline director mode with the 'ic_lora' capability")
        return []

    out: List[Dict[str, Any]] = []
    for i, item in enumerate(ic_lora):
        context = f"ic_lora[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{context}: must be an object")
            continue

        lora = item.get("lora") or {}
        if not isinstance(lora, dict) or not lora.get("model"):
            errors.append(f"{context}: lora.model is required")
            model, lora_strength = None, 1.0
        else:
            model = lora["model"]
            lora_strength = lora.get("strength", 1.0)
            if not isinstance(lora_strength, (int, float)):
                lora_strength = 1.0
            lora_strength = max(0.0, min(1.0, float(lora_strength)))

        reference = item.get("reference")
        reference_ref = None
        if reference is not None:
            reference_ref = _resolve_media_ref(reference, storage_path, f"{context}.reference", errors)

        strength = item.get("strength", 1.0)
        if not isinstance(strength, (int, float)):
            strength = 1.0
        strength = max(0.0, min(1.0, float(strength)))

        out.append({
            "id": item.get("id"),
            "lora": {"model": model, "strength": lora_strength},
            "reference": reference_ref,
            "strength": strength,
        })

    return out


def _normalize_shot(shot: Any, errors: List[str]) -> Optional[Dict[str, Any]]:
    """Validate and echo the optional ``shot`` provenance key: which editor
    shot a per-shot wire submission was compiled from. Purely informational --
    the pipeline, the pipes, and every other normalizer function never branch
    on it -- so a document without one normalizes to no key at all rather
    than a synthesized default (a chain-style document compiled as a whole
    film has no single owning shot).
    """
    if shot is None:
        return None

    context = "shot"
    if not isinstance(shot, dict):
        errors.append(f"{context}: must be an object")
        return None

    allowed_keys = {"id", "index", "count", "title"}
    unknown = sorted(set(shot.keys()) - allowed_keys)
    if unknown:
        errors.append(f"{context}: unknown keys {unknown}")

    shot_id = shot.get("id")
    if not isinstance(shot_id, str) or not shot_id:
        errors.append(f"{context}.id: must be a non-empty string, got {shot_id!r}")

    index = shot.get("index")
    if isinstance(index, bool) or not isinstance(index, int):
        errors.append(f"{context}.index: must be an integer, got {index!r}")
        index = None

    count = shot.get("count")
    if isinstance(count, bool) or not isinstance(count, int):
        errors.append(f"{context}.count: must be an integer, got {count!r}")
        count = None

    if index is not None and count is not None and not (0 <= index < count):
        errors.append(f"{context}: index must satisfy 0 <= index < count, got index={index!r} count={count!r}")

    title = shot.get("title")
    if title is not None and not isinstance(title, str):
        errors.append(f"{context}.title: must be a string, got {title!r}")
        title = None

    out: Dict[str, Any] = {"id": shot_id, "index": index, "count": count}
    if title is not None:
        out["title"] = title
    return out


def _normalize_render(render: Any, segment_ids: set, errors: List[str]) -> Optional[Dict[str, Any]]:
    """Validate and echo the optional ``render`` key: which slice of the
    document this submission actually wants executed. ``"film"`` (or the key
    absent entirely) is the whole document, unchanged from every wire
    document before this key existed. ``"shots"`` names a SPAN of segment ids
    -- never an arbitrary filtered subset -- for
    ``src.features.video_director.compile.compile_shot_plan`` to cut down to
    after this function returns; this normalizer only validates the request
    shape, it never touches ``segments``/``media``/``audio`` to honour it.
    """
    if render is None:
        return None

    context = "render"
    if not isinstance(render, dict):
        errors.append(f"{context}: must be an object")
        return None

    allowed_keys = {"scope", "shot_ids"}
    unknown = sorted(set(render.keys()) - allowed_keys)
    if unknown:
        errors.append(f"{context}: unknown keys {unknown}")

    scope = render.get("scope")
    if scope not in _RENDER_SCOPES:
        errors.append(f"{context}.scope: must be one of {list(_RENDER_SCOPES)}, got {scope!r}")
        return None

    shot_ids = render.get("shot_ids")
    if scope == "film":
        if shot_ids:
            errors.append(f"{context}.shot_ids: only valid when scope is 'shots', got {shot_ids!r}")
        return {"scope": "film", "shot_ids": []}

    if (
        not isinstance(shot_ids, list)
        or not shot_ids
        or not all(isinstance(shot_id, str) and shot_id for shot_id in shot_ids)
    ):
        errors.append(f"{context}.shot_ids: must be a non-empty list of non-empty strings, got {shot_ids!r}")
        return {"scope": "shots", "shot_ids": []}

    unknown_ids = [shot_id for shot_id in shot_ids if shot_id not in segment_ids]
    if unknown_ids:
        errors.append(f"{context}.shot_ids: unknown segment id(s) {unknown_ids}")

    return {"scope": "shots", "shot_ids": list(shot_ids)}
