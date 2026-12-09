"""
Generation Orchestrator

Orchestrates the complete generation lifecycle from request to completion.

This is the main application layer component that coordinates between:
- API layer (controllers, DTOs)
- Core layer (backends, generation outputs)
- Infrastructure layer (database, WebSocket)

Responsibilities:
- Coordinating generation start/stop/cancel operations
- Selecting the backend that provides the engine the preset declares
- Building pipelines using PipelineBuilder
- Processing outputs through OutputProcessor
- Managing generation status via GenerationStatusTracker (the single owner
  of generation state - backends are stateless executors)
- Bridging thread-produced outputs to the event loop via OutputBridge
- Sending WebSocket notifications

All backends receive the same pipeline_data format with processed pipes.
Backend selection is based on the engine declared by the preset.

Example:
    orchestrator = GenerationOrchestrator(...)
    result = await orchestrator.start_generation(request, user_id)
    # Returns: {'generation_id': '...', 'status': {...}, 'queue_position': None}

    status = await orchestrator.get_generation_status(generation_id)
    success = await orchestrator.cancel_generation(generation_id)
"""

import asyncio
import hashlib
import json
import logging
import time
import traceback
from contextlib import asynccontextmanager
from functools import partial
from typing import Dict, Any, List, Optional, Callable, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from src.features.presets.repository import DatabasePresetRepository
    from src.features.presets.fixed_prompt_repository import PresetFixedPromptRepository
    from src.features.generation.applied_prompt_repository import GenerationAppliedPromptRepository
    from src.features.models.access_policy import ModelAccessPolicy
    from src.features.users.repository import UserRepository
    from src.features.stats.generation_stats_repository import GenerationStatsRepository
    from src.features.media_index.indexer import MediaIndexer
    from src.platform.runtime.gpu import GpuMonitor
    from src.features.generation.records import File
    from src.features.generation.routing.router import GenerationRouter
    from src.features.models.locator import ModelLocator
    from src.features.content_safety.manager import ContentSafetyManager
    from src.features.cloud.capabilities import CloudCapabilities
    from src.features.cloud.policy import CloudGenerationPolicy
    from src.features.generation.output_broadcaster import GenerationOutputBroadcaster
    from src.features.plans.guard import LimitGuard
    from src.features.generation.grids.dto import GridCellRef

from src.platform.util.ids import generate_ulid
from src.platform.observability.profiling import get_profiler
from src.platform.database.rows import dt_iso
from src.features.media_index.indexer import PASS_TAGS
from src.features.media_index.mesh_thumbnails import render_and_store_mesh_thumbnail
from src.features.generation.pipeline_builder import PipelineBuilder
from src.features.generation.output_processor import OutputProcessor
from src.features.generation.prompt_batch import PROMPT_BATCH_SPLIT_NOTICE, PromptBatch, check_prompt_batch
from src.features.generation.prompt_batch_split_repository import PromptBatchSplitRepository
from src.features.generation.output_bridge import OutputBridge
from src.features.generation.backend_balancer import BackendBalancer
from src.features.generation.queue import QueuedGeneration
from src.features.generation.routing.health import BackendHealthTracker
from src.features.generation.routing.load import BackendLoadLedger
from src.features.generation.queue_dispatcher import CancelledBeforeStart, QueueDispatcher
from src.features.generation.scheduling import FAIR, SchedulingPolicy
from src.features.generation.prompt_expansion import LITERAL_JSON_PROMPTS_VAR, PromptExpander
from src.features.generation.fixed_prompt import FixedPromptRun, apply_fixed_prompt, fixed_prompt_applies
from src.features.generation.parameter_meta import ParamMetaStamp
from src.features.generation.notifier import GenerationNotifier
from src.features.generation.grids.repository import grid_repo
from src.features.generation.policy import GenerationPolicy
from src.features.generation.failure import (
    GenerationFailure,
    apply_failure,
    failure_for_code,
    failure_from_exception,
    failure_from_output,
    is_video_request,
)
from src.features.generation.content_blocked_output import ContentBlockedGenerationOutput
from src.features.content_safety.constants import ERROR_BANNED_PROMPT, ERROR_CONTENT_BLOCKED, ERROR_CHECK_UNAVAILABLE
from src.features.content_safety.errors import BannedPromptRefused
from src.features.generation.status_tracker import (
    GenerationState,
    GenerationStatusTracker,
    TERMINAL_STATES,
)
from src.features.backends.backend_registry import BackendRegistry
from src.features.backends.base_backend import BaseBackend
from src.features.generation.routing.contracts import (
    NoEligibleBackendError,
    PinnedBackendUnavailableError,
    RoutingRequest,
)
from src.features.generation.backend_pin import BackendPinPolicy
from src.features.models.form_refs import (
    collect_model_ids,
    is_model_ref,
    model_id_of,
    resolve_form_model_refs,
)
from src.features.models.exceptions import ModelAccessDeniedException
from src.features.presets.exceptions import PresetNotFoundException
from src.features.presets.mode_fields import model_fields
from src.pipelines.outputs import ErrorGenerationOutput, GalleryGenerationOutput, GenerationOutput, Progress, ProgressGenerationOutput
from src.features.generation.repository import generation_repo
from src.features.generation.records import Generation
from src.features.generation.dto import GenerationStatus
from src.features.generation.exceptions import (
    AdminAuthorityRequired,
    BackendPinError,
    DuplicateIdempotencyKey,
    ModeIsEditorError,
    IdempotencyKeyConflict,
    InvalidGenerationSourceException,
)
from src.features.generation.temp_source_tracker import temp_source_tracker
from src.platform.websocket.connection_hub import ConnectionHub
from src.platform.settings.settings import Settings
from src.platform.plugins.hooks import HookContext, await_hook_blocking_waits
from src.platform.plugins.limit_kinds import AdmissionRequest
from src.features.generation.hooks import GENERATION_HOOKS
from src.features.presets import PresetTemplateLoader
from src.features.presets.operations.access import require_preset_access
from src.features.presets.editor_modes import form_overrides_for
from src.features.presets.templates import PresetTemplate, find_mode, is_editor_key
from src.features.video_director import (
    apply_model_overlay,
    apply_preset_mode_overlay,
    compile_shot_plan,
    normalize_video_director,
)
from src.features.video_director.simple_modes import (
    build_simple_mode_document,
    is_director_backed,
    simple_mode_spec,
)
from src.features.music_director import (
    apply_preset_mode_overlay as apply_music_director_mode_overlay,
    compile_sections_to_lyrics,
    normalize_music_director,
)
from src.features.backends.backend_config import NATIVE_ENGINE
from src.features.cloud.contracts import CLOUD_ENGINE
from src.features.cloud.director import director_overlay
from src.platform.security.user_ref import cloud_user_ref
from src.features.generation.output_types import output_type_registry
from src.features.forms.binding import bind_form, form_field_index, FormBindingError
from src.features.prompt.resource_sources import BundleMembersResolver, member_kinds_resolver, prompt_resource_sources
from src.platform.plugins.prompt_resource_sources import PromptResourceCaller, PromptResourceSourceRegistry
from src.features.prompt.resources import mode_prompt_resources, resolve_generation_prompts
from src.features.kits.expansion import KitExpander, split_kit_rows
from src.features.kits.generation import expand_request as expand_kits_in_request
from src.features.generation.memory_advisory import (
    _WEIGHT_LOAD_MARGIN,
    _activation_headroom_gb,
    _frame_count,
    _parse_resolution,
    active_pipe_vram_hints,
    estimate_request_memory,
    resolve_budget_evidence,
    resolve_device_evidence,
)

logger = logging.getLogger(__name__)

# `form.upscale`'s two "on" values (see content/presets/marketplace/LTX-2/modes/video/
# pipeline.yml) to the rational scale `latent_upscaler/ltx`'s resampler
# actually runs -- "off" (or anything else) means no two-stage recipe, so
# `_check_ltx_two_stage_geometry` below has nothing to preflight.
_LTX_UPSCALE_SCALES = {"1.5x": 1.5, "2.0x": 2.0}


def _check_ltx_two_stage_geometry(preset_template, mode: str, form_data: Dict[str, Any]) -> None:
    """Preflight: fail BEFORE stage 1 ever runs when the LTX two-stage
    upscale's stage-2 resolution won't agree with what `latent_upscaler/ltx`
    will actually hand it -- see `src/pipelines/pipes/latent_upscaler/ltx/
    geometry.py`'s module docstring for why the two can disagree (a real gap
    in the 1.5x rational resampler's rounding, not a bug in either stage on
    its own). Previously this only surfaced as a 400 AFTER the expensive
    stage-1 render, as generator/video_ltx's "initial_latent token count"
    guard.

    Scoped narrowly: only the LTX family's Director `video` mode has an
    independent, separately-configured stage-2 resolution to disagree with
    (the standalone `upscale` mode derives its refine geometry entirely from
    the upsampled latent -- see that pipeline's header comment -- so it has
    nothing to preflight). Gated on the preset's own `tags` (the same
    family-tagging convention `@config:*_tags` model filters use), not a
    hardcoded preset id, so any current/future LTX-tagged preset sharing this
    `upscale`/`resolution` form shape is covered.
    """
    director_capabilities = (getattr(preset_template, "vars", None) or {}).get("video_director")
    if not is_director_backed(director_capabilities, mode) or "ltx" not in (getattr(preset_template, "tags", None) or []):
        return
    scale = _LTX_UPSCALE_SCALES.get(form_data.get("upscale"))
    if scale is None:
        return
    wh = _parse_resolution(form_data)
    if wh is None:
        return
    width, height = wh

    from src.pipelines.pipes.latent_upscaler.ltx.geometry import (
        compute_two_stage_geometry,
        nearest_achievable_resolution,
        required_axis_divisor,
    )

    geometry = compute_two_stage_geometry(width, height, scale)
    if geometry.ok:
        return

    suggested_w, suggested_h = nearest_achievable_resolution(width, height, scale)
    upscale_label = form_data.get("upscale")
    divisor = required_axis_divisor(scale)
    raise ValueError(
        f"LTX {upscale_label} upscale of {width}x{height} is not achievable: the upsampled "
        f"stage-1 latent lands on a {geometry.actual_width_lat}x{geometry.actual_height_lat} grid, "
        f"but the refine stage is configured for {geometry.expected_width_lat}x{geometry.expected_height_lat} "
        f"(target resolution {geometry.stage2_width}x{geometry.stage2_height}) -- {upscale_label} only lands "
        f"on a clean grid when both the width and height are multiples of {divisor}px. "
        f"Nearest achievable resolution: {suggested_w}x{suggested_h}. You can also switch Upscale to 2.0x, "
        f"which is always achievable at any resolution."
    )


def _carries_a_one_frame_tail(
    timing: Dict[str, Any], form_data: Dict[str, Any], model_sha256: Optional[Callable[[Any], Optional[str]]],
) -> bool:
    rule = timing.get('one_frame_tail')
    if model_sha256 is None or not isinstance(rule, dict) or not isinstance(rule.get('model_field'), str):
        return False
    hashes = {str(item).lower() for item in rule.get('sha256') or []}
    sha256 = model_sha256(form_data.get(rule['model_field']))
    return isinstance(sha256, str) and sha256.lower() in hashes


def _is_form_default(preset_template: PresetTemplate, mode: str, field_name: str, value: Any) -> bool:
    if value is None:
        return True
    try:
        field = form_field_index(preset_template, mode).get(field_name)
    except Exception:
        return False
    return field is not None and value == field.default


def _request_prompt_pair(request) -> Tuple[str, str]:
    prompts = getattr(request, 'prompts', None)
    if not isinstance(prompts, (list, tuple)) or not prompts:
        return '', ''
    positive = getattr(prompts[0], 'positive', '')
    negative = getattr(prompts[0], 'negative', '')
    return (positive if isinstance(positive, str) else ''), (negative if isinstance(negative, str) else '')


def _prepare_director_form_data(
    preset_template: PresetTemplate,
    mode: str,
    form_data: Dict[str, Any],
    user_id: Optional[str],
    settings: Settings,
    model_overlay: Optional[Callable[[Any], Optional[Dict[str, Any]]]] = None,
    bundle_members: Optional[BundleMembersResolver] = None,
    model_sha256: Optional[Callable[[Any], Optional[str]]] = None,
    prompt_pair: Optional[Tuple[str, str]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Pure Video/Music Director canonicalization, shared by `start_generation`
    and `GenerationOrchestrator.preview_memory` so a preview's active loader
    set (which the Wan family's `model_loader/wan22` pipes gate on
    `video_director.needs_t2v_set`/`needs_i2v_set` - see
    `src.features.video_director.normalize.derive_segment_routing`) is built
    from the SAME normalized document a real generation would run against,
    not the raw wire document.

    Validates + canonicalizes `form_data['video_director']`/`['music_director']`
    against what this preset actually supports, exactly as `start_generation`
    does before persisting/queuing anything. No enqueue, hook, model load, or
    persistence here - only dict transforms and a (non-filesystem) storage-path
    lookup (`Settings.get_file_storage_directory`), so this is safe to call
    from a preview that must never have a side effect. Returns a NEW dict;
    `form_data` itself is never mutated.

    Raises:
        VideoDirectorValidationError / MusicDirectorValidationError: both
            ValueErrors - a malformed document is a validation failure the
            caller maps the same way `start_generation` always has (a 400 at
            the API boundary), never something silently swallowed.
    """
    form_data = dict(form_data or {})

    simple_spec = simple_mode_spec((preset_template.vars or {}).get('video_director'), mode)
    if simple_spec is not None:
        positive, negative = prompt_pair or ('', '')
        form_data['video_director'] = build_simple_mode_document(
            simple_spec, (preset_template.vars or {}).get('video_director'), form_data, positive, negative,
            placeholders=dry_run,
        )

    if isinstance(form_data.get('video_director'), dict):
        capabilities = (preset_template.vars or {}).get('video_director') or {}
        # A preset's Director capabilities can differ per preset mode
        # (e.g. MiniMax-H3's `video` vs `refs`) via
        # `preset_mode_overrides` -- see apply_preset_mode_overlay().
        capabilities = apply_preset_mode_overlay(capabilities, mode)
        model_field = capabilities.get('model_field')
        if model_overlay is not None and isinstance(model_field, str) and model_field:
            capabilities = apply_model_overlay(capabilities, model_overlay(form_data.get(model_field)))
        storage_dir = settings.get_file_storage_directory(user_id)
        raw_doc = form_data['video_director']

        # The frontend's plain "seed" field (shared with every other
        # generation mode) still hardcodes -1 into the director document's
        # own settings.seed, so it never reaches the normalizer. Let an
        # explicit form seed override the document's -1 here, before
        # normalization resolves it randomly. A -1/absent form seed changes
        # nothing: normalize_video_director() still rolls its own.
        form_seed = form_data.get('seed')
        if isinstance(form_seed, int) and form_seed != -1:
            raw_doc = {**raw_doc, 'settings': {**(raw_doc.get('settings') or {}), 'seed': form_seed}}

        normalized_doc = normalize_video_director(
            raw_doc, capabilities, storage_dir, form_data, mode_prompt_resources(preset_template, mode),
            bundle_members=bundle_members,
        )

        # A capability-declared `timing` block names a sibling FORM FIELD --
        # never part of the video_director document itself -- that carries a
        # generation-time pipe config value the stitched timeline needs to
        # see. Wan's `motion_latent_count` (SVI Pro 2.0 continuity) is the
        # first of these -- see the fuller rationale this replaced in
        # `start_generation`'s git history. A mode with no `timing`
        # capability leaves the document untouched.
        timing_capability = capabilities.get('timing')
        if isinstance(timing_capability, dict):
            field_name = timing_capability.get('motion_latent_count_field')
            if field_name:
                value = form_data.get(field_name)
                if value is None:
                    value = timing_capability.get('motion_latent_count_default', 1)
                if _carries_a_one_frame_tail(timing_capability, form_data, model_sha256) and _is_form_default(
                    preset_template, mode, field_name, form_data.get(field_name),
                ):
                    value = 1
                    form_data[field_name] = 1
                normalized_doc = {
                    **normalized_doc,
                    'settings': {
                        **(normalized_doc.get('settings') or {}),
                        'timing_profile': {'motion_latent_count': value},
                    },
                }

        # A per-shot submission ("Generate n selected" in the Video Director
        # console): the wire document still carries the WHOLE film's
        # segments, plus `render: {scope: "shots", shot_ids}` naming which
        # contiguous span to actually execute. Compile that span down AFTER
        # normalization -- see src/features/video_director/compile.py.
        # `scope == "film"` (or no `render` key at all) leaves the
        # normalized document untouched.
        render = normalized_doc.get('render')
        if isinstance(render, dict) and render.get('scope') == 'shots':
            normalized_doc = compile_shot_plan(
                normalized_doc, render.get('shot_ids') or [], family=capabilities.get('family'),
            )

        form_data['video_director'] = normalized_doc

    if isinstance(form_data.get('music_director'), dict):
        music_capabilities = (preset_template.vars or {}).get('music_director') or {}
        music_capabilities = apply_music_director_mode_overlay(music_capabilities, mode)
        storage_dir = settings.get_file_storage_directory(user_id)
        raw_music_doc = form_data['music_director']

        # Same discipline as the Video Director form-seed override above.
        music_form_seed = form_data.get('seed')
        if isinstance(music_form_seed, int) and music_form_seed != -1:
            raw_music_doc = {**raw_music_doc, 'settings': {**(raw_music_doc.get('settings') or {}), 'seed': music_form_seed}}

        music_document = normalize_music_director(raw_music_doc, music_capabilities, storage_dir, form_data)
        # `compile_sections_to_lyrics` is not wired into the normalizer
        # itself -- it's a pure function a preset's pipeline calls once its
        # document is on hand. Every normalized document gets a
        # `compiled_lyrics` key, always present, so a pipeline.yml can read
        # `music_director.compiled_lyrics` unconditionally.
        music_document['compiled_lyrics'] = compile_sections_to_lyrics(music_document.get('sections') or [])
        form_data['music_director'] = music_document

    return form_data


def _estimate_generation_vram_gb(form_data: Any) -> Optional[float]:
    """Best-effort VRAM need for a request, in GB - a documented LOWER BOUND.

    = (summed on-disk size of resolvable `model:<id>` references x weight-load
    margin) + a resolution/frames-scaled sampling activation term.

    Coverage: every model the form stores as a `model:<id>` reference. For the
    native presets (Krea-2/Qwen/Wan/LTX/Z-Image) the diffusion model, text
    encoder, VAE and LoRAs are all model-picker fields, so all are counted; a
    component a preset PINS in its config (not exposed as a picker) is outside
    form refs and is NOT counted. Partial coverage is intentional: an
    unresolvable size is skipped, so the sum is a lower bound - which, with the
    automatic "evict when estimate is null or exceeds free" rule, still errs
    toward evicting.

    Returns None only when NOTHING is resolvable: the request carries no model
    references, or none of the referenced models' sizes are indexed (weights are
    the anchor - an activation term alone would be a meaningless underestimate,
    and null routes the automatic flow to its safe "clear the room" default).
    Cheap: a couple of indexed-model lookups by id, no GPU/CUDA touched.
    """
    form_data = form_data or {}
    model_ids = collect_model_ids(form_data)
    if not model_ids:
        return None

    from src.features.models.repository import model_repo

    total_bytes = 0
    known = False
    for model_id in model_ids:
        try:
            model = model_repo.get_by_id(model_id, include_providers=False, include_tags=False)
        except Exception:
            model = None
        size = getattr(model, "file_size", None) if model is not None else None
        if size:
            total_bytes += int(size)
            known = True

    if not known:
        return None

    weights_gb = (total_bytes / (1024 ** 3)) * _WEIGHT_LOAD_MARGIN
    return round(weights_gb + _activation_headroom_gb(form_data), 2)


# The sibling-key suffix `bind_form` (src/features/forms/binding.py) passes
# through unstripped next to any declared media field. Kept as one constant
# so the wire shape only needs to change in one place.
_ORIGIN_SUFFIX = "__origin"


def _fingerprint_value(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return 'sha256:' + hashlib.sha256(value).hexdigest()
    return str(value)


def _submission_fingerprint(request) -> str:
    def plain(value):
        return value.model_dump() if hasattr(value, 'model_dump') else value

    prompts = getattr(request, 'prompts', None)
    payload = {
        'preset_id': getattr(request, 'preset_id', None),
        'mode': getattr(request, 'mode', None),
        'form_name': getattr(request, 'form_name', None),
        'form_data': getattr(request, 'form_data', None),
        'prompt': getattr(request, 'prompt', None),
        'negative_prompt': getattr(request, 'negative_prompt', None),
        'prompts': [plain(p) for p in prompts] if prompts else None,
    }
    pinned = getattr(request, 'backend', None)
    if isinstance(pinned, str) and pinned.strip():
        payload['backend'] = pinned.strip()
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=_fingerprint_value).encode()).hexdigest()


def _parse_generation_origins(form_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract and shape-validate every `<field>__origin` sibling key
    put on the wire, so a standalone run (e.g. Krea-2's Whole-Frame Enhance)
    can record which prior generation's output seeded its source field.

    Each recognized key must map to `{"generation_id": <non-empty str>,
    "file_index": <non-negative int>}`, and the field it names (`<field>`)
    must itself carry a truthy value in `form_data` - an origin link with
    nothing to be the origin OF is a malformed submission, not a link to
    silently drop.

    Returns one `{field_name, source_generation_id, source_file_index}` dict
    per origin key found (order follows `form_data` iteration; empty when
    the form carries none). Raises ValueError - mapped by the controller to
    the same 400 as any other submission validation failure - on a
    malformed shape.
    """
    form_data = form_data or {}
    origins: List[Dict[str, Any]] = []

    for key, value in form_data.items():
        if not key.endswith(_ORIGIN_SUFFIX):
            continue
        field_name = key[: -len(_ORIGIN_SUFFIX)]

        if not isinstance(value, dict):
            raise ValueError(f"'{key}' must be an object with generation_id and file_index")

        source_generation_id = value.get("generation_id")
        if not isinstance(source_generation_id, str) or not source_generation_id:
            raise ValueError(f"'{key}.generation_id' must be a non-empty string")

        source_file_index = value.get("file_index")
        if not isinstance(source_file_index, int) or isinstance(source_file_index, bool) or source_file_index < 0:
            raise ValueError(f"'{key}.file_index' must be a non-negative integer")

        if not form_data.get(field_name):
            raise ValueError(f"'{key}' has no corresponding value in field '{field_name}'")

        origins.append({
            "field_name": field_name,
            "source_generation_id": source_generation_id,
            "source_file_index": source_file_index,
        })

    return origins


def _validate_generation_origins(origins: List[Dict[str, Any]], user_id: str) -> None:
    """Confirm every `source_generation_id` an origin link names exists and
    belongs to `user_id`, BEFORE the submitting generation is persisted.

    Raises InvalidGenerationSourceException - never a plain ValueError - for
    a missing or foreign generation: the controller maps it to a 404, the
    same existence-concealing status `ModelNotFoundException` gets (a 403,
    or a message distinguishing "not found" from "not yours", would confirm
    the id exists to someone probing it).
    """
    for origin in origins:
        source = generation_repo.get_by_id(origin["source_generation_id"], user_id=user_id)
        if source is None:
            raise InvalidGenerationSourceException(
                "One or more referenced source generations are not available"
            )


def _drain_media_tagging(media_indexer, generation_id: str, pass_type: str) -> None:
    try:
        media_indexer.process_generation(generation_id, pass_type)
    except Exception:
        logger.exception(f"media tagging drain failed for generation {generation_id}")


def _render_mesh_thumbnails(file_service, repository, files: List['File']) -> None:
    """Runs on a worker thread via `asyncio.to_thread` - render is CPU/GL
    work, and several meshes from one generation render serially here, one
    background task at a time, rather than as a render storm."""
    for file_record in files:
        try:
            render_and_store_mesh_thumbnail(
                file_service, repository, file_record.id, file_record.file_path
            )
        except Exception:
            logger.exception(f"mesh thumbnail render failed for file {file_record.id}")


class GenerationOrchestrator:
    """
    Orchestrates the complete generation lifecycle.

    This class is responsible for:
    - Starting new generations with backend selection
    - Building pipelines from form data
    - Handling generation outputs and status updates
    - Cancelling running generations
    - Broadcasting WebSocket updates
    - Owning generation state via GenerationStatusTracker
    """

    def __init__(
        self,
        pipeline_builder: PipelineBuilder,
        backend_registry: BackendRegistry,
        connection_hub: ConnectionHub,
        settings: Settings,
        output_processor: 'OutputProcessor',
        preset_template_loader: PresetTemplateLoader,
        status_tracker: Optional[GenerationStatusTracker] = None,
        plugin_registry: Optional['PluginRegistry'] = None,
        notification_manager: Optional[Callable[..., Any]] = None,
        database_preset_repository: Optional['DatabasePresetRepository'] = None,
        model_access_policy: Optional['ModelAccessPolicy'] = None,
        user_repository: Optional['UserRepository'] = None,
        generation_stats_repository: Optional['GenerationStatsRepository'] = None,
        media_indexer: Optional['MediaIndexer'] = None,
        gpu_monitor: Optional['GpuMonitor'] = None,
        router: Optional['GenerationRouter'] = None,
        scheduling_policy_for: Optional[Callable[[str], SchedulingPolicy]] = None,
        model_locator: Optional['ModelLocator'] = None,
        content_safety: Optional['ContentSafetyManager'] = None,
        cloud_capabilities: Optional['CloudCapabilities'] = None,
        model_filename_resolver: Optional[Callable[[str, List[str], List[Any]], Optional[str]]] = None,
        cloud_policy: Optional['CloudGenerationPolicy'] = None,
        output_broadcaster: Optional['GenerationOutputBroadcaster'] = None,
        limit_guard: Optional['LimitGuard'] = None,
        prompt_resource_source_registry: Optional[PromptResourceSourceRegistry] = None,
        fixed_prompt_repository: Optional['PresetFixedPromptRepository'] = None,
        applied_prompt_repository: Optional['GenerationAppliedPromptRepository'] = None,
        *,
        kit_expander: KitExpander,
        backend_pins: BackendPinPolicy,
    ):
        """
        Initialize the generation orchestrator.

        Args:
            pipeline_builder: Builds pipeline configurations from form data
            backend_registry: Registry for selecting and accessing backends
            connection_hub: WebSocket connection manager for real-time updates
            settings: Application settings manager
            output_processor: Processes generation outputs through handlers
            preset_template_loader: Loader for preset templates
            status_tracker: Single owner of generation state/progress
            plugin_registry: Optional plugin registry for hook execution (backward compatible)
            notification_manager: Optional notification manager - emits generation
                completed/failed notifications for the owning user (best-effort;
                never breaks completion handling)
            database_preset_repository: Reads a preset's stored admin per-field
                form overrides so `bind_form` can enforce them. `None`
                (e.g. in tests that don't need it) skips override lookup - the
                submission binds against the preset's own declared defaults only.
            model_access_policy: Verifies every `model:<id>` reference the bound
                form carries is one the requesting user may reach, except
                references living under a field `bind_form` pinned
                via an admin override (`BoundForm.admin_pinned`) - an
                admin-pinned hidden/locked model default bypasses the user's
                own model-access scope by design. `None` skips enforcement.
            user_repository: Resolves `user_id` to a full `User` (for
                `account_type`) for `model_access_policy`. `None` skips
                enforcement (paired with `model_access_policy` above).
            generation_stats_repository: Writes the durable per-generation
                resource/timing row at completion. `None` (e.g. tests
                that don't need it) skips the write entirely.
            media_indexer: Queues a completed generation's final files
                for system tagging (best-effort; never breaks completion
                handling). `None` skips the enqueue entirely.
            router: Decides which enabled backend of the preset's engine
                executes the generation - see
                `src.features.generation.routing.router.GenerationRouter`
                and docs/generation-routing.md. `None` (most existing tests,
                and any deployment that hasn't wired one) skips routing
                entirely: `start_generation` falls back to
                `backend_registry.select_backend_for_generation` with no
                narrowing, exactly as if the engine had only ever had one
                backend.
            scheduling_policy_for: Resolves a backend id to its configured
                `SchedulingPolicy` (FIFO or fair), passed straight through to
                the `QueueDispatcher`/`GenerationQueue`. `None` (most existing
                tests) makes every backend FIFO.
        """
        self.pipeline_builder = pipeline_builder
        self.preset_template_loader = preset_template_loader
        self.backend_registry = backend_registry
        self.model_locator = model_locator
        self.model_filename_resolver = model_filename_resolver
        self.prompt_resource_source_registry = prompt_resource_source_registry or prompt_resource_sources()
        self.content_safety = content_safety
        self._content_tally: Dict[str, Dict[str, int]] = {}
        self._prompt_batches: Dict[str, PromptBatch] = {}
        self._prompt_batch_splitter = PromptBatchSplitRepository()
        self.fixed_prompt_repository = fixed_prompt_repository
        self.applied_prompt_repository = applied_prompt_repository
        self.kit_expander = kit_expander
        self._fixed_prompt_runs: Dict[str, FixedPromptRun] = {}
        self._param_meta: Dict[str, ParamMetaStamp] = {}
        self.generation_stats_repository = generation_stats_repository
        # Cheap stateless wrapper over `preset_template_loader`, used solely to
        # resolve a preset's display name at generation_stats write time (see
        # `src.features.stats.operations.record_completion`).
        from src.features.presets.file_repository import FilePresetRepository
        self._file_preset_repository_for_stats = FilePresetRepository(preset_template_loader)
        self.media_indexer = media_indexer
        self.connection_hub = connection_hub
        self.output_broadcaster = output_broadcaster
        self.settings = settings
        self.output_processor = output_processor
        self.plugin_registry = plugin_registry
        self.notification_manager = notification_manager
        self.database_preset_repository = database_preset_repository
        self.model_access_policy = model_access_policy
        self.router = router
        self.cloud_capabilities = cloud_capabilities
        self.cloud_policy = cloud_policy
        self.user_repository = user_repository
        self.backend_pins = backend_pins
        self.gpu_monitor = gpu_monitor
        self.limit_guard = limit_guard

        self.status_tracker = status_tracker or GenerationStatusTracker()

        self._scheduling_policy_for = scheduling_policy_for or (lambda backend_id: SchedulingPolicy())
        self.backend_health = BackendHealthTracker()
        self._queue_dispatcher = QueueDispatcher(
            status_tracker=self.status_tracker,
            dispatch=self._start_generation,
            policy_for=scheduling_policy_for,
            capacity_for=self._backend_capacity,
            hold_reason=self._hold_reason,
        )
        self.load_ledger = BackendLoadLedger(
            counts=self._queue_dispatcher.queue.counts, capacity=self._backend_capacity
        )
        self._balancer = BackendBalancer(
            dispatcher=self._queue_dispatcher,
            get_router=lambda: self.router,
            status_tracker=self.status_tracker,
            health=self.backend_health,
            get_backend=backend_registry.get_backend,
            list_backends=backend_registry.get_all_backends,
            fail_job=self._record_failure,
            run_backend_for=lambda generation_id: self._run_backends.get(generation_id),
            resolve_form=lambda form, backend: resolve_form_model_refs(form, backend, self.model_locator),
        )
        self.backend_health.add_listener(self._balancer.on_health_changed)
        register_departure = getattr(backend_registry, 'add_departure_listener', None)
        if callable(register_departure):
            register_departure(self._balancer.on_backend_departed)
        self._prompt_expander = PromptExpander(plugin_registry=plugin_registry)
        self._notifier = GenerationNotifier(notification_manager=notification_manager, grids=grid_repo)

        # Keeps OutputBridge.run() consumer tasks alive (fire-and-forget
        # tasks would otherwise be eligible for GC mid-flight).
        self._bridge_tasks: Dict[str, asyncio.Task] = {}
        self._idempotency_locks: Dict[tuple, tuple] = {}
        self._run_backends: Dict[str, Any] = {}
        self._cancel_requested: set = set()

        # Same GC-safety reason as `_bridge_tasks`: `_schedule_mesh_thumbnails`
        # fires a background render off the completion path, and nothing else
        # holds a reference to that task.
        self._mesh_thumbnail_tasks: set = set()
        self._media_tag_tasks: set = set()

        logger.debug("GenerationOrchestrator initialized")

    def _backend_capacity(self, backend_id: str) -> int:
        backend = self.backend_registry.get_backend(backend_id)
        capacity = getattr(backend, 'max_concurrent_runs', 1)
        if isinstance(capacity, int) and not isinstance(capacity, bool) and capacity >= 1:
            return capacity
        return 1

    @property
    def queue(self):
        """The single generation queue, owned by the QueueDispatcher."""
        return self._queue_dispatcher.queue

    def start_backend_probes(self) -> None:
        self._balancer.start_probing()

    async def stop_backend_probes(self) -> None:
        await self._balancer.stop_probing()

    def _hold_reason(self, backend_id: str) -> Optional[str]:
        if self.backend_health.is_healthy(backend_id):
            return None
        return self.backend_health.reason(backend_id) or 'unhealthy'

    def backend_load_snapshot(self, backend_id: str) -> Dict[str, Any]:
        load = self.load_ledger.load(backend_id)
        return {
            'queued': load.queued,
            'running': load.running,
            'max_concurrent_runs': load.capacity,
            'unhealthy_reason': self._hold_reason(backend_id),
        }

    def get_queue_info(self, generation_id: str) -> Optional[Dict[str, Any]]:
        return self._queue_dispatcher.queue_info(generation_id)

    def _read_vram_gb(self) -> tuple:
        if self.gpu_monitor is None or not getattr(self.gpu_monitor, "available", True):
            return None, None
        try:
            free_mb = self.gpu_monitor.get_free_vram()
            total_mb = self.gpu_monitor.get_total_vram()
        except Exception:
            logger.debug("before_start: VRAM read failed", exc_info=True)
            return None, None
        if free_mb is None or total_mb is None:
            return None, None
        return round(free_mb / 1024, 2), round(total_mb / 1024, 2)

    def _resolve_model_key(
        self,
        bound,
        preset_template: PresetTemplate,
        mode: str,
        user_id: Optional[str],
        request,
    ) -> Optional[str]:
        """The model identity a queued generation is scheduled against (the
        "fair" policy's affinity key - see `docs/backends.md` "Scheduling
        policy"). A hint for scheduling only - it says nothing about what is
        actually resident in VRAM.

        The bound form (still carrying `model:<id>` references, not yet
        rewritten to an engine-native path) is built through the same
        `PipelineBuilder` the dispatcher uses, so the identity comes from the
        pipes that will *actually* run - which loader is enabled - rather
        than the raw form: a preset's field order says nothing about which
        reference is the checkpoint, and a disabled loader's unused selection
        must never leak into the key. See
        `src.features.generation.model_identity.resolve_model_identity` for
        the signature itself. A pipeline that fails to build here (e.g. the
        preset later raises a template error the dispatch-time build will
        surface properly) disables affinity for this generation rather than
        failing enqueue - the dispatch-time build still reports the failure
        as today.
        """
        from src.features.models.repository import model_repo
        from src.features.generation.model_identity import resolve_model_identity

        try:
            built = self.pipeline_builder.build_pipeline(
                preset_id=preset_template,
                form_data=bound.values,
                mode=mode,
                form_name=bound.form_name,
                user_id=user_id,
                acts_as_admin=request._acts_as_admin,
            )
        except Exception:
            logger.debug("Model-identity pipeline build failed; affinity disabled", exc_info=True)
            return None

        return resolve_model_identity(
            built.pipes,
            lambda model_id: model_repo.get_by_id(model_id, include_providers=False, include_tags=False),
        )

    def _enforce_preset_access(self, preset_id: str, user_id: str) -> None:
        if self.database_preset_repository is None or self.user_repository is None:
            return
        user = self.user_repository.get_by_id(user_id)
        if user is None:
            raise PresetNotFoundException(preset_id)
        require_preset_access(
            self.database_preset_repository, user_id, preset_id, GenerationPolicy.is_admin(user)
        )

    def _enforce_admin_authority(
        self, preset_template: PresetTemplate, mode: str, bound, user_id: str, request
    ) -> None:
        if request._acts_as_admin or self.user_repository is None:
            return
        owner = self.user_repository.get_by_id(user_id)
        if not GenerationPolicy.is_admin(owner):
            return
        try:
            built = self.pipeline_builder.build_pipeline(
                preset_id=preset_template,
                form_data=bound.values,
                mode=mode,
                form_name=bound.form_name,
                user_id=user_id,
                acts_as_admin=False,
            )
        except Exception:
            logger.debug("Authority check could not build the pipeline", exc_info=True)
            return
        if built.needs_admin_authority:
            raise AdminAuthorityRequired("This preset is restricted to administrators")

    def _enforce_model_access(self, bound, user_id: str, preset_template=None, mode: Optional[str] = None) -> None:
        """Verify every `model:<id>` reference in `bound.values` is one
        `user_id` may reach, skipping references that live only under a
        field name in `bound.admin_pinned`.

        A no-op when `model_access_policy`/`user_repository` weren't wired
        (e.g. most existing tests).

        Raises:
            ModelNotFoundException / ModelAccessDeniedException: propagated
                from ModelAccessPolicy.verify_model_access, mapped by the
                controller to the house 404-not-403 pattern.
        """
        if self.model_access_policy is None or self.user_repository is None:
            return

        pinned = set(bound.admin_pinned)
        model_ids: set = set()
        for field_name, value in bound.values.items():
            if field_name in pinned:
                continue
            model_ids.update(collect_model_ids(value))

        slot_files = self._unresolved_slot_files(bound, pinned, preset_template, mode)

        if not model_ids and not slot_files:
            return

        user = self.user_repository.get_by_id(user_id)
        if user is None:
            raise ModelAccessDeniedException(f"User '{user_id}' not found")

        for model_id in model_ids:
            self.model_access_policy.verify_model_access(model_id, user)
        for value, model_types in slot_files:
            self.model_access_policy.verify_filename_access(value, model_types, user)

    @staticmethod
    def _unresolved_slot_files(bound, pinned: set, preset_template, mode: Optional[str]) -> list:
        mode_template = find_mode(preset_template, mode) if preset_template is not None else None
        if mode_template is None:
            return []
        found = []
        for name, spec in model_fields(mode_template).items():
            value = bound.values.get(name)
            if name in pinned or not isinstance(value, str) or not value.strip() or is_model_ref(value):
                continue
            configuration = spec.configuration or {}
            types = configuration.get("model_types") or ([configuration["model_type"]] if configuration.get("model_type") else [])
            found.append((value, [str(item) for item in types]))
        return found

    def _bind(
        self,
        preset_template,
        mode: str,
        form_name: Optional[str],
        raw_form_data: Any,
        user_id: str,
        storage_dir: Optional[str],
        field_overrides: Optional[Dict[str, Any]],
        backend: Any = None,
    ):
        capabilities = self.cloud_capabilities
        cloud_args = {}
        if capabilities is not None and preset_template.engine == CLOUD_ENGINE:
            backend_id = backend.backend_id if backend is not None else None
            cloud_args["cloud_capabilities"] = lambda model_id, driver: capabilities.spec_for(model_id, driver, backend_id)
        if self.model_filename_resolver is not None and preset_template.engine == NATIVE_ENGINE:
            cloud_args["model_resolver"] = self.model_filename_resolver
        return bind_form(
            preset_template,
            mode,
            form_name,
            raw_form_data,
            user_id,
            storage_dir=storage_dir,
            field_overrides=field_overrides,
            **cloud_args,
        )

    def _bundle_members(self, user_id: Optional[str]) -> Optional[BundleMembersResolver]:
        if self.model_locator is None:
            return None
        caller = PromptResourceCaller(
            user_id=user_id, is_admin=self._is_admin_user(user_id), model_file=self.model_locator.path_for_model,
        )
        return member_kinds_resolver(caller, self.prompt_resource_source_registry)

    def _model_sha256(self, value: Any) -> Optional[str]:
        if not is_model_ref(value):
            return None
        from src.features.models.repository import model_repo

        try:
            record = model_repo.get_by_id(model_id_of(value), include_providers=False, include_tags=False)
        except Exception:
            logger.debug("Model sha256 lookup failed; the Director timing keeps the form value", exc_info=True)
            return None
        sha256 = getattr(record, 'sha256', None)
        return sha256.lower() if isinstance(sha256, str) else None

    def _director_model_overlay(self, preset_template) -> Optional[Callable[[Any], Optional[Dict[str, Any]]]]:
        capabilities = self.cloud_capabilities
        if capabilities is None or preset_template.engine != CLOUD_ENGINE:
            return None
        driver = getattr(preset_template, "driver", None)

        def overlay(value: Any) -> Optional[Dict[str, Any]]:
            if not is_model_ref(value):
                return None
            return director_overlay(capabilities.spec_for(model_id_of(value), driver))

        return overlay

    @staticmethod
    def _refuse_editor_mode(request) -> None:
        mode = getattr(request, 'mode', None)
        if is_editor_key(mode) and getattr(request, '_editor_run', False) is not True:
            raise ModeIsEditorError(mode)

    async def preview_memory(self, request, user_id: str, acts_as_admin: bool = False) -> Dict[str, Any]:
        """A non-blocking request memory advisory for a request that has NOT
        started: binds the form, canonicalizes any Video/Music Director
        document, and resolves the backend exactly as `start_generation`
        does, then reports a checkpoint-based memory estimate plus
        device/budget evidence - never a fit verdict.

        This method never enqueues, never runs `generation.before_start` or
        any other hook, never loads a model, never allocates GPU memory,
        never mutates a backend or persists a generation record. It reuses
        four of `start_generation`'s seams - preset load, `bind_form`,
        Director canonicalization (`_prepare_director_form_data`, pure), and
        backend selection (the router when wired, else
        `backend_registry.select_backend_for_generation`) - so the pipeline
        built for the estimate reflects the SAME active loader set a real
        generation would build (a Wan preset's `model_loader/wan22` pipes
        gate on the normalized `video_director.needs_t2v_set`/
        `needs_i2v_set`, which only exist after normalization, not on the raw
        wire document). None of `start_generation`'s other side-effecting
        steps (model-access enforcement, origin validation, LTX geometry
        preflight, ...) run here, since a preview reports on a form, not on a
        submission about to be committed.

        A Director document that fails its own validation, or a pipeline that
        fails to build for any other reason, is NOT raised as an HTTP error
        here (unlike `start_generation`) - the active model set is simply
        reported unresolved (`coverage.active_set_resolved = False`), since a
        still-being-edited form is the common case a debounced preview sees.

        Raises:
            ValueError: unknown preset (mirrors `start_generation`).
            FormNotFoundException / FormBindingError: from `bind_form`.
            NoBackendForEngineError / NoEligibleBackendError: no backend
                available for this preset's engine / request.
        """
        self._refuse_editor_mode(request)
        request._acts_as_admin = bool(acts_as_admin)
        self._enforce_preset_access(request.preset_id, user_id)
        preset_template = self.preset_template_loader.load_preset_by_id(request.preset_id)
        if not preset_template:
            raise ValueError(f"Preset '{request.preset_id}' not found")

        engine = preset_template.engine
        mode = getattr(request, 'mode', 'txt2img')
        storage_dir = self.settings.get_file_storage_directory(user_id)
        field_overrides = None
        if self.database_preset_repository is not None:
            field_overrides = form_overrides_for(
                preset_template, mode, self.database_preset_repository.get_preset_form_overrides(request.preset_id)
            )
        bound = self._bind(
            preset_template, mode, getattr(request, 'form_name', None),
            split_kit_rows(request.form_data)[0],
            user_id, storage_dir, field_overrides,
        )

        pinned_id = self._resolve_pin(request, engine)
        router = self.router
        if router is not None:
            decision = await self._route_decision(RoutingRequest(
                engine=engine,
                preset=preset_template,
                form_data=bound.values,
                user_id=user_id,
                mode=mode,
                pinned_backend_id=pinned_id,
            ))
            backend = decision.chosen
        else:
            backend = self.backend_registry.select_backend_for_generation(engine=engine)

        try:
            prepared_form_data = _prepare_director_form_data(
                preset_template, mode, bound.values, user_id, self.settings,
                model_overlay=self._director_model_overlay(preset_template),
                bundle_members=self._bundle_members(user_id),
                model_sha256=self._model_sha256,
                prompt_pair=_request_prompt_pair(request),
            )
            built = self.pipeline_builder.build_pipeline(
                preset_id=preset_template,
                form_data=prepared_form_data,
                mode=mode,
                form_name=bound.form_name,
                user_id=user_id,
                acts_as_admin=request._acts_as_admin,
            )
            pipes = built.pipes
        except Exception:
            logger.debug(
                "preview_memory: Director preparation or pipeline build failed; "
                "active model set unresolved", exc_info=True,
            )
            pipes = None

        from src.features.models.repository import model_repo

        result = estimate_request_memory(
            pipes,
            lambda model_id: model_repo.get_by_id(model_id, include_providers=False, include_tags=False),
            bound.values,
        )

        # Resolved BEFORE budget: an active stage's own device override
        # (checked first, inside resolve_device_evidence) can force the
        # device evidence itself to "unknown" - the budget composition below
        # must see that same, already-corrected evidence, never the raw
        # backend/monitor reading.
        device = resolve_device_evidence(backend, self.gpu_monitor, pipes)
        backend_cap_gb = getattr(backend.config, "gpu_max_vram", None)
        pipe_hints = active_pipe_vram_hints(pipes) if pipes is not None else []
        budget = resolve_budget_evidence(backend_cap_gb, pipe_hints, device)

        return {
            'estimate': result.estimate.to_dict(),
            'coverage': result.coverage.to_dict(),
            'device': device.to_dict(),
            'budget': budget.to_dict(),
            'backend': {
                'id': backend.backend_id,
                'name': backend.name,
                'engine': backend.engine,
                'driver': backend.config.driver,
            },
        }

    async def start_generation(
        self,
        request,
        user_id: str,
        output_callback: Optional[Callable[[str, GenerationOutput], Any]] = None,
        grid_cell: Optional['GridCellRef'] = None,
        acts_as_admin: bool = False,
    ) -> Dict[str, Any]:
        self._refuse_editor_mode(request)
        request._acts_as_admin = bool(acts_as_admin)
        key = getattr(request, 'idempotency_key', None)
        if not isinstance(key, str) or not key:
            return await self._submit_generation(request, user_id, output_callback, grid_cell=grid_cell)

        fingerprint = _submission_fingerprint(request)
        async with self._idempotency_lock(user_id, key):
            existing = generation_repo.get_by_idempotency_key(user_id, key)
            if existing is not None:
                return self._existing_submission(existing, fingerprint)
            try:
                return await self._submit_generation(
                    request, user_id, output_callback, key, fingerprint, grid_cell=grid_cell
                )
            except DuplicateIdempotencyKey:
                return self._existing_submission(
                    generation_repo.get_by_idempotency_key(user_id, key), fingerprint
                )
            except BaseException:
                orphan = generation_repo.get_by_idempotency_key(user_id, key)
                if orphan is not None:
                    self._settle_orphan(orphan)
                raise

    @asynccontextmanager
    async def _idempotency_lock(self, user_id: str, key: str):
        slot = (user_id, key)
        lock, holders = self._idempotency_locks.get(slot) or (asyncio.Lock(), 0)
        self._idempotency_locks[slot] = (lock, holders + 1)
        try:
            async with lock:
                yield
        finally:
            lock, holders = self._idempotency_locks[slot]
            if holders <= 1:
                del self._idempotency_locks[slot]
            else:
                self._idempotency_locks[slot] = (lock, holders - 1)

    def _dispatcher_holds(self, generation) -> bool:
        dispatcher = self._queue_dispatcher
        return (
            dispatcher.position(generation.id) is not None
            or generation.id in dispatcher.queue.running_generation_ids(generation.backend_id)
        )

    def _settle_orphan(self, generation) -> None:
        if generation.status != 'pending' or self._dispatcher_holds(generation):
            return
        if self.status_tracker.get(generation.id) is not None:
            self.status_tracker.transition(generation.id, GenerationState.FAILED)
        else:
            generation_repo.update_status(
                generation.id, 'failed', {'error_message': 'Interrupted before it was queued'}
            )

    def _existing_submission(self, generation, fingerprint: str) -> Dict[str, Any]:
        if generation.idempotency_fingerprint not in (None, fingerprint):
            raise IdempotencyKeyConflict(generation.idempotency_key)
        self._settle_orphan(generation)
        record = self.status_tracker.get(generation.id)
        if record is not None:
            return {
                'generation_id': generation.id,
                'status': record.model_dump(),
                'queue_position': self._queue_dispatcher.position(generation.id),
            }
        current = generation_repo.get_by_id(generation.id) or generation
        status = GenerationStatus(
            id=current.id,
            status=current.status,
            user_id=current.user_id,
            preset_id=current.preset_id,
            progress=current.progress,
            message=current.error_message,
            created_at=dt_iso(current.created_at) or '',
            completed_at=dt_iso(current.completed_at),
        )
        return {
            'generation_id': current.id,
            'status': status.model_dump(),
            'queue_position': None,
        }

    def _resolve_pin(self, request, engine: str) -> Optional[str]:
        return self.backend_pins.resolve(
            getattr(request, 'backend', None), engine, request.preset_id, request._acts_as_admin
        )

    async def _route_decision(self, routing: RoutingRequest, reserve: bool = False):
        try:
            return await self.router.route(routing, reserve=reserve)
        except (NoEligibleBackendError, PinnedBackendUnavailableError) as exc:
            if routing.pinned_backend_id is None:
                raise
            raise self._pin_unusable(routing.pinned_backend_id, exc) from exc

    def _pin_unusable(self, pinned_id: str, exc: Exception) -> BackendPinError:
        config = self.backend_registry.backend_config_store.get_backend(pinned_id)
        name = getattr(config, 'name', None) or pinned_id
        if isinstance(exc, NoEligibleBackendError):
            entry = next((c for c in exc.decision.candidates if c.backend_id == pinned_id), None)
            reasons = '; '.join(entry.reasons) if entry is not None and entry.reasons else 'excluded'
            return BackendPinError.unusable(f"Backend '{name}' cannot run this generation: {reasons}.")
        return BackendPinError.unusable(f"Backend '{name}' is disabled or not available for this preset.")

    async def _route(
        self,
        engine: str,
        preset_template,
        form_data,
        user_id: str,
        mode: Optional[str] = None,
        pinned_backend_id: Optional[str] = None,
    ):
        if self.router is None:
            backend = self.backend_registry.select_backend_for_generation(engine=engine)
            return backend, None, None
        decision = await self._route_decision(RoutingRequest(
            engine=engine,
            preset=preset_template,
            form_data=form_data or {},
            user_id=user_id,
            mode=mode,
            pinned_backend_id=pinned_backend_id,
        ), reserve=True)
        return decision.chosen, decision, decision.summary()

    def _persist_side_records(
        self,
        request,
        generation_id: str,
        user_id: str,
        decision,
        routing_summary: Optional[Dict[str, Any]],
        generation_origins,
    ) -> None:
        if decision is not None:
            try:
                trace = decision.to_trace_dict()
                trace['chosen']['reason'] = routing_summary['reason'] if routing_summary else None
                generation_repo.update_routing_decision(generation_id, trace)
            except Exception as e:
                logger.warning(f"Failed to persist routing decision for {generation_id}: {e}")

        if generation_origins:
            from src.features.generation.source_repository import generation_source_repo
            try:
                generation_source_repo.create_for_generation(generation_id, generation_origins)
                logger.debug(
                    f"Persisted {len(generation_origins)} source link(s) for generation {generation_id}"
                )
            except Exception as e:
                logger.warning(f"Failed to persist source links for generation {generation_id}: {e}")

        if request.tag_ids:
            from src.features.tags.repository import TagRepository
            tag_repo = TagRepository()
            for tag_id in request.tag_ids:
                try:
                    tag_repo.add_tag_to_generation(generation_id, tag_id)
                except Exception as e:
                    logger.warning(f"Failed to apply auto-tag {tag_id} to generation {generation_id}: {e}")
            logger.debug(f"Applied {len(request.tag_ids)} auto-tag(s) to generation {generation_id}")

        collection_ids = getattr(request, 'collection_ids', None)
        if isinstance(collection_ids, (list, tuple)) and collection_ids:
            from src.features.collections import operations as collection_operations
            from src.features.collections.repository import CollectionRepository
            collection_repository = CollectionRepository()
            for collection_id in collection_ids:
                try:
                    collection_operations.add_members(collection_repository, collection_id, [generation_id], user_id, "history")
                except Exception as e:
                    logger.warning(
                        f"Failed to apply auto-collection {collection_id} "
                        f"to generation {generation_id}: {e}"
                    )
            logger.debug(
                f"Applied {len(collection_ids)} auto-collection(s) "
                f"to generation {generation_id}"
            )

        if request.segments:
            from src.features.generation.segment_repository import generation_segment_repo
            try:
                generation_segment_repo.create_for_generation(generation_id, request.segments)
                logger.debug(f"Persisted {len(request.segments)} segment(s) for generation {generation_id}")
            except Exception as e:
                logger.warning(f"Failed to persist segments for generation {generation_id}: {e}")

    async def _submit_generation(
        self,
        request,
        user_id: str,
        output_callback: Optional[Callable[[str, GenerationOutput], Any]] = None,
        idempotency_key: Optional[str] = None,
        idempotency_fingerprint: Optional[str] = None,
        grid_cell: Optional['GridCellRef'] = None,
    ) -> Dict[str, Any]:
        """
        Start a new generation with the given request.

        This method orchestrates the complete generation startup process:
        1. Selects appropriate backend
        2. Generates unique generation ID
        3. Creates database record
        4. Builds pipeline configuration (for local) or serializes request (for remote)
        5. Starts generation on backend with output callback
        6. Sets up status tracking and WebSocket subscriptions

        Args:
            request: Generation request with preset_id, form_data, etc.
            user_id: ID of the user making the request
            output_callback: Optional callback for generation outputs (used by controller)

        Returns:
            Dictionary containing:
            - generation_id: Unique ULID for this generation
            - status: GenerationStatus model dump
            - queue_position: 0-based queue position, or None if dispatched immediately

        Raises:
            ValueError: If no backend available or invalid preset

        Example:
            >>> result = await orchestrator.start_generation(request, 'user123')
            >>> print(result['generation_id'])
            '01ARZ3NDEKTSV4RRFFQ69G5FAV'
        """
        if output_callback is None and self.output_broadcaster is not None:
            output_callback = self.output_broadcaster.handle_output

        self._enforce_preset_access(request.preset_id, user_id)
        admitted_ref: Optional[str] = None
        reserved_backend_id: Optional[str] = None
        try:
            logger.info(f"Starting generation for user={user_id}, preset={request.preset_id}")

            # The preset declares which engine its pipes speak; that engine
            # determines which backends can execute this generation.
            preset_template = self.preset_template_loader.load_preset_by_id(request.preset_id)
            if not preset_template:
                raise ValueError(f"Preset '{request.preset_id}' not found")

            engine = preset_template.engine
            logger.info(f"Preset '{request.preset_id}' requires engine: {engine}")

            # Bind the submission against the preset's form schema BEFORE
            # anything is persisted, normalized, or queued (spec §3): resolves
            # `form_name`, strips unknown keys, applies server-owned typed
            # defaults, validates required/range/option constraints, and
            # rejects any image/video/audio/media/file value that doesn't
            # resolve inside the user's storage root. Raises FormBindingError
            # (a ValueError) / FormNotFoundException, mapped by the controller.
            mode = getattr(request, 'mode', 'txt2img')
            storage_dir = self.settings.get_file_storage_directory(user_id)
            field_overrides = None
            if self.database_preset_repository is not None:
                field_overrides = form_overrides_for(
                    preset_template, mode, self.database_preset_repository.get_preset_form_overrides(request.preset_id)
                )
            form_for_bind, loaded_kits = split_kit_rows(request.form_data)
            bound = self._bind(
                preset_template, mode, getattr(request, 'form_name', None), form_for_bind,
                user_id, storage_dir, field_overrides,
            )
            request.form_data = bound.values
            kit_expansion = await asyncio.to_thread(
                expand_kits_in_request, self.kit_expander, user_id, request, preset_template, mode, loaded_kits,
            )

            if self.content_safety is not None:
                self.content_safety.preflight(user_id)

            # Every `model:<id>` reference the bound form carries must be one
            # the requesting user may reach - except refs living under a field
            # bind_form pinned via an admin override (an admin-pinned
            # hidden/locked model default bypasses the user's own model-access
            # scope by design). Raises ModelNotFoundException/
            # ModelAccessDeniedException, mapped by the controller to the house
            # 404-not-403 pattern.
            self._enforce_model_access(bound, user_id, preset_template, mode)
            self._enforce_admin_authority(preset_template, mode, bound, user_id, request)

            # Video/Music Director documents, if present, are untrusted client
            # input: validate + canonicalize against what this preset
            # actually supports before anything is persisted or queued.
            # Raises VideoDirectorValidationError/MusicDirectorValidationError
            # (both ValueErrors) which the controller maps to a 400 - nothing
            # downstream ever sees a malformed document. Shared with
            # `preview_memory` - see `_prepare_director_form_data`'s docstring
            # for why that matters for the Wan family's active loader set.
            if isinstance(request.form_data, dict):
                request.form_data = _prepare_director_form_data(
                    preset_template, mode, request.form_data, user_id, self.settings,
                    model_overlay=self._director_model_overlay(preset_template),
                    bundle_members=self._bundle_members(user_id),
                    model_sha256=self._model_sha256,
                    prompt_pair=_request_prompt_pair(request),
                )
                request._one_shot_director = simple_mode_spec(
                    (preset_template.vars or {}).get('video_director'), mode,
                ) is not None

            # LTX two-stage upscale geometry: fail fast, before the (expensive)
            # stage-1 render, when the picked resolution/upscale combination
            # cannot possibly succeed. Raises ValueError, mapped by
            # the controller to the same 400 as any other validation_error.
            _check_ltx_two_stage_geometry(preset_template, mode, request.form_data or {})

            # `<field>__origin` sibling keys, if present, mark a media
            # field as seeded from a prior generation's output rather than a
            # bare upload - parse + validate them before anything is
            # persisted or queued, so a malformed or foreign reference never
            # reaches a `generation_sources` row. Raises ValueError (shape) /
            # InvalidGenerationSourceException (foreign/missing source,
            # 404-semantics) - both mapped by the controller.
            generation_origins = _parse_generation_origins(request.form_data or {})
            if generation_origins:
                _validate_generation_origins(generation_origins, user_id)

            pinned_id = self._resolve_pin(request, engine)
            if pinned_id is not None:
                request.backend = pinned_id

            routed_form_data = request.form_data
            backend, decision, routing_summary = await self._route(
                engine, preset_template, routed_form_data, user_id, mode, pinned_id
            )
            if getattr(decision, 'reserved', False) is True:
                reserved_backend_id = backend.backend_id

            logger.debug(f"Selected backend: {backend.name} (engine={backend.engine})")

            check_prompt_batch(request, backend)

            if engine == CLOUD_ENGINE and self.cloud_capabilities is not None:
                bound = self._bind(
                    preset_template, mode, bound.form_name, request.form_data,
                    user_id, storage_dir, field_overrides, backend=backend,
                )
                request.form_data = bound.values

            # Generate unique ID for this generation
            generation_id = generate_ulid()
            logger.debug(f"Generated generation_id: {generation_id}")

            # Execute generation.before_start hook
            form_data = request.form_data or {}
            if self.plugin_registry:
                pre_hook_form_data = form_data
                logger.debug(f"Executing {GENERATION_HOOKS.before_start} hook")
                vram_free_gb, vram_total_gb = self._read_vram_gb()
                context = HookContext(
                    hook_name=GENERATION_HOOKS.before_start,
                    plugin_id="system",
                    data={
                        "generation_id": generation_id,
                        "preset_id": request.preset_id,
                        "form_data": form_data,
                        "backend_id": backend.backend_id,
                        "user_id": user_id,
                        "vram_free_gb": vram_free_gb,
                        "vram_total_gb": vram_total_gb,
                        "vram_estimate_gb": _estimate_generation_vram_gb(form_data),
                    }
                )
                context, success = self.plugin_registry.execute_hook(
                    GENERATION_HOOKS.before_start,
                    context
                )
                # A before_start subscriber (e.g. an automation set to "wait for
                # this run to finish") may have deferred work whose completion the
                # generation should wait on before proceeding.
                await await_hook_blocking_waits(context)
                if not success:
                    logger.warning(
                        f"Some plugins failed during {GENERATION_HOOKS.before_start} hook"
                    )
                # Update form_data if modified by plugins
                form_data = context.data.get("form_data", form_data)
                hook_changed_form_data = form_data != pre_hook_form_data
                logger.debug(f"Hook execution complete (modified: {hook_changed_form_data})")

                if hook_changed_form_data:
                    # A hook can replace form_data wholesale with no guarantee it
                    # still satisfies the preset's form schema, so re-run the same
                    # bind_form boundary used at submission time before it reaches
                    # pipeline building/persistence. Raises FormBindingError /
                    # FormNotFoundException, caught by the same handlers as the
                    # original bind (routes.py maps them to 422/404).
                    logger.debug(
                        f"before_start hook modified form_data for {generation_id}; re-binding"
                    )
                    bound = self._bind(
                        preset_template, mode, bound.form_name, form_data,
                        user_id, storage_dir, field_overrides, backend=backend,
                    )
                    form_data = bound.values

                # Update request with potentially modified (and re-validated) form_data
                request.form_data = form_data

            cloud_policy = self.cloud_policy
            if cloud_policy is not None and engine == CLOUD_ENGINE:
                cloud_policy.check(preset_template, mode, bound, backend)

            resolve_generation_prompts(
                preset_template,
                mode,
                getattr(request, 'prompts', None),
                getattr(request, 'segments', None),
                request.form_data or {},
                self._bundle_members(user_id),
            )

            # Rewrite each model reference into the engine-native string the selected
            # backend expects, before anything is persisted: a ModelRefNotAvailableError /
            # ModelDigestConflictError here still surfaces as the same 4xx with no
            # orphaned 'pending' row. The record persisted below keeps the form contract
            # (`model:<id>` refs, same shape `bind_form` and the before_start hook saw) so
            # history/reuse/bundle export can replay it against any backend; only
            # `request.form_data`, applied after persistence, carries the resolved values
            # the pipeline/backend actually consume.
            resolved_form_data = resolve_form_model_refs(
                request.form_data or {}, backend, self.model_locator
            )

            if self.limit_guard is not None:
                await asyncio.to_thread(self.limit_guard.admit, AdmissionRequest(
                    point="submit",
                    user_id=user_id,
                    engine=engine,
                    backend_id=backend.backend_id,
                    preset_id=request.preset_id,
                    ref_id=generation_id,
                ))
                admitted_ref = generation_id

            # Create database record (`mode` was already resolved above, for bind_form)
            prompt_state = getattr(request, 'prompt_state', None)
            if prompt_state is None and len(getattr(request, 'prompts', None) or []) == 1:
                submitted_positive, submitted_negative = _request_prompt_pair(request)
                if submitted_positive or submitted_negative:
                    prompt_state = {'prompt': submitted_positive, 'negativePrompt': submitted_negative}

            db_generation = Generation(
                id=generation_id,
                preset_id=request.preset_id,
                preset_version=None,  # Will be set later if native backend
                form_data=request.form_data or {},
                user_id=user_id,
                status='pending',
                backend_id=backend.backend_id,
                pinned_backend_id=pinned_id,
                tab_id=getattr(request, 'tab_id', None),
                mode=mode,
                prompt_state=prompt_state,
                # The resolved form variant (`docs/presets.md` "Variants"), from the
                # bind_form boundary above - never the raw, possibly-`None` client
                # request.form_name - so reuse can restore the exact variant that
                # actually ran even when the client submitted no explicit form_name
                # and the mode's default was used.
                form_name=bound.form_name,
                source_prompt_id=getattr(request, 'source_prompt_id', None),
                idempotency_key=idempotency_key,
                idempotency_fingerprint=idempotency_fingerprint,
                grid_id=grid_cell.grid_id if grid_cell else None,
                grid_x=grid_cell.x if grid_cell else None,
                grid_y=grid_cell.y if grid_cell else None,
                axis_values=grid_cell.axis_values if grid_cell else None,
                origin=getattr(request, '_origin', None),
            )
            generation_repo.create(db_generation)
            logger.debug(f"Created database record for generation {generation_id}")

            # Only now hand the pipeline/backend path the engine-native form_data;
            # the persisted record above already captured the form-contract version.
            request.form_data = resolved_form_data

            self._persist_side_records(
                request, generation_id, user_id, decision, routing_summary, generation_origins
            )

            # Create status tracking record (creation itself is already
            # reflected in the DB row created above with status='pending';
            # transition() is reserved for state changes after this point)
            record = self.status_tracker.create(
                id=generation_id,
                preset_id=request.preset_id,
                backend_id=backend.backend_id,
                user_id=user_id,
                tab_id=getattr(request, 'tab_id', None),
                grid_id=grid_cell.grid_id if grid_cell else None,
            )
            logger.debug(f"Created status tracking for {generation_id}")

            # Enqueue rather than execute. If the backend is idle the queue
            # dispatches synchronously here, so the common single-generation
            # case behaves exactly as it did before the queue existed.
            logger.info(f"Queueing generation on {backend.name} (engine={backend.engine})")
            await self._queue_dispatcher.enqueue(QueuedGeneration(
                generation_id=generation_id,
                backend_id=backend.backend_id,
                user_id=user_id,
                tab_id=getattr(request, 'tab_id', None),
                model_key=(
                    self._resolve_model_key(bound, preset_template, mode, user_id, request)
                    if self._scheduling_policy_for(backend.backend_id).name == FAIR
                    else None
                ),
                payload={
                    'request': request,
                    'backend': backend,
                    'db_generation': db_generation,
                    'output_callback': output_callback,
                    'routing': RoutingRequest(
                        engine=engine,
                        preset=preset_template,
                        form_data=routed_form_data or {},
                        user_id=user_id,
                        mode=mode,
                        pinned_backend_id=pinned_id,
                    ),
                },
            ))
            admitted_ref = None
            self._release_reservation(reserved_backend_id)
            reserved_backend_id = None

            await self._queue_dispatcher.publish_positions()

            queue_position = self._queue_dispatcher.position(generation_id)
            logger.info(
                f"Generation {generation_id} "
                + (f"queued at position {queue_position}" if queue_position is not None
                   else f"started on {backend.name}")
            )

            submitted = {
                'generation_id': generation_id,
                'status': record.model_dump(),
                'queue_position': queue_position,
            }
            if kit_expansion.touched:
                submitted['kits'] = {
                    'used': kit_expansion.used,
                    'notices': [notice.to_dict() for notice in kit_expansion.notices],
                }
                if kit_expansion.notices:
                    self._notifier.notify_warning(
                        generation_id, user_id, " ".join(notice.message for notice in kit_expansion.notices),
                    )
            return submitted

        except BaseException as e:
            self._release_reservation(reserved_backend_id)
            if admitted_ref is not None:
                self.limit_guard.refund(admitted_ref)
            if isinstance(e, Exception):
                logger.error(f"Failed to start generation: {str(e)}", exc_info=True)
            raise

    def _release_reservation(self, backend_id: Optional[str]) -> None:
        if backend_id is not None and self.router is not None:
            self.router.release(backend_id)

    def set_queue_listener(self, listener: Callable[[str, Dict[str, Any]], Any]) -> None:
        """Register the callback that broadcasts `queue_update` messages."""
        self._queue_dispatcher.set_queue_listener(listener)

    def _expand_prompts_per_image(
        self,
        generation_id: str,
        request,  # GenerationRequest type
        prompts: Optional[List[Dict[str, str]]],
        user_id: Optional[str] = None,
    ) -> Optional[List[Dict[str, str]]]:
        """Expand the authored prompt template into one realization per image.

        Delegates to PromptExpander; see prompt_expansion.py."""
        warned = []

        def on_warning(message: str) -> None:
            if not warned:
                warned.append(True)
                self._notifier.notify_warning(generation_id, user_id, message)

        return self._prompt_expander.expand_per_image(
            generation_id, request, prompts, on_warning=on_warning,
            literal_json=self._preset_takes_literal_json(request),
        )

    def _preset_takes_literal_json(self, request) -> bool:
        loader = getattr(self, "preset_template_loader", None)
        preset_id = getattr(request, "preset_id", None)
        if loader is None or not preset_id:
            return False
        try:
            template = loader.load_preset_by_id(preset_id)
        except Exception:
            logger.debug("literal JSON prompt lookup failed for preset %s", preset_id, exc_info=True)
            return False
        preset_vars = getattr(template, "vars", None)
        return isinstance(preset_vars, dict) and preset_vars.get(LITERAL_JSON_PROMPTS_VAR) is True

    def _fixed_prompt_run(
        self,
        generation_id: str,
        request,
        mode: Optional[str],
        prompts: Optional[List[Dict[str, str]]],
    ) -> Optional[FixedPromptRun]:
        if self.fixed_prompt_repository is None or not prompts:
            return None
        fixed = self.fixed_prompt_repository.get(request.preset_id)
        if fixed is None or fixed.is_empty:
            return None
        template = self.preset_template_loader.load_preset_by_id(request.preset_id)
        if not fixed_prompt_applies(fixed, template, mode, request.form_data, prompts):
            return None
        parts = self._prompt_expander.expand_fixed(generation_id, request, fixed, len(prompts))
        return apply_fixed_prompt(prompts, parts)

    async def _start_generation(
        self,
        generation_id: str,
        request,  # GenerationRequest type
        backend,
        db_generation: Generation,
        output_callback: Optional[Callable]
    ):
        """
        Start generation on the selected backend.

        Uses PipelineBuilder to transform form data into executable pipeline
        configuration. All backends receive the same pipeline_data format,
        and a fresh OutputBridge funnels their outputs back to this
        orchestrator in order, without blocking the backend's execution
        thread.

        Args:
            generation_id: Generated ULID for this generation
            request: Original generation request
            backend: Selected backend instance
            db_generation: Database generation record
            output_callback: Callback for generation outputs
        """
        logger.debug(f"Building pipeline for generation {generation_id}")

        # Build pipeline configuration using PipelineBuilder
        # Extract request parameters - prompts is already normalized by DTO validator
        prompts = getattr(request, 'prompts', None)
        # Convert PromptPair objects to dicts if needed
        if prompts is not None:
            prompts = [{'positive': p.positive, 'negative': p.negative} if hasattr(p, 'positive') else p for p in prompts]

        batch = PromptBatch.plan(request)
        prompts = self._expand_prompts_per_image(
            generation_id, request, prompts, db_generation.user_id
        )
        if batch is not None:
            batch.settle(request, prompts)
            self._prompt_batches[generation_id] = batch

        try:
            fixed_run = self._fixed_prompt_run(generation_id, request, db_generation.mode, prompts)
        except Exception as e:
            logger.error(f"Failed to apply the fixed prompt text: {str(e)}", exc_info=True)
            failure = failure_from_exception(e, traceback.format_exc())
            await self._record_failure(generation_id, failure)
            self._queue_dispatcher.prune_finished()
            raise
        if fixed_run is not None:
            prompts = fixed_run.applied

        if self.content_safety is not None:
            matched = await asyncio.to_thread(
                self.content_safety.find_banned_prompt,
                db_generation.user_id, generation_id, prompts, request.form_data,
            )
            if matched is not None:
                failure = failure_for_code(ERROR_BANNED_PROMPT)
                await self._record_failure(generation_id, failure)
                self._queue_dispatcher.prune_finished()
                raise BannedPromptRefused(failure.message)

        self._raise_if_cancelled_before_start(generation_id)

        mode = db_generation.mode

        logger.debug(f"Building pipeline: mode={mode}, prompts_count={len(prompts) if prompts else 0}")

        try:
            built_pipeline = self.pipeline_builder.build_pipeline(
                preset_id=request.preset_id,
                form_data=request.form_data or {},
                mode=mode,
                generation_id=generation_id,
                prompts=prompts,
                form_name=getattr(request, 'form_name', None),
                user_id=db_generation.user_id,
                acts_as_admin=request._acts_as_admin,
            )
            if batch is not None:
                batch.apply_to_pipes(built_pipeline.pipes)
            logger.info(f"Pipeline built with {len(built_pipeline.pipes)} pipes")
            if fixed_run is not None:
                if self.applied_prompt_repository is not None:
                    self.applied_prompt_repository.save(generation_id, fixed_run.records())
                self._fixed_prompt_runs[generation_id] = fixed_run
            param_meta = ParamMetaStamp.plan(
                built_pipeline.preset_template, mode, getattr(request, 'form_name', None)
            )
            if param_meta is not None:
                self._param_meta[generation_id] = param_meta
        except Exception as e:
            logger.error(f"Failed to build pipeline: {str(e)}", exc_info=True)
            failure = failure_from_exception(e, traceback.format_exc())
            await self._record_failure(generation_id, failure)
            self._queue_dispatcher.prune_finished()
            raise

        # Update preset version in database if available
        if built_pipeline.preset_template:
            preset_version = getattr(built_pipeline.preset_template, 'version', None)
            if preset_version:
                logger.debug(f"Updating preset version to {preset_version}")
                generation_repo.update_preset_version(generation_id, preset_version)

        bridge = OutputBridge(
            on_output=partial(
                self._handle_generation_output,
                generation_id,
                engine=backend.engine,
                output_callback=output_callback,
            )
        )
        bridge_task = asyncio.create_task(bridge.run())
        self._bridge_tasks[generation_id] = bridge_task
        bridge_task.add_done_callback(lambda _t, gid=generation_id: self._bridge_tasks.pop(gid, None))

        # Start generation with processed pipeline data. Backends receive a
        # plain sync callable (`bridge.emit`) they can call from any thread
        # (including a background pipe-execution thread) without blocking.
        self._run_backends[generation_id] = backend
        try:
            payload = built_pipeline.to_backend_payload()
            if backend.engine == CLOUD_ENGINE and db_generation.user_id:
                payload['user_ref'] = cloud_user_ref(backend.backend_id, db_generation.user_id)
            self._raise_if_cancelled_before_start(generation_id)
            await backend.start_generation(payload, bridge.emit)
        except BaseException:
            self._run_backends.pop(generation_id, None)
            raise
        if self._cancelled_before_start(generation_id):
            await backend.cancel_generation(generation_id)
        logger.info(f"Generation {generation_id} started successfully on {backend.name}")

    def _cancelled_before_start(self, generation_id: str) -> bool:
        record = self.status_tracker.get(generation_id)
        return generation_id in self._cancel_requested or (
            record is not None and record.state == GenerationState.CANCELLED
        )

    def _raise_if_cancelled_before_start(self, generation_id: str) -> None:
        if self._cancelled_before_start(generation_id):
            self._cancel_requested.discard(generation_id)
            raise CancelledBeforeStart(generation_id)

    async def _record_failure(self, generation_id: str, failure: GenerationFailure) -> None:
        before = self.status_tracker.get(generation_id)
        already_terminal = before is not None and before.state.value in TERMINAL_STATES
        record = await self.status_tracker.transition_async(generation_id, GenerationState.FAILED, failure)
        generation = self._notify_generation_failure(generation_id, failure)
        if already_terminal or record is None or record.state != GenerationState.FAILED:
            return
        self._fire_failed_hook(generation_id, record, generation, failure)

    def _notify_generation_failure(self, generation_id: str, failure: GenerationFailure):
        generation = generation_repo.get_by_id(generation_id)
        user_id = generation.user_id if generation else None
        self._notifier.notify_failure(
            generation_id,
            user_id,
            failure,
            include_detail=self._is_admin_user(user_id),
            video=is_video_request(generation.form_data, generation.mode) if generation else False,
            grid_id=generation.grid_id if generation else None,
            preset_id=generation.preset_id if generation else None,
        )
        return generation

    def _fire_failed_hook(self, generation_id: str, record, generation, failure: GenerationFailure) -> None:
        if not self.plugin_registry:
            return
        context = HookContext(
            hook_name=GENERATION_HOOKS.failed,
            plugin_id="system",
            data={
                "generation_id": generation_id,
                "user_id": record.user_id or (generation.user_id if generation else None),
                "preset_id": record.preset_id or (getattr(generation, "preset_id", None) if generation else None),
                "error_code": failure.error_code,
                "category": failure.error_code,
                "message": failure.message,
                "failed_pipe": failure.failed_pipe_id or failure.failed_pipe_name,
            },
        )
        try:
            _, success = self.plugin_registry.execute_hook(GENERATION_HOOKS.failed, context)
            if not success:
                logger.warning(f"Some plugins failed during {GENERATION_HOOKS.failed} hook")
        except Exception:
            logger.error(f"Error executing {GENERATION_HOOKS.failed} hook for {generation_id}", exc_info=True)

    def _is_admin_user(self, user_id: Optional[str]) -> bool:
        if not user_id or self.user_repository is None:
            return False
        try:
            return GenerationPolicy.is_admin(self.user_repository.get_by_id(user_id))
        except Exception:
            logger.debug(f"Could not resolve user {user_id} for failure notification", exc_info=True)
            return False

    async def _handle_generation_output(
        self,
        generation_id: str,
        output: Optional[GenerationOutput],
        engine: str,
        output_callback: Optional[Callable]
    ):
        """
        Handle generation output from any backend (invoked by OutputBridge's
        consumer, in order).

        This method processes outputs:
        1. Checks if generation still exists
        2. Detects completion signal (output=None)
        3. Drops stale progress updates once the generation has reached a
           terminal state (e.g. progress arriving after cancellation)
        4. Updates tracked status/progress
        5. Processes output through handlers (via OutputProcessor)
        6. Notifies controller callback for WebSocket broadcast

        Args:
            generation_id: ID of the generation
            output: Generation output object (None signals completion)
            engine: Engine of the executing backend, for logging context
            output_callback: Controller callback for WebSocket broadcast
        """
        record = self.status_tracker.get(generation_id)
        if record is None:
            logger.warning(f"Received output for unknown generation {generation_id}")
            return

        # Check for completion signal
        if output is None:
            logger.info(f"Generation {generation_id} completed")
            await self._handle_generation_completion(generation_id, output_callback)
            return

        # Drop stale progress updates once the generation has already
        # reached a terminal state (e.g. progress emitted after cancel).
        if record.state.value in TERMINAL_STATES and isinstance(output, ProgressGenerationOutput):
            logger.debug(f"Dropping stale progress output for terminal generation {generation_id}")
            return

        # A cancel already transitioned the record and broadcast
        # generation_cancelled; an error surfacing afterward (e.g. a pipe's
        # SamplingCancelled unwinding through a wrapper that reports it as an
        # error) must not relabel that as a failure.
        if record.state == GenerationState.CANCELLED and isinstance(output, ErrorGenerationOutput):
            logger.debug(f"Dropping error output for already-cancelled generation {generation_id}")
            return

        logger.debug(f"Processing output for {generation_id}: {type(output).__name__}")

        prompt_batch = self._prompt_batches.get(generation_id)
        if prompt_batch is not None:
            prompt_batch.stamp(output)
        fixed_run = self._fixed_prompt_runs.get(generation_id)
        if fixed_run is not None:
            fixed_run.mask(output)
        param_meta = self._param_meta.get(generation_id)
        if param_meta is not None:
            param_meta.stamp(output)

        if output_type_registry.is_server_only(output):
            try:
                await self.output_processor.process_output(generation_id, output, record.user_id)
            except Exception as e:
                logger.error(f"Error recording server-only output {type(output).__name__}: {str(e)}", exc_info=True)
            return

        if isinstance(output, ErrorGenerationOutput):
            failure = failure_from_output(output)
            apply_failure(output, failure)
            await self._record_failure(generation_id, failure)
        else:
            effective = self.status_tracker.update_from_output(generation_id, output)
            if isinstance(output, ProgressGenerationOutput):
                if not output.bar:
                    output.progress = None
                elif effective is not None and effective > self.status_tracker._calculate_progress(output.progress):
                    output.progress = Progress(round(effective * 10000), 10000)

        gate_outcome = None
        if self.content_safety is not None and not isinstance(output, ErrorGenerationOutput):
            gate_outcome = await self.content_safety.gate_output(generation_id, record.user_id, output)
            if gate_outcome.unavailable:
                await self._fail_with_code(generation_id, output, ERROR_CHECK_UNAVAILABLE, output_callback)
                return
            tally = self._content_tally.setdefault(generation_id, {'blocked': 0, 'delivered': 0})
            tally['blocked'] += gate_outcome.blocked
            tally['delivered'] += gate_outcome.finals
            if gate_outcome.blocked and output_callback:
                await output_callback(generation_id, ContentBlockedGenerationOutput(
                    blocked_count=tally['blocked'],
                    total=tally['blocked'] + tally['delivered'],
                    pipe_id=getattr(output, 'pipe_id', None),
                    pipe_name=getattr(output, 'pipe_name', None),
                ))
            if gate_outcome.output is None:
                return
            output = gate_outcome.output

        # Process output through OutputProcessor (handles file saving, etc.)
        handler_metadata: Optional[Dict[str, Any]] = None
        try:
            handler_metadata = await self.output_processor.process_output(
                generation_id, output, record.user_id
            )
            if prompt_batch is not None and handler_metadata.get('processed'):
                prompt_batch.record_saved(output)
            if handler_metadata.get('processed'):
                logger.debug(
                    f"Processed {type(output).__name__} with {handler_metadata.get('handler', 'Unknown')}"
                )
        except Exception as e:
            logger.error(f"Error processing output through OutputProcessor: {str(e)}", exc_info=True)

        # A final (non-temporary) image/video/audio save failing (disk full,
        # permission denied, ...) is caught and swallowed inside the handler -
        # it comes back as metadata, not an exception - so it would otherwise
        # sail through to COMPLETED. Treat it exactly like a pipe-raised
        # ErrorGenerationOutput: fail the generation and replace the output
        # that reaches the client with the error, instead of the workbench
        # update for a file that was never actually written.
        if gate_outcome is not None and handler_metadata is not None:
            self.content_safety.record_saved(gate_outcome)

        save_error = self._final_save_error(output, handler_metadata)
        if save_error:
            output = ErrorGenerationOutput(
                error=save_error,
                pipe_id=getattr(output, 'pipe_id', None),
                pipe_name=getattr(output, 'pipe_name', None),
            )
            failure = failure_from_output(output)
            apply_failure(output, failure)
            await self._record_failure(generation_id, failure)

        # Notify callback if provided (this triggers WebSocket broadcast in controller)
        if output_callback:
            await output_callback(generation_id, output)

    async def _fail_with_code(
        self,
        generation_id: str,
        source: GenerationOutput,
        code: str,
        output_callback: Optional[Callable],
    ) -> None:
        failure = failure_for_code(code)
        error_output = ErrorGenerationOutput(
            error=failure.message,
            pipe_id=getattr(source, 'pipe_id', None),
            pipe_name=getattr(source, 'pipe_name', None),
        )
        apply_failure(error_output, failure)
        await self._record_failure(generation_id, failure)
        if output_callback:
            await output_callback(generation_id, error_output)

    @staticmethod
    def _final_save_error(
        output: GenerationOutput,
        handler_metadata: Optional[Dict[str, Any]],
    ) -> Optional[str]:
        """Detect a failed disk save for a non-temporary (final) output.

        Handlers (image/video/audio) catch their own save exceptions and
        report failure via `handler_metadata['processed'] = False` and/or a
        `save_error` message rather than raising - this is the one place
        that turns that metadata back into a generation failure. A gallery
        output carries no `temporary` of its own; each media item's metadata
        is checked instead.
        """
        if handler_metadata is None:
            return None
        if isinstance(output, GalleryGenerationOutput):
            for key in ('processed_images', 'processed_videos', 'processed_audios', 'processed_meshes', 'processed_vectors'):
                for item in handler_metadata.get(key) or ():
                    error = GenerationOrchestrator._item_save_error(item.get('temporary', True), item)
                    if error:
                        return error
            return None
        return GenerationOrchestrator._item_save_error(getattr(output, 'temporary', True), handler_metadata)

    @staticmethod
    def _item_save_error(temporary: Any, handler_metadata: Dict[str, Any]) -> Optional[str]:
        if temporary is not False:
            return None
        if handler_metadata.get('processed') is False:
            return (
                handler_metadata.get('error')
                or handler_metadata.get('save_error')
                or "Failed to save generation output"
            )
        return handler_metadata.get('save_error')

    async def _handle_generation_completion(
        self,
        generation_id: str,
        output_callback: Optional[Callable]
    ):
        """
        Handle generation completion (the ``None`` sentinel), then free the
        backend so the queue can dispatch whatever is waiting on it.

        The release is in a ``finally``: an after_complete hook or a broadcast
        that raises must not strand a backend slot forever, which would wedge
        every generation queued behind it.
        """
        logger.info(f"Completing generation {generation_id}")

        backend = self._run_backends.pop(generation_id, None)
        prompt_batch = self._prompt_batches.pop(generation_id, None)
        self._fixed_prompt_runs.pop(generation_id, None)
        self._param_meta.pop(generation_id, None)
        record = self.status_tracker.get(generation_id)
        if record is None:
            return

        cancel_requested = generation_id in self._cancel_requested
        self._cancel_requested.discard(generation_id)
        late_notice = backend.take_cancel_notice(generation_id) if backend is not None else None
        if late_notice and not record.cancel_notice and (record.state == GenerationState.CANCELLED or cancel_requested):
            self.status_tracker.set_cancel_notice(generation_id, late_notice)

        try:
            await self._finish_generation(generation_id, record, output_callback, prompt_batch)
        finally:
            if record.backend_id:
                await self._queue_dispatcher.release(record.backend_id, generation_id)
            self._queue_dispatcher.prune_finished()
            self._settle_profiler_census(generation_id)

    async def _split_prompt_batch(self, generation_id: str, prompt_batch: Optional[PromptBatch]) -> List[str]:
        if prompt_batch is None:
            return []
        try:
            return await asyncio.to_thread(self._prompt_batch_splitter.split, generation_id, prompt_batch)
        except Exception:
            logger.exception(f"failed splitting prompt batch {generation_id}")
            self.status_tracker.set_message(generation_id, PROMPT_BATCH_SPLIT_NOTICE)
            return []

    async def _finish_generation(
        self,
        generation_id: str,
        record,
        output_callback: Optional[Callable],
        prompt_batch: Optional[PromptBatch] = None,
    ):
        """
        Transition status (unless the generation already reached a terminal
        state such as FAILED/CANCELLED, in which case that state wins), fire
        hooks, and notify the callback.
        """
        # From dispatch, not from enqueue: a generation that waited an hour in
        # the queue took however long it actually ran, not an hour.
        duration = time.time() - (record.started_at or record.created_at)

        tally = self._content_tally.pop(generation_id, None)
        if self.content_safety is not None:
            self.content_safety.finish_generation(generation_id)
        if tally and tally['blocked'] and record.state not in (GenerationState.FAILED, GenerationState.CANCELLED):
            if tally['delivered'] == 0:
                await self._fail_with_code(
                    generation_id, GenerationOutput(), ERROR_CONTENT_BLOCKED, output_callback
                )
                record = self.status_tracker.get(generation_id) or record
            elif output_callback:
                await output_callback(generation_id, ContentBlockedGenerationOutput(
                    blocked_count=tally['blocked'],
                    total=tally['blocked'] + tally['delivered'],
                ))

        if record.state not in (GenerationState.FAILED, GenerationState.CANCELLED):
            record = await self.status_tracker.transition_async(generation_id, GenerationState.COMPLETED)
            logger.debug(f"Updated status to completed for {generation_id}")

        # Terminal for every outcome (completed/failed/cancelled all reach
        # here) -- the one place safe to unlink this generation's tracked temp
        # video sources, since every handler that needed their bytes already
        # ran.
        try:
            removed = temp_source_tracker.cleanup(generation_id)
            if removed:
                logger.debug(f"Removed {removed} temp video source(s) for {generation_id}")
        except Exception:
            logger.exception(f"failed cleaning up temp video sources for {generation_id}")

        split_ids = await self._split_prompt_batch(generation_id, prompt_batch)

        generation = generation_repo.get_by_id(generation_id)

        # Write the durable generation_stats row. Only for a run that
        # actually reached COMPLETED -- a failed/cancelled run's partial
        # duration/resources are noise, not a data point a preset's cold/warm
        # averages should absorb. Every step here is best-effort: a stats
        # write must never be able to break generation completion.
        if self.generation_stats_repository is not None and record.state == GenerationState.COMPLETED:
            try:
                from src.features.stats.operations import record_completion

                engine = None
                resource_stats: Optional[Dict[str, Any]] = None
                backend = self.backend_registry.get_backend(record.backend_id) if record.backend_id else None
                if backend is not None:
                    engine = getattr(backend, "engine", None)
                    gen_manager = getattr(backend, "generation_engine", None)
                    pop = getattr(gen_manager, "pop_resource_stats", None)
                    if callable(pop):
                        resource_stats = pop(generation_id)
                resource_stats = resource_stats or {}

                record_completion(
                    self.generation_stats_repository,
                    self._file_preset_repository_for_stats,
                    generation_id=generation_id,
                    preset_id=record.preset_id,
                    engine=engine,
                    backend_id=record.backend_id,
                    duration_ms=int(duration * 1000),
                    cold_start=resource_stats.get("cold_start"),
                    model_load_ms=resource_stats.get("model_load_ms"),
                    peak_vram_mb=resource_stats.get("peak_vram_mb"),
                    peak_ram_mb=resource_stats.get("peak_ram_mb"),
                    cpu_percent=resource_stats.get("cpu_percent"),
                )
            except Exception:
                logger.exception(f"failed recording generation_stats for {generation_id}")

        # Queue the run's final files for system tagging (best-effort, like the
        # stats write above: indexing must never break generation completion).
        if self.media_indexer is not None:
            try:
                for indexed_id in (generation_id, *split_ids):
                    self.media_indexer.on_generation_complete(indexed_id, record.state.value)
            except Exception:
                logger.exception(f"failed queueing media index for {generation_id}")

            if record.state == GenerationState.COMPLETED:
                for indexed_id in (generation_id, *split_ids):
                    self._schedule_mesh_thumbnails(indexed_id)
                    self._schedule_media_tagging(indexed_id)

        # Execute generation.after_complete hook
        if self.plugin_registry:
            logger.debug(f"Executing {GENERATION_HOOKS.after_complete} hook")

            context = HookContext(
                hook_name=GENERATION_HOOKS.after_complete,
                plugin_id="system",
                data={
                    "generation_id": generation_id,
                    "status": record.state.value,
                    "duration": duration,
                    "outputs": [],  # Could be populated from database if needed
                    "preset_id": record.preset_id,
                    "user_id": generation.user_id if generation else None
                }
            )
            context, success = self.plugin_registry.execute_hook(
                GENERATION_HOOKS.after_complete,
                context
            )
            if not success:
                logger.warning(
                    f"Some plugins failed during {GENERATION_HOOKS.after_complete} hook"
                )
            logger.debug("Hook execution complete")

        # Notify the owning user of completion/failure (best-effort). CANCELLED
        # is user-initiated and intentionally not notified.
        self._notifier.notify_completion(generation_id, record, generation, duration)

        # Notify callback about completion (with None to signal completion)
        if output_callback:
            await output_callback(generation_id, None)

    def _schedule_mesh_thumbnails(self, generation_id: str) -> None:
        """Fire-and-forget render of this generation's finished MESH files'
        thumbnails, off the completion path entirely (the mesh handler must
        not wait on a render - see `mesh_handler.py`). Reuses the media
        indexer's own `file_service`/`repository` rather than taking new
        constructor args, since it already writes through the same
        `render_and_store_mesh_thumbnail` convention the media-index mesh
        pass falls back to for anything this misses.
        """
        try:
            mesh_files = generation_repo.get_files(generation_id, file_type='MESH', is_final=True)
        except Exception:
            logger.exception(f"failed reading mesh files for {generation_id}")
            return

        pending = [f for f in mesh_files if not f.thumbnail_medium]
        if not pending:
            return

        task = asyncio.create_task(
            asyncio.to_thread(
                _render_mesh_thumbnails,
                self.media_indexer.file_service,
                self.media_indexer.repository,
                pending,
            )
        )
        self._mesh_thumbnail_tasks.add(task)
        task.add_done_callback(self._mesh_thumbnail_tasks.discard)

    def _schedule_media_tagging(self, generation_id: str) -> None:
        task = asyncio.create_task(
            asyncio.to_thread(
                _drain_media_tagging, self.media_indexer, generation_id, PASS_TAGS
            )
        )
        self._media_tag_tasks.add(task)
        task.add_done_callback(self._media_tag_tasks.discard)

    async def get_generation_status(self, generation_id: str) -> Optional[Any]:
        """
        Get the current status of a generation.

        Args:
            generation_id: ID of the generation

        Returns:
            GenerationRecord (duck-types GenerationStatus via .model_dump()) or None if not found

        Example:
            >>> status = await orchestrator.get_generation_status('01ARZ...')
            >>> print(status.status)
            'running'
        """
        return self.status_tracker.get(generation_id)

    async def cancel_generation(self, generation_id: str) -> bool:
        record = self.status_tracker.get(generation_id)
        if record is None:
            logger.warning(f"Cannot cancel unknown generation {generation_id}")
            return False

        if record.state.value in TERMINAL_STATES:
            logger.debug(
                f"Cannot cancel generation {generation_id} with status {record.state.value}"
            )
            return False

        logger.info(f"Cancelling generation {generation_id}")

        if await self._queue_dispatcher.cancel(generation_id):
            await self.status_tracker.transition_async(generation_id, GenerationState.CANCELLED)
            self._queue_dispatcher.prune_finished()
            await self._queue_dispatcher.publish_positions()
            logger.info(f"Cancelled queued generation {generation_id} before it started")
            return True

        backend = self._run_backends.get(generation_id)
        if backend is None and record.backend_id:
            backend = self.backend_registry.get_backend(record.backend_id)

        orphaned = False
        if record.state == GenerationState.RUNNING:
            self._cancel_requested.add(generation_id)
            try:
                cancelled = backend is not None and await backend.cancel_generation(generation_id)
            except Exception as e:
                logger.error(
                    f"Error cancelling {generation_id} on backend {record.backend_id}: {str(e)}",
                    exc_info=True
                )
                cancelled = False
            if cancelled:
                self._hand_over_cancel_notice(backend, generation_id)
                logger.info(f"Cancelled generation {generation_id} on backend {backend.name}")
            elif self._output_bridge_alive(generation_id) or self._backend_may_still_run(backend, generation_id):
                logger.warning(f"Backend could not cancel {generation_id}")
                return False
            else:
                logger.warning(
                    f"Generation {generation_id} has no output consumer left; marking it cancelled"
                )
                orphaned = True
                if backend is not None:
                    self._hand_over_cancel_notice(backend, generation_id)
                self._forget_run(generation_id)
        elif backend is not None:
            try:
                await backend.cancel_generation(generation_id)
            except Exception as e:
                logger.error(
                    f"Error cancelling {generation_id} on backend {record.backend_id}: {str(e)}",
                    exc_info=True
                )

        await self.status_tracker.transition_async(generation_id, GenerationState.CANCELLED)
        if orphaned and record.backend_id:
            await self._queue_dispatcher.release(record.backend_id, generation_id)
            self._settle_profiler_census(generation_id)
        self._queue_dispatcher.prune_finished()
        logger.debug(f"Updated status to cancelled for {generation_id}")

        return True

    def _hand_over_cancel_notice(self, backend: BaseBackend, generation_id: str) -> None:
        handed_notice = backend.take_cancel_notice(generation_id)
        if handed_notice:
            self.status_tracker.set_cancel_notice(generation_id, handed_notice)

    @staticmethod
    def _backend_may_still_run(backend: Optional[BaseBackend], generation_id: str) -> bool:
        if backend is None:
            return False
        try:
            return backend.may_still_run(generation_id)
        except Exception:
            logger.warning(f"Could not ask the backend whether {generation_id} still runs", exc_info=True)
            return True

    def _output_bridge_alive(self, generation_id: str) -> bool:
        task = self._bridge_tasks.get(generation_id)
        return task is not None and not task.done() and not task.get_loop().is_closed()

    def _settle_profiler_census(self, generation_id: str) -> None:
        try:
            profiler = get_profiler()
            if self._queue_dispatcher.is_idle():
                profiler.release_census(generation_id)
            else:
                profiler.skip_census(generation_id, "queue_busy")
        except Exception:
            logger.debug("[ORCHESTRATOR] profiler census settle failed for %s", generation_id, exc_info=True)

    def _forget_run(self, generation_id: str) -> None:
        self._run_backends.pop(generation_id, None)
        self._cancel_requested.discard(generation_id)
        self._prompt_batches.pop(generation_id, None)
        self._fixed_prompt_runs.pop(generation_id, None)
        self._param_meta.pop(generation_id, None)
        self._content_tally.pop(generation_id, None)

    async def clear_tab_queue(self, user_id: str, tab_id: str) -> List[str]:
        """Drop every *pending* generation belonging to a tab.

        Delegates to QueueDispatcher; see queue_dispatcher.py."""
        return await self._queue_dispatcher.clear_tab_queue(user_id, tab_id)

    def get_queue_snapshot(
        self,
        user_id: str,
        tab_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """The caller's view of the queue: their pending and running work.

        Delegates to QueueDispatcher; see queue_dispatcher.py."""
        return self._queue_dispatcher.get_queue_snapshot(user_id, tab_id)

    def get_all_queue_snapshot(self) -> Dict[str, Any]:
        return self._queue_dispatcher.get_all_queue_snapshot()

    def list_active_generations(self) -> list:
        """
        List all currently active generations.

        Returns:
            List of generation status dictionaries

        Example:
            >>> generations = orchestrator.list_active_generations()
            >>> print(len(generations))
            3
        """
        return [record.model_dump() for record in self.status_tracker.list_active()]
