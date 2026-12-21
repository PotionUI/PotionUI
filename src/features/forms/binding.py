"""
The `bind_form` server boundary.

Today the production generation path accepts `GenerationRequest.form_data` as an
almost-unvalidated `Dict[str, Any]` and hands it straight to the template
context - `required`, numeric ranges, accepted values and falsy defaults are
presentation metadata, not request invariants (the "generation bypasses the
form schema" gap).

`bind_form` is the one place that changes: given a preset's already-loaded
`PresetTemplate`, a mode, an optional form variant name, and the raw wire
`form_data`, it

  1. resolves/validates `form_name` (unknown -> `FormNotFoundException`);
  2. strips keys that don't correspond to a declared field (logged);
  3. applies the field's schema `default` for every declared key absent from
     the submission;
  4. resolves each absent field's declared `reactions:` against the bound
     values - the same `when`/`then` engine
     frontend/src/lib/form/reactions.ts applies before a browser session
     ever POSTs, so a client that omits a field gets the value a full
     browser submission would have sent, not just the field's raw static
     default. A client-sent value always wins over a reaction. See
     `_apply_reactions`;
  5. validates the result (required / numeric range / static select options /
     checkbox bool), raising `FormBindingError` with every problem found;
  6. leniently coerces numeric/boolean strings from older clients, logging
     each coercion;
  6b. runs a registered field type's own `input()` validator when one
     exists (`_INPUT_VALIDATORS`: resolution format, LoRA strength/count,
     and image/video/audio/media shape - string vs. passthrough media-ref
     dict vs. legacy base64 dict, `multi`/`max_items`/per-item `label`, plus
     each item's `accepted_types`/`max_resolution`/duration limits; see
     `src/features/fields/media_input.py`);
  7. checks that every image/video/audio/media/file field's value(s)
     (string OR `{path, relative_path, ...}` dict, single or per-multi-item)
     resolve inside the user's storage root (the audit's P0 media-ownership
     finding, generalized from `src/features/video_director/normalize.py`'s
     per-field special case) - containment only, shape validation is step 6b's;
  8. returns an immutable `BoundForm`.

Model references (`model:<id>`) are left untouched here - they still resolve
in `src/features/models/form_refs.py`, AFTER backend selection (a model ref
can only become an engine-native string once the executing backend is known;
see `docs/backends.md`). Moving that resolution earlier would need backend
selection to move earlier too, which is out of scope for this increment -
`bind_form` only validates that a `model:<id>` string keeps its prefix shape
untouched (never treated as a media path, never stripped, never coerced).
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.features.cloud.capability_rules import (
    CapabilityBinding,
    find_input,
    find_param,
    mode_task,
    params_for_task,
    validate_param_value,
    coerce_param_value,
)
from src.features.forms.exceptions import FormNotFoundException
from src.features.forms.merge_from import apply_merge_from
from src.features.fields.lora_picker import LoraPicker
from src.features.fields.resolution import Resolution
from src.features.fields.image import Image
from src.features.fields.video import Video
from src.features.fields.audio import Audio
from src.features.fields.media import Media
from src.features.fields.tags import Tags
from src.features.fields.segmented import Segmented
from src.features.fields.anchor import Anchor
from src.features.fields.color import Color
from src.features.presets.configuration import resolve_field_tag_categories
from src.features.presets.retired_modes import replacement_for
from src.features.presets.regional_prompt import OPTION_KEY as _REGIONAL_PROMPT_KEY, offers_regional_prompt
from src.pipelines.pipes._shared.regional import normalize_regional_prompt
from src.features.models.form_refs import is_model_ref, model_id_of
from src.platform.util.path_resolution import resolve_within
from src.features.presets.templates import (
    FieldTemplate,
    FormTemplate,
    ModeTemplate,
    PresetTemplate,
    default_form_name,
    find_mode,
    sorted_forms,
)

logger = logging.getLogger(__name__)

_warned_no_storage_dir_for_field: set = set()


# Registered field-type names whose value is a plain string path (see
# src/features/fields/builtin.py). `video_director`/`prompt_timeline`/`llm` carry
# their own nested media and are normalized by their own boundary
# (normalize_video_director for the former); this set is deliberately only
# the ordinary single-path fields the audit flagged.
MEDIA_FIELD_TYPES = frozenset({"image", "video", "audio", "media", "file"})
_BOOL_FIELD_TYPES = frozenset({"checkbox", "boolean"})
_NUMERIC_FIELD_TYPES = frozenset({"slider", "number", "seed", "integer", "stepper"})
_SELECT_FIELD_TYPES = frozenset({"select"})
_TEXT_FIELD_TYPES = frozenset({"string", "textbox"})

# Field types whose own registered `input()` implements validation that none
# of the generic buckets above cover (resolution format, LoRA strength
# clamping/cardinality, media shape/multi/max_items/label) - without this,
# a malformed "WIDTHxHEIGHT" string or an unbounded/out-of-range LoRA chain
# reaches the pipeline unchecked (late failure or avoidable OOM instead of a
# submission-time error). Instantiated once, statelessly: `.input()` on all
# of these needs no preset/template context - only their `.output()`
# schema-rendering path does.
#
# `image`/`video`/`audio`/`media` (each its own class - `media` is a
# distinct generic type, not a reuse of `Image` - matching
# src/features/fields/builtin.py's type->class table) run BEFORE
# `_check_media_containment` below - shape/multi/max_items/label/
# accepted_types/max_resolution/duration validation is this validator's job,
# path containment is `_check_media_containment`'s; see
# `src/features/fields/media_input.py` for the shared shape+constraint
# contract.
_INPUT_VALIDATORS = {
    "resolution": Resolution(None),
    "lora_picker": LoraPicker(None),
    "image": Image(None),
    "video": Video(None),
    "audio": Audio(None),
    "media": Media(None),
    "tags": Tags(None),
    "segmented": Segmented(None),
    "anchor": Anchor(None),
    "color": Color(None),
}


class FormBindingError(ValueError):
    """Raised with every problem found, not just the first.

    Carries both the flat, human-readable `errors` list (`"{name}: {message}"`,
    kept for backward compatibility with existing callers/`str(e)` summaries)
    and the structured `field_errors` dict (field name -> list of messages,
    WITHOUT the redundant `"{name}: "` prefix since the key already carries
    the name) so API callers can surface per-field validation results (e.g.
    HTTP 422 with inline form errors) instead of one flat string.
    """

    def __init__(
        self,
        errors: List[str],
        field_errors: Optional[Dict[str, List[str]]] = None,
        coercions: Optional[List[str]] = None,
        stripped: Optional[List[str]] = None,
    ):
        self.errors = list(errors)
        self.field_errors: Dict[str, List[str]] = (
            {k: list(v) for k, v in field_errors.items()} if field_errors else {}
        )
        self.coercions: List[str] = list(coercions) if coercions else []
        self.stripped: List[str] = list(stripped) if stripped else []
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class BoundForm:
    """The result of binding raw wire `form_data` against a preset's form schema."""

    values: Dict[str, Any]
    form_name: str
    coercions: List[str] = dc_field(default_factory=list)
    stripped: List[str] = dc_field(default_factory=list)
    # Names of fields whose value was server-injected because an admin
    # `field_overrides` entry locked (`editable: false`) or hid
    # (`visible: false`) them - the client-supplied value, if any, was
    # discarded. Callers that separately enforce model access must skip
    # verification for `model:<id>` refs living under these field
    # names: an admin-pinned hidden/locked model default bypasses the user's
    # own model-access scope by design.
    admin_pinned: List[str] = dc_field(default_factory=list)
    cloud_params: Dict[str, Any] = dc_field(default_factory=dict)
    capabilities: List[Dict[str, Any]] = dc_field(default_factory=list)


CapabilityResolver = Callable[[str, Optional[str]], Any]
ModelFilenameResolver = Callable[[str, List[str], List[Any]], Optional[str]]


def bind_form(
    preset_template: PresetTemplate,
    mode: str,
    form_name: Optional[str],
    raw_form_data: Optional[Dict[str, Any]],
    user_id: Optional[str] = None,
    *,
    storage_dir: Optional[str] = None,
    field_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    cloud_capabilities: Optional[CapabilityResolver] = None,
    model_resolver: Optional[ModelFilenameResolver] = None,
) -> BoundForm:
    """Bind `raw_form_data` against `preset_template`'s form for `mode`.

    Args:
        preset_template: The preset's already-loaded template.
        mode: Generation mode (e.g. "txt2img").
        form_name: Requested form variant name, or `None` for the default.
        raw_form_data: The wire `form_data` dict (may be `None`/empty).
        user_id: The authenticated user, for logging only - media containment
            is enforced via `storage_dir`, which the caller resolves (e.g.
            `Settings.get_file_storage_directory(user_id)`, exactly as
            `normalize_video_director`'s caller does in the orchestrator).
        storage_dir: The user's file storage root. When `None`, media
            containment cannot be checked and is skipped (logged) - callers
            that have a user should always pass this.
        field_overrides: Admin per-field overrides for this mode,
            `{field_name: {"default"?, "editable"?, "visible"?}}` - the stored
            value of `presets.form_overrides[mode]`. A field with
            `editable: false` or `visible: false` never takes the client's
            wire value: the override's `default` (falling back to the
            field's own declared `default`) is used instead, and a
            differing client-supplied value is logged at WARNING, never
            rejected with a 422. A plain `default` override (no
            `editable`/`visible: false`) only substitutes when the key is
            absent from the wire submission, exactly like the field's own
            declared default.

    Returns:
        BoundForm

    Raises:
        FormNotFoundException: unknown `form_name`, or the mode has no forms.
        FormBindingError: any validation failure (required/range/options).
    """
    preset_id = preset_template.id
    mode_data: Optional[ModeTemplate] = find_mode(preset_template, mode)
    if mode_data is None:
        raise FormNotFoundException(preset_id, mode, form_name, replacement_for(getattr(preset_template, 'vars', None), mode))

    form = _resolve_form(mode_data, preset_id, mode, form_name)

    field_index: Dict[str, FieldTemplate] = {}
    _flatten_fields(form.fields, field_index)

    raw = apply_merge_from(field_index.values(), raw_form_data or {})
    errors: List[str] = []
    field_errors: Dict[str, List[str]] = {}
    coercions: List[str] = []
    stripped: List[str] = []

    values: Dict[str, Any] = {}
    admin_pinned: List[str] = []
    # Fields eligible to have their default overridden by a matching
    # `reactions:` set_value: absent from the wire payload AND not
    # admin-pinned. A client-sent value always wins, and an admin lock/hide
    # always wins - reactions only ever fill in what the field's own static
    # `default` would otherwise have supplied.
    reaction_candidates: set = set()

    # Known keys: strip-unknown, apply-default. Reactions resolve BEFORE
    # coercion/validation/media-containment run (below), on the trigger
    # fields' bound values (wire or default), so a resolved `set_value`
    # still goes through the same numeric/option checks a client-sent value
    # would.
    for name, spec in field_index.items():
        override = (field_overrides or {}).get(name)
        locked = bool(override) and override.get("editable") is False
        hidden = bool(override) and override.get("visible") is False
        override_default = spec.default
        if override and "default" in override:
            has_default, usable = usable_override_default(spec, override["default"], preset_template)
            if has_default:
                override_default = usable

        if locked or hidden:
            if name in raw and raw[name] != override_default:
                logger.warning(
                    f"bind_form: ignoring client-supplied value for "
                    f"{'locked' if locked else 'hidden'} field '{name}' "
                    f"(preset '{preset_id}' mode '{mode}', admin override in effect)"
                )
            value = override_default
            admin_pinned.append(name)
        elif name in raw:
            value = _unwrap_model_value(raw[name], spec)
        else:
            value = override_default
            reaction_candidates.add(name)

        values[name] = value

    _apply_reactions(field_index, values, reaction_candidates, preset_id=preset_id, mode=mode)

    plan = _plan_capabilities(field_index, values, preset_template, mode, cloud_capabilities)
    cloud_params: Dict[str, Any] = {}
    hidden_fields = _hidden_field_names(form.fields, values, preset_id=preset_id, mode=mode)
    if isinstance(raw.get("video_director"), dict):
        hidden_fields |= {name for name, spec in field_index.items() if getattr(spec, "hidden_when_video_director", False)}

    for name, spec in field_index.items():
        if name in plan.unsupported:
            values[name] = None
            stripped.append(name)
            continue
        value = values[name]
        value = _resolve_template_marker(value, spec, name, preset_template, coercions)
        value = _coerce_leniently(value, spec, name, coercions)
        if model_resolver is not None and spec.type == "model":
            value = _resolve_filename_model(value, spec, name, model_resolver, coercions)
        hidden = name in hidden_fields
        validation = _reaction_validation(spec, values, preset_id=preset_id, mode=mode, field_name=name)
        required_override = _required_by_reactions(spec, values, preset_id=preset_id, mode=mode, field_name=name)
        _validate_field(
            name, value, spec, errors, field_errors, validation, hidden=hidden, required_override=required_override
        )
        if (
            not hidden
            and validation.get("mask_required")
            and _is_media_path_field(spec)
            and not raw.get(f"{name}_inpaint_mask")
        ):
            message = validation.get("message") or "paint a mask on this image"
            errors.append(f"{name}: {message}")
            field_errors.setdefault(name, []).append(message)
        if name in plan.bindings:
            value = _bind_capability_value(name, value, plan, errors, field_errors, stripped, cloud_params)
        if not hidden:
            _check_pattern(name, value, spec, errors, field_errors)
        if spec.type == "tags" and not is_model_ref(value):
            value = _bind_tags_field(name, value, spec, preset_template, errors, field_errors, values)
        else:
            value = _run_input_validator(name, value, spec, errors, field_errors)
            if _is_media_path_field(spec) and not is_model_ref(value):
                value = _check_media_containment(
                    value, storage_dir, name, errors, field_errors, configuration=spec.configuration
                )
        values[name] = value

    # Unknown keys are stripped, not silently forwarded - but never for
    # `model:<id>` refs (which key a form field but may be nested inside a
    # nested nested shape the flattened field index doesn't itself know, e.g.
    # `video_director`/composite fields carrying their own model refs), and
    # never for a handful of request-level keys that ride alongside
    # `form_data` in current submissions but are not declared preset fields.
    # `timeline`: presets/comfyui/LTX-2-3/official/modes/prompt_relay/pipeline.yml
    # reads `form.timeline` directly - an LTX Director timeline document
    # submitted the same out-of-band way `video_director` is, but with no
    # normalizer of its own yet (unlike video_director's
    # normalize_video_director()). Passing it through here at least stops
    # bind_form from silently stripping it; the missing normalizer is a
    # separate, pre-existing gap (the mode already had no backend validation
    # for this key before the templating rework either).
    # `<field>__origin`: a provenance sibling key next to a media
    # field, `{"generation_id": ..., "file_index": ...}` - the orchestrator's
    # submission path parses/validates it (`_parse_generation_origins` /
    # `_validate_generation_origins`) and persists it once the generation
    # exists (`generation_sources` table). Passed through only when its base
    # field IS a declared field - an origin key riding alongside a field the
    # preset doesn't even have would be meaningless.
    # `music_director`: the Music Director document, normalized downstream by
    # normalize_music_director() exactly like video_director's — missing from
    # this set once, which silently stripped the document and let doc-less
    # renders reach the generator ("'caption' cannot be empty", 2026-08-18).
    _PASSTHROUGH_KEYS = {"video_director", "music_director", "llm", "prompt_timeline", "timeline"}
    regional_declared = offers_regional_prompt(getattr(preset_template, "vars", None), mode)
    _ORIGIN_SUFFIX = "__origin"
    _INPAINT_MASK_SUFFIX = "_inpaint_mask"
    for key, value in raw.items():
        if key in field_index:
            continue
        if key in _PASSTHROUGH_KEYS or is_model_ref(value):
            values[key] = value
            continue
        if key == _REGIONAL_PROMPT_KEY and regional_declared:
            try:
                normalize_regional_prompt(value)
            except ValueError as exc:
                errors.append(f"{key}: {exc}")
                field_errors.setdefault(key, []).append(str(exc))
            values[key] = value
            continue
        if key.endswith(_ORIGIN_SUFFIX) and key[: -len(_ORIGIN_SUFFIX)] in field_index:
            values[key] = value
            continue
        masked = field_index.get(key[: -len(_INPAINT_MASK_SUFFIX)]) if key.endswith(_INPAINT_MASK_SUFFIX) else None
        if masked is not None and _is_media_path_field(masked):
            values[key] = _check_single_media_value(value, storage_dir, key, errors, field_errors)
            continue
        stripped.append(key)

    if stripped:
        logger.debug(
            f"bind_form: stripped {len(stripped)} unknown key(s) from form_data "
            f"for preset '{preset_id}' mode '{mode}' form '{form.name}': {stripped}"
        )

    if errors:
        raise FormBindingError(errors, field_errors, coercions, stripped)

    return BoundForm(
        values=values, form_name=form.name, coercions=coercions, stripped=stripped,
        admin_pinned=admin_pinned, cloud_params=cloud_params,
        capabilities=[
            {"field": b.field, "model_field": b.model_field, "param": b.param, "input": b.input}
            for b in plan.bindings.values()
        ],
    )


@dataclass
class _CapabilityPlan:
    bindings: Dict[str, CapabilityBinding] = dc_field(default_factory=dict)
    specs: Dict[str, Any] = dc_field(default_factory=dict)
    task: Optional[str] = None
    unsupported: set = dc_field(default_factory=set)
    option_fields: Dict[str, Dict[str, Any]] = dc_field(default_factory=dict)


def _plan_capabilities(
    field_index: Dict[str, FieldTemplate],
    values: Dict[str, Any],
    preset_template: PresetTemplate,
    mode: str,
    resolver: Optional[CapabilityResolver],
) -> _CapabilityPlan:
    plan = _CapabilityPlan()
    for name, spec in field_index.items():
        raw = spec.capability
        if not raw:
            continue
        plan.bindings[name] = CapabilityBinding(
            field=name, model_field=raw["model_field"], param=raw.get("param"), input=raw.get("input"),
        )
        if spec.type == "cloud_options":
            plan.option_fields[name] = spec.configuration or {}
    if not plan.bindings:
        return plan

    plan.task = mode_task(preset_template, mode)
    driver = getattr(preset_template, "driver", None)
    for binding in plan.bindings.values():
        if binding.model_field in plan.specs:
            continue
        chosen = values.get(binding.model_field)
        plan.specs[binding.model_field] = (
            resolver(model_id_of(chosen), driver) if resolver is not None and is_model_ref(chosen) else None
        )

    for name, binding in plan.bindings.items():
        model_spec = plan.specs.get(binding.model_field)
        if model_spec is None or name in plan.option_fields:
            continue
        if binding.param is not None and find_param(model_spec, binding.param, plan.task) is None:
            plan.unsupported.add(name)
        elif binding.input is not None and find_input(model_spec, binding.input, plan.task) is None:
            plan.unsupported.add(name)
    return plan


def _add_error(name: str, message: str, errors: List[str], field_errors: Dict[str, List[str]]) -> None:
    errors.append(f"{name}: {message}")
    field_errors.setdefault(name, []).append(message)


def _bind_capability_value(
    name: str,
    value: Any,
    plan: _CapabilityPlan,
    errors: List[str],
    field_errors: Dict[str, List[str]],
    stripped: List[str],
    cloud_params: Dict[str, Any],
) -> Any:
    binding = plan.bindings[name]
    model_spec = plan.specs.get(binding.model_field)
    if model_spec is None:
        return value
    if name in plan.option_fields:
        return _bind_cloud_options(name, value, plan, model_spec, errors, field_errors, stripped, cloud_params)
    if binding.param is None:
        return value
    param = find_param(model_spec, binding.param, plan.task)
    message = validate_param_value(param, value)
    if message is not None:
        _add_error(name, message, errors, field_errors)
    elif value is not None and value != "":
        cloud_params[binding.param] = coerce_param_value(param, value)
    return value


def _bind_cloud_options(
    name: str,
    value: Any,
    plan: _CapabilityPlan,
    model_spec: Any,
    errors: List[str],
    field_errors: Dict[str, List[str]],
    stripped: List[str],
    cloud_params: Dict[str, Any],
) -> Any:
    if value is None or value == "":
        value = {}
    if not isinstance(value, dict):
        _add_error(name, "must be an object of provider options", errors, field_errors)
        return value
    bound_elsewhere = {b.param for b in plan.bindings.values() if b.param is not None}
    include_unbound = bool(plan.option_fields[name].get("include_unbound", True))
    offered = {
        param.name: param for param in params_for_task(model_spec, plan.task)
        if param.name not in bound_elsewhere and (include_unbound or param.name.startswith("x."))
    }
    cleaned: Dict[str, Any] = {}
    for key, item in value.items():
        param = offered.get(key)
        if param is None:
            stripped.append(f"{name}.{key}")
            continue
        message = validate_param_value(param, item)
        if message is not None:
            _add_error(name, f"{key}: {message}", errors, field_errors)
        if item is not None and item != "":
            cleaned[key] = coerce_param_value(param, item)
    for key, param in offered.items():
        if param.required and key not in cleaned:
            _add_error(name, f"{key}: {param.label or key} is required by this model", errors, field_errors)
    cloud_params.update(cleaned)
    return cleaned


def _resolve_form(
    mode_data: ModeTemplate, preset_id: str, mode: str, form_name: Optional[str]
) -> FormTemplate:
    if not mode_data.forms:
        raise FormNotFoundException(preset_id, mode, form_name)

    if form_name:
        for form in mode_data.forms:
            if form.name == form_name:
                return form
        raise FormNotFoundException(preset_id, mode, form_name)

    target_name = default_form_name(mode_data)
    for form in sorted_forms(mode_data):
        if form.name == target_name:
            return form
    return sorted_forms(mode_data)[0]


def _flatten_fields(fields: Optional[List[FieldTemplate]], out: Dict[str, FieldTemplate]) -> None:
    """Depth-first walk collecting every NAMED field (leaves and named
    containers alike) into a flat name -> FieldTemplate index.

    All 52 current modes submit one flat `form_data` dict keyed by leaf field
    name regardless of tab/row/group nesting (see the audit: "2,157 [get_form]
    paths contain only one field key") - the tree only matters for rendering,
    not for the wire shape.
    """
    for f in fields or []:
        if f.name:
            out[f.name] = f
        if isinstance(f.children, list):
            _flatten_fields(f.children, out)


# The ONE reaction evaluator on the server side, mirroring
# frontend/src/lib/form/reactions.ts's `operators` table - the full closed
# 12-operator set from `OPERATORS` in src/features/presets/schema.py, kept in
# lockstep with it (see tests/features/forms/test_reaction_resolution.py's
# operator-set parity test). Every `when` dict reaching this evaluator has
# already been normalized by `ConditionSpec._resolve_sugar_operator` at
# preset-load time (src/features/presets/schema.py) - both the sugar form
# (`{field, equals: x}`) and the explicit form (`{field, operator: "equals",
# value: x}`) dump to the same `{"field", "operator", "value", ...}` shape,
# so this reads `operator`/`value` directly rather than re-detecting sugar
# keys the way the frontend (which never round-trips through model_dump)
# has to.
# JS equality helpers. Python's `==` is not a stand-in for either JS
# comparison operator the frontend's `operators` table uses: `bool` is an
# `int` subclass in Python, so bare `==` lets `False == 0` and `True == 1`
# slip through, where JS's `===`/SameValueZero treat booleans and numbers as
# distinct types with no cross-type equality (`false === 0` is `false`,
# `[0].includes(false)` is `false`). Everything else `==` already gets right
# for the value shapes forms produce: string-vs-number is already `False` in
# Python the same as JS (`"1" == 1` is `False` in both), int/float compare by
# value in both (JS has one number type, so `1 === 1.0`), and `None` only
# equals `None` the same way `null` only equals `null`/`undefined` in JS.
# Deliberately NOT attempting to mirror JS's reference equality for
# arrays/objects (`[1] === [1]` is always `false` in JS, but no preset today
# compares a list/dict-valued field with `equals`/`in` - see the audit note
# in this module's tests) - Python structural equality is used for those, a
# narrower and pragmatic divergence, not the bool/number hazard this exists
# to close.
def _js_strict_eq(a: Any, b: Any) -> bool:
    """Mirrors JS `===` for `equals`/`not_equals`. NaN falls out for free:
    Python's `float('nan') == float('nan')` is already `False`, same as JS's
    `NaN === NaN`."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    return a == b


def _js_same_value_zero_eq(a: Any, b: Any) -> bool:
    """Mirrors JS SameValueZero, which `Array.prototype.includes` (and so
    `in`/`not_in`) uses instead of `===`: identical to `_js_strict_eq` except
    NaN equals NaN (`[NaN].includes(NaN)` is `true` in JS, unlike `NaN ===
    NaN`)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return a == b


_REACTION_OPERATORS: Dict[str, Any] = {
    "equals": lambda fv, cv: _js_strict_eq(fv, cv),
    "not_equals": lambda fv, cv: not _js_strict_eq(fv, cv),
    "in": lambda fv, cv: isinstance(cv, list) and any(_js_same_value_zero_eq(fv, item) for item in cv),
    "not_in": lambda fv, cv: isinstance(cv, list) and not any(_js_same_value_zero_eq(fv, item) for item in cv),
    "greater_than": lambda fv, cv: _reaction_gt(fv, cv),
    "less_than": lambda fv, cv: _reaction_lt(fv, cv),
    "greater_than_or_equals": lambda fv, cv: _reaction_gte(fv, cv),
    "less_than_or_equals": lambda fv, cv: _reaction_lte(fv, cv),
    "contains": lambda fv, cv: _reaction_stringify(cv) in _reaction_stringify(fv),
    "not_contains": lambda fv, cv: _reaction_stringify(cv) not in _reaction_stringify(fv),
    "is_empty": lambda fv, cv=None: _reaction_is_empty(fv),
    "is_not_empty": lambda fv, cv=None: not _reaction_is_empty(fv),
}

_MAX_REACTION_ITERATIONS = 20

# `reactions.ts`'s `greater_than`/`less_than`/`*_or_equals` run
# `parseFloat(fieldValue) > parseFloat(conditionValue)` (etc.) inside a
# try/catch that `parseFloat` never actually throws into - its real failure
# mode is returning `NaN`, and every JS comparison against `NaN` is `false`,
# for `>`/`<`/`>=`/`<=` alike. This regex mirrors `parseFloat`'s "parse the
# longest valid leading numeric prefix, else NaN" behavior: leading
# whitespace, an optional sign, then either the literal token `Infinity`
# (parseFloat special-cases this exact spelling - case-sensitive, no
# `-Infinty`/`inf` alias) or digits with an optional fraction/exponent. A
# comparison against a non-numeric string, `None`, or a dict resolves to
# `None` here (this module's NaN) rather than raising - Python's bare `>`/`<`
# raise `TypeError` on `None`/str-vs-number, which would abort a generation
# instead of just leaving one reaction unmatched.
_FLOAT_PREFIX_RE = re.compile(
    r"^\s*[+-]?(?:Infinity|\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)"
)


def _reaction_parse_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        # `parseFloat([12])` is `12` in JS: a non-string argument is
        # ToString-coerced before parsing (`String([12]) === "12"`,
        # `String([1, 2]) === "1,2"` -> parseFloat gives `1`, `String([])
        # === ""` -> NaN). Reuse `contains`'s `String(x)` coercion rather
        # than a second implementation.
        value = _reaction_stringify(value)
    if not isinstance(value, str):
        # A dict (or any other non-stringifiable-here shape) ToStrings to
        # something that never matches a numeric prefix in JS either
        # (`String({}) === "[object Object]"`), so `None`/NaN is already
        # the right answer without walking that string.
        return None
    m = _FLOAT_PREFIX_RE.match(value)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _reaction_gt(fv: Any, cv: Any) -> bool:
    a, b = _reaction_parse_float(fv), _reaction_parse_float(cv)
    return a is not None and b is not None and a > b


def _reaction_lt(fv: Any, cv: Any) -> bool:
    a, b = _reaction_parse_float(fv), _reaction_parse_float(cv)
    return a is not None and b is not None and a < b


def _reaction_gte(fv: Any, cv: Any) -> bool:
    a, b = _reaction_parse_float(fv), _reaction_parse_float(cv)
    return a is not None and b is not None and a >= b


def _reaction_lte(fv: Any, cv: Any) -> bool:
    a, b = _reaction_parse_float(fv), _reaction_parse_float(cv)
    return a is not None and b is not None and a <= b


def _reaction_is_empty(value: Any) -> bool:
    """Mirrors `operators.is_empty` in reactions.ts exactly: `None`/missing is
    empty; string/list/dict emptiness is length/key-count; every other type
    (int, float, bool included) falls through to `False`. A numeric slider at
    `0` or an unchecked `False` checkbox is therefore NOT empty - the frontend
    deliberately does not use a bare `!value` truthiness check here, so there
    is no 0-or-False trap to mirror or correct."""
    if value is None:
        return True
    if isinstance(value, (str, list, dict)):
        return len(value) == 0
    return False


def _js_number_to_string(value: Any) -> str:
    """Mirror JS's `Number.prototype.toString` for the one case Python's
    `str()` gets wrong here: JS has a single numeric type, so an integral
    float stringifies without a decimal point (`String(12.0) === "12"`),
    while Python's `str(12.0) == "12.0"`. Also spells the non-finite values
    the way JS does (`"Infinity"`/`"-Infinity"`/`"NaN"` vs Python's
    `"inf"`/`"-inf"`/`"nan"`). `int` values already print identically in
    both languages and pass through `str()` unchanged.
    """
    if isinstance(value, float):
        if value != value:
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        if value.is_integer():
            return str(int(value))
    return str(value)


def _reaction_stringify(value: Any) -> str:
    """Replicate the frontend's `String(x)` coercion for `contains`/
    `not_contains` (frontend/src/lib/form/reactions.ts: `String(fieldValue)
    .includes(String(conditionValue))`) and for `parseFloat`'s non-string
    coercion. The only current preset usage is a multi-select field whose
    value is a list of option strings (e.g. `detailer: ["fix_faces",
    "fix_hands"]`) - JS's `Array.prototype.toString` comma-joins elements,
    which is a substring match, not array membership, so a list value is
    joined the same way here rather than checked with `in`.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ",".join(_reaction_stringify(v) for v in value)
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return _js_number_to_string(value)
    if isinstance(value, dict):
        # JS: `String({})` is the generic `Object.prototype.toString`
        # fallback `"[object Object]"` for any plain object, regardless of
        # its keys. No preset today feeds a dict into `contains`/
        # `not_contains`/a numeric comparison, so this is audit completeness
        # rather than an observed bug.
        return "[object Object]"
    return str(value)


def _evaluate_reaction_condition(when: Any) -> Optional[Any]:
    if not isinstance(when, dict) or "field" not in when:
        return None
    fn = _REACTION_OPERATORS.get(when.get("operator"))
    if fn is None:
        return None
    return when["field"], when.get("value"), fn


def _is_logical_condition(when: Any) -> bool:
    return isinstance(when, dict) and "logic" in when and "conditions" in when


def _condition_matches(when: Any, values: Dict[str, Any], warn: Any) -> bool:
    if isinstance(when, list):
        return all(_condition_matches(condition, values, warn) for condition in when)
    if _is_logical_condition(when):
        conditions = when["conditions"] if isinstance(when["conditions"], list) else []
        if not conditions:
            return True
        if when["logic"] == "AND":
            return all(_condition_matches(condition, values, warn) for condition in conditions)
        if when["logic"] == "OR":
            return any(_condition_matches(condition, values, warn) for condition in conditions)
        warn(f"unsupported 'when' logic {when['logic']!r}")
        return False
    resolved = _evaluate_reaction_condition(when)
    if resolved is None:
        warn(f"unsupported 'when' shape {when!r}")
        return False
    trigger_field, condition_value, fn = resolved
    try:
        return bool(fn(values.get(trigger_field), condition_value))
    except Exception as e:
        warn(f"condition raised {e!r}")
        return False


def condition_matches(when: Any, values: Dict[str, Any], *, context: str = "condition") -> bool:
    def warn(problem: str) -> None:
        logger.warning(f"{context}: skipping condition: {problem}")

    return _condition_matches(when, values, warn)


def _reaction_matches(
    when: Any, values: Dict[str, Any], *, preset_id: str, mode: str, field_name: str
) -> bool:
    def warn(problem: str) -> None:
        logger.warning(
            f"bind_form: skipping reaction condition on field '{field_name}' "
            f"(preset '{preset_id}' mode '{mode}'): {problem}"
        )

    return _condition_matches(when, values, warn)


def _apply_reactions(
    field_index: Dict[str, FieldTemplate],
    values: Dict[str, Any],
    candidates: set,
    *,
    preset_id: str,
    mode: str,
) -> None:
    """Fill in `values` for fields the wire payload omitted (`candidates`)
    whose declared `reactions:` match, mirroring DynamicForm.svelte's
    reactive reprocessing loop (frontend/src/lib/form/reactions.ts's
    `processSchemaWithReactions`, re-run to a fixed point every time
    `formData` changes - see the reactive block in DynamicForm.svelte).

    Only `set_value` affects binding. `set_required` is read separately by
    `_required_by_reactions` at validation time, so it needs no handling here
    either. `set_visibility`/`set_disabled` are
    recognized action keys but are genuine no-ops here, not an unhandled
    gap: the frontend's own `flattenFormData`/`getFormData` submit every
    field's current value regardless of visibility or disabled state (see
    DynamicForm.svelte's comment on the reactive block - "submission ...
    is unaffected"), so a real browser session never omits a hidden or
    disabled field from the wire either. `update_options`,
    `update_validation`, and `set_filter_tags` only affect presentation
    (option lists / validation copy / model-picker filtering) and never a
    bound value, so they need no handling here.

    Evaluates each pass against a frozen snapshot of `values` (Jacobi-style,
    like the frontend's snapshot-then-batch-commit reactive tick) rather
    than mutating `values` field-by-field mid-pass, so evaluation order
    inside one pass can't change the result - only a genuinely chained
    reaction (field A's reaction depends on field B, which is itself only
    resolved by a reaction) needs a second pass, which the outer loop
    provides up to `_MAX_REACTION_ITERATIONS`. No preset today chains more
    than one level deep; the cap is a defensive guard against a future
    cyclic definition, not an expected case.
    """
    fields_with_reactions = [
        (name, spec) for name, spec in field_index.items()
        if spec.reactions and name in candidates
    ]
    if not fields_with_reactions:
        return

    for _ in range(_MAX_REACTION_ITERATIONS):
        snapshot = dict(values)
        updates: Dict[str, Any] = {}
        for name, spec in fields_with_reactions:
            resolved = snapshot[name]
            for reaction in spec.reactions:
                if not isinstance(reaction, dict):
                    continue
                when = reaction.get("when")
                then = reaction.get("then") or {}
                if not _reaction_matches(when, snapshot, preset_id=preset_id, mode=mode, field_name=name):
                    continue
                if then.get("set_value") is not None:
                    resolved = then["set_value"]
            if resolved != snapshot[name]:
                updates[name] = resolved
        if not updates:
            return
        values.update(updates)

    logger.warning(
        f"bind_form: reaction resolution for preset '{preset_id}' mode '{mode}' "
        f"did not converge after {_MAX_REACTION_ITERATIONS} iterations"
    )


def form_field_index(
    preset_template: PresetTemplate, mode: str, form_name: Optional[str] = None
) -> Dict[str, FieldTemplate]:
    mode_data: Optional[ModeTemplate] = find_mode(preset_template, mode)
    if mode_data is None:
        raise FormNotFoundException(preset_template.id, mode, form_name, replacement_for(getattr(preset_template, 'vars', None), mode))
    form = _resolve_form(mode_data, preset_template.id, mode, form_name)
    index: Dict[str, FieldTemplate] = {}
    _flatten_fields(form.fields, index)
    return index


def _condition_fields(when: Any) -> set:
    if isinstance(when, list):
        return set().union(*(_condition_fields(item) for item in when)) if when else set()
    if _is_logical_condition(when):
        conditions = when["conditions"] if isinstance(when["conditions"], list) else []
        return _condition_fields(conditions)
    if isinstance(when, dict) and isinstance(when.get("field"), str):
        return {when["field"]}
    return set()


def cascade_reactions(
    field_index: Dict[str, FieldTemplate],
    values: Dict[str, Any],
    changed: set,
    *,
    preset_id: str,
    mode: str,
) -> None:
    pinned = set(changed)
    changed = set(changed)
    for _ in range(_MAX_REACTION_ITERATIONS):
        snapshot = dict(values)
        updates: Dict[str, Any] = {}
        for name, spec in field_index.items():
            if name in pinned or not spec.reactions:
                continue
            resolved = snapshot.get(name)
            for reaction in spec.reactions:
                if not isinstance(reaction, dict):
                    continue
                when = reaction.get("when")
                then = reaction.get("then") or {}
                if then.get("set_value") is None or not (_condition_fields(when) & changed):
                    continue
                if _reaction_matches(when, snapshot, preset_id=preset_id, mode=mode, field_name=name):
                    resolved = then["set_value"]
            if resolved != snapshot.get(name):
                updates[name] = resolved
        if not updates:
            return
        values.update(updates)
        changed |= set(updates)


_TEMPLATE_MARKER = re.compile(r"^\s*\{\{(.*)\}\}\s*$", re.DOTALL)
_PRESET_VAR_REFERENCE = re.compile(r"^\s*preset\.vars\.([A-Za-z_]\w*)\s*$")


def _is_plain_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_numeric_field_type(field_type: str) -> bool:
    return field_type in _NUMERIC_FIELD_TYPES


def validate_field_value(name: str, value: Any, field: FieldTemplate, errors: List[str]) -> None:
    _validate_field(name, value, field, errors, {})


def override_default_problem(field: FieldTemplate, value: Any, preset_template: Any) -> Tuple[Optional[str], Any]:
    if field.type in _NUMERIC_FIELD_TYPES and isinstance(value, str):
        marker = _TEMPLATE_MARKER.match(value)
        if marker is not None:
            reference = _PRESET_VAR_REFERENCE.match(marker.group(1))
            candidate = None
            if reference is not None:
                candidate = (getattr(preset_template, "vars", None) or {}).get(reference.group(1))
            if not _is_plain_number(candidate):
                return "the default is a template that does not resolve to a number", None
            value = candidate
    field_errors: Dict[str, List[str]] = {}
    _validate_field("default", value, field, [], field_errors)
    if field_errors:
        return field_errors["default"][0], None
    return None, value


def usable_override_default(field: FieldTemplate, value: Any, preset_template: Any) -> Tuple[bool, Any]:
    problem, usable = override_default_problem(field, value, preset_template)
    return problem is None, usable


def _model_types_of(spec: FieldTemplate) -> List[str]:
    config = spec.configuration or {}
    types = config.get("model_types")
    if isinstance(types, list) and types:
        return [str(item) for item in types]
    single = config.get("model_type")
    return [str(single)] if single else []


def _resolve_filename_model(
    value: Any, spec: FieldTemplate, path: str, resolver: ModelFilenameResolver, coercions: List[str]
) -> Any:
    if not isinstance(value, str) or not value.strip() or is_model_ref(value):
        return value
    recommendations = (spec.configuration or {}).get("recommendations")
    ref = resolver(value, _model_types_of(spec), recommendations if isinstance(recommendations, list) else [])
    if ref is None:
        return value
    coercions.append(f"{path}: {value!r} -> {ref!r} (installed model)")
    return ref


def _resolve_template_marker(
    value: Any, field: FieldTemplate, path: str, preset_template: Any, coercions: List[str]
) -> Any:
    if field.type not in _NUMERIC_FIELD_TYPES or not isinstance(value, str):
        return value
    marker = _TEMPLATE_MARKER.match(value)
    if marker is None:
        return value

    reference = _PRESET_VAR_REFERENCE.match(marker.group(1))
    if reference is not None:
        candidate = (getattr(preset_template, "vars", None) or {}).get(reference.group(1))
        if _is_plain_number(candidate):
            coercions.append(f"{path}: {value!r} -> {candidate!r} (preset var)")
            return candidate

    if _is_plain_number(field.default):
        coercions.append(f"{path}: {value!r} -> {field.default!r} (unrendered template, field default)")
        return field.default
    return value


def _coerce_leniently(
    value: Any, field: FieldTemplate, path: str, coercions: List[str]
) -> Any:
    """One deliberate leniency: numeric/boolean strings from older clients."""
    if not isinstance(value, str):
        return value

    if field.type in _NUMERIC_FIELD_TYPES:
        try:
            coerced: Any = int(value)
        except ValueError:
            try:
                coerced = float(value)
            except ValueError:
                return value
        coercions.append(f"{path}: {value!r} -> {coerced!r} (numeric string)")
        return coerced

    if field.type in _BOOL_FIELD_TYPES and value.lower() in ("true", "false"):
        coerced = value.lower() == "true"
        coercions.append(f"{path}: {value!r} -> {coerced!r} (boolean string)")
        return coerced

    return value


def _validate_field(
    name: str,
    value: Any,
    field: FieldTemplate,
    errors: List[str],
    field_errors: Dict[str, List[str]],
    validation: Optional[Dict[str, Any]] = None,
    *,
    hidden: bool = False,
    required_override: Optional[bool] = None,
) -> None:
    def _fail(message: str) -> None:
        errors.append(f"{name}: {message}")
        field_errors.setdefault(name, []).append(message)

    if is_model_ref(value):
        return  # resolved later, per-backend; not this boundary's concern

    validation = validation or {}
    declared_required = field.required if required_override is None else required_override
    required = not hidden and (declared_required or validation.get("required") is True)
    missing = validation.get("message") or "required field is missing"

    if field.type == "tags":
        if required and _tags_value_is_empty(value):
            _fail(missing)
        return

    blank_text = field.type in _TEXT_FIELD_TYPES and isinstance(value, str) and not value.strip()
    if required and (value is None or value == "" or blank_text):
        _fail(missing)
        return

    if value is None:
        return

    config = field.configuration or {}

    if field.type in _NUMERIC_FIELD_TYPES:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _fail(f"expected a number, got {type(value).__name__} ({value!r})")
        else:
            minimum = config.get("min")
            maximum = config.get("max")
            if minimum is not None and value < minimum:
                _fail(f"{value} is below the minimum {minimum}")
            if maximum is not None and value > maximum:
                _fail(f"{value} exceeds the maximum {maximum}")

    if field.type in _BOOL_FIELD_TYPES and not isinstance(value, bool):
        _fail(f"expected a boolean, got {type(value).__name__}")

    if field.type in _SELECT_FIELD_TYPES:
        static_options = config.get("options")
        # Only enforced when options are statically declared in the preset
        # (a dynamic `file`/`files`-backed select can't be checked here).
        if isinstance(static_options, list) and static_options:
            allowed = {opt.get("value") for opt in static_options if isinstance(opt, dict)}
            if allowed and value not in allowed:
                _fail(f"{value!r} is not one of the declared options")


def _unwrap_model_value(value: Any, spec: FieldTemplate) -> Any:
    if spec.type == "model" and isinstance(value, dict) and "modelPath" in value:
        path = value["modelPath"]
        return path if isinstance(path, str) else ""
    return value


def _reaction_validation(
    field: FieldTemplate, values: Dict[str, Any], *, preset_id: str, mode: str, field_name: str
) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for reaction in field.reactions or []:
        if not isinstance(reaction, dict):
            continue
        update = (reaction.get("then") or {}).get("update_validation")
        if isinstance(update, dict) and _reaction_matches(
            reaction.get("when"), values, preset_id=preset_id, mode=mode, field_name=field_name
        ):
            merged.update(update)
    return merged


def _required_by_reactions(
    field: FieldTemplate, values: Dict[str, Any], *, preset_id: str, mode: str, field_name: str
) -> Optional[bool]:
    override: Optional[bool] = None
    for reaction in field.reactions or []:
        if not isinstance(reaction, dict):
            continue
        then = reaction.get("then") or {}
        if then.get("set_required") is None:
            continue
        if _reaction_matches(reaction.get("when"), values, preset_id=preset_id, mode=mode, field_name=field_name):
            override = then["set_required"] is True
    return override


def _hidden_by_reactions(
    field: FieldTemplate, values: Dict[str, Any], *, preset_id: str, mode: str, field_name: str
) -> bool:
    hidden = field.visible is False
    for reaction in field.reactions or []:
        if not isinstance(reaction, dict):
            continue
        then = reaction.get("then") or {}
        if then.get("set_visibility") is None:
            continue
        if _reaction_matches(reaction.get("when"), values, preset_id=preset_id, mode=mode, field_name=field_name):
            hidden = then["set_visibility"] is False
    return hidden


def _hidden_field_names(
    fields: Optional[List[FieldTemplate]], values: Dict[str, Any], *, preset_id: str, mode: str
) -> set:
    hidden: set = set()

    def walk(nodes: Optional[List[FieldTemplate]], parent_hidden: bool) -> None:
        for node in nodes or []:
            label = node.name or node.label or node.type
            node_hidden = parent_hidden or _hidden_by_reactions(
                node, values, preset_id=preset_id, mode=mode, field_name=label
            )
            if node.name and node_hidden:
                hidden.add(node.name)
            if isinstance(node.children, list):
                walk(node.children, node_hidden)

    walk(fields, False)
    return hidden


def _check_pattern(
    name: str,
    value: Any,
    field: FieldTemplate,
    errors: List[str],
    field_errors: Dict[str, List[str]],
) -> None:
    if field.type not in _TEXT_FIELD_TYPES or not isinstance(value, str) or not value.strip():
        return
    message = _pattern_violation(value, field.configuration or {})
    if message:
        errors.append(f"{name}: {message}")
        field_errors.setdefault(name, []).append(message)


def _pattern_violation(value: str, config: Dict[str, Any]) -> Optional[str]:
    pattern = config.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        return None
    try:
        matched = re.search(pattern, value, re.MULTILINE)
    except re.error:
        logger.warning(f"bind_form: ignoring invalid pattern {pattern!r}")
        return None
    if matched:
        return None
    message = config.get("pattern_message")
    return message if isinstance(message, str) and message else "does not match the expected format"


def _run_input_validator(
    name: str,
    value: Any,
    field: FieldTemplate,
    errors: List[str],
    field_errors: Dict[str, List[str]],
) -> Any:
    """Run the field type's own registered `input()` validator, if any.

    A `ValueError` becomes a normal field error (accumulated like every
    other check here) instead of propagating - one malformed field must not
    abort validation of the rest of the submission. On success, the
    validator's return value wins (e.g. LoRA entries with out-of-range
    strength get clamped, not just rejected).
    """
    if is_model_ref(value):
        return value  # resolved later, per-backend; not this boundary's concern
    validator = _INPUT_VALIDATORS.get(field.type)
    if validator is None:
        return value
    try:
        return validator.input(name, value, field.configuration or {})
    except ValueError as e:
        message = str(e)
        errors.append(f"{name}: {message}")
        field_errors.setdefault(name, []).append(message)
        return value


def _tags_value_is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, dict):
        return not any(
            isinstance(tags, list) and any(isinstance(t, str) and t.strip() for t in tags)
            for tags in value.values()
        )
    return True


def _declared_tag_categories_default(preset_template: PresetTemplate, categories_raw: Any) -> Any:
    if not isinstance(categories_raw, str) or not categories_raw.startswith("@config:"):
        return None
    key = categories_raw[len("@config:"):]
    entry = (preset_template.configuration or {}).get(key)
    return entry.get("default") if isinstance(entry, dict) else None


def _bind_tags_field(
    name: str,
    value: Any,
    field: FieldTemplate,
    preset_template: PresetTemplate,
    errors: List[str],
    field_errors: Dict[str, List[str]],
    values: Dict[str, Any],
) -> str:
    config = dict(field.configuration or {})
    categories_raw = config.get("categories")
    field_allow_custom = bool(config.get("allow_custom", True))
    declared_default = _declared_tag_categories_default(preset_template, categories_raw)
    config["categories"] = resolve_field_tag_categories(
        categories_raw, preset_template.id, declared_default, field_allow_custom
    )

    validator = _INPUT_VALIDATORS["tags"]
    try:
        tags_map = validator.input(name, value, config)
    except ValueError as e:
        message = str(e)
        errors.append(f"{name}: {message}")
        field_errors.setdefault(name, []).append(message)
        tags_map = {}

    values[f"{name}_tags"] = tags_map
    return Tags.join(tags_map, config)


def _is_media_path_field(field: FieldTemplate) -> bool:
    return field.type in MEDIA_FIELD_TYPES


def _check_media_containment(
    value: Any,
    storage_dir: Optional[str],
    name: str,
    errors: List[str],
    field_errors: Dict[str, List[str]],
    configuration: Optional[Dict[str, Any]] = None,
) -> Any:
    """Reject an image/video/audio/media/file field whose value(s) don't
    resolve inside `storage_dir` after symlink resolution - containment
    ONLY. Shape validation (multi/max_items/label) is the registered field
    type's own `input()` job (`_run_input_validator`, which runs before
    this), for the types that have one (`image`/`video`/`audio`/`media` -
    see `_INPUT_VALIDATORS` above); this function doesn't duplicate it.

    Generalizes `video_director/normalize.py::_resolve_media_ref`'s
    containment check (the audit's recommended pattern) to every ordinary
    media field, not just Video Director's nested references. A missing
    `storage_dir` means the caller has no user context to check against;
    skip rather than guess (logged, not silently accepted as safe).

    A `configuration.multi: true` field carries a LIST of media items
    instead of one value - each item goes through the same per-item check
    below. A non-multi field is completely unaffected by this branch - same
    function, same return value, as before multi existed.
    """
    config = configuration or {}
    if not config.get("multi"):
        return _check_single_media_value(value, storage_dir, name, errors, field_errors)

    if not value:
        return value
    if not isinstance(value, list):
        # The registered field-type validator (Image/Video/Audio.input(),
        # via _INPUT_VALIDATORS) already rejects a non-list multi value -
        # this is defense in depth only, so containment doesn't try to
        # iterate a non-list value and crash.
        message = "expected a list of media items for a multi-item field"
        errors.append(f"{name}: {message}")
        field_errors.setdefault(name, []).append(message)
        return value

    return [_check_single_media_value(item, storage_dir, name, errors, field_errors) for item in value]


def _check_single_media_value(
    value: Any,
    storage_dir: Optional[str],
    name: str,
    errors: List[str],
    field_errors: Dict[str, List[str]],
) -> Any:
    if isinstance(value, dict):
        return _check_media_ref_dict(value, storage_dir, name, errors, field_errors)
    if not isinstance(value, str) or not value:
        return value
    if storage_dir is None:
        if name not in _warned_no_storage_dir_for_field:
            logger.warning(f"bind_form: no storage_dir available to check media containment for '{name}'")
            _warned_no_storage_dir_for_field.add(name)
        return value

    storage_path = Path(storage_dir).resolve()
    if resolve_within(storage_path, value) is None:
        message = f"media path {value!r} escapes the user's storage directory"
        errors.append(f"{name}: {message}")
        field_errors.setdefault(name, []).append(message)
        return value

    # Validate-only, exactly like `_check_media_ref_dict`. Returning the
    # resolved path instead would persist an absolute path into
    # `generations.form_data`, which history reuse replays - pinning the
    # storage root of the day - and would silently DOUBLE-PREFIX the upload
    # convention ('storage/uploads/...' is CWD-relative and already carries
    # the prefix; joined onto the root it lands inside the root twice over
    # and still passes the check above). `media_loader._resolve_media_path`
    # resolves both relative conventions and leaves absolutes alone, so rows
    # that already carry a rewritten path keep replaying.
    return value


def _check_media_ref_dict(
    value: Dict[str, Any],
    storage_dir: Optional[str],
    name: str,
    errors: List[str],
    field_errors: Dict[str, List[str]],
) -> Any:
    """Containment-check a `{path, relative_path, ...}` media reference.

    Validate-only: the dict is returned unmodified because downstream
    consumers (`video_director/normalize._resolve_media_ref`, the media
    pipes) re-resolve these keys themselves against the storage root -
    rewriting here would change the wire shape they key off. Every present
    path key must stay inside `storage_dir`; `_resolve_media_ref`'s lenient
    first-contained-key-wins order is a resolution strategy, not a
    validation one - a traversal in either key rejects the whole value.
    """
    raws = [r for r in (value.get("path"), value.get("relative_path")) if isinstance(r, str) and r]
    if not raws:
        return value
    if storage_dir is None:
        if name not in _warned_no_storage_dir_for_field:
            logger.warning(f"bind_form: no storage_dir available to check media containment for '{name}'")
            _warned_no_storage_dir_for_field.add(name)
        return value

    storage_path = Path(storage_dir).resolve()
    for raw in raws:
        if resolve_within(storage_path, raw) is None:
            message = f"media path {raw!r} escapes the user's storage directory"
            errors.append(f"{name}: {message}")
            field_errors.setdefault(name, []).append(message)
            return value
    return value
