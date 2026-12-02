"""
Canonical plugin manifest schema (pydantic v2).

This is the single source of truth for the shape of a plugin `manifest.yml`.
`src/platform/plugins/loader.py` validates raw manifest data against
`PluginManifestSchema` and converts the result into the downstream-facing
`PluginManifest` dataclass.

Only one format is accepted for `hooks` and `dependencies` - there is no
backward-compat fallback for legacy shapes.
"""

import re
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator


class PluginCategory(str, Enum):
    BACKENDS = "backends"
    SOURCES = "sources"
    STEPS = "steps"
    TOOLS = "tools"
    SECURITY = "security"
    MONITORING = "monitoring"
    DEVELOPER = "developer"
    OTHER = "other"


class BackendHookSpec(BaseModel):
    """A single backend hook registration: `hooks.backend[]`."""

    model_config = ConfigDict(extra="forbid")

    hook: str
    handler: str
    # True marks a hook whose handler code must exist and run on a Remote
    # Native worker during pipeline execution (e.g. a `prompt.transform` that
    # runs inside the processed pipeline), as opposed to a hook that only runs
    # core-side before dispatch. Defaults to False - most hooks are core-only.
    # Read by `compute_remote_plugin_bundle_fingerprint`
    # (`src/pipelines/remote_fingerprint.py`) to decide whether a hook-only
    # plugin is remote-relevant.
    remote: bool = False


class FrontendHookSpec(BaseModel):
    """A single frontend hook registration: `hooks.frontend[]`."""

    model_config = ConfigDict(extra="forbid")

    hook: str
    component: Optional[str] = None
    handler: Optional[str] = None
    position: Optional[str] = None
    order: int = 0


class HooksSpec(BaseModel):
    """Canonical `hooks:` section - `backend`/`frontend` arrays only."""

    model_config = ConfigDict(extra="forbid")

    backend: List[BackendHookSpec] = Field(default_factory=list)
    frontend: List[FrontendHookSpec] = Field(default_factory=list)


class DependenciesSpec(BaseModel):
    """Canonical `dependencies:` section - `python`/`binaries` lists only."""

    model_config = ConfigDict(extra="forbid")

    python: List[str] = Field(default_factory=list)
    binaries: List[str] = Field(default_factory=list)


class PipeSpec(BaseModel):
    """A pipe registration: `pipes[]`."""

    model_config = ConfigDict(extra="allow")

    path: str
    register_as: Optional[str] = None


class ApiSpec(BaseModel):
    """The `api:` section - path to the plugin's FastAPI router module."""

    model_config = ConfigDict(extra="allow")

    module: str


class PresetsRootSpec(BaseModel):
    """A plugin-contributed preset root: `presets[]`.

    `path` is a directory (relative to the plugin dir) scanned recursively for
    `preset.yml` files, exactly like the core `presets/` tree. Presets keep the
    identity declared in their own `preset.yml` (`id:`), so a preset moved from
    core into a plugin keeps its ULID and stays selectable by existing
    generations.
    """

    model_config = ConfigDict(extra="forbid")

    path: str


class RecipeStepSpec(BaseModel):
    """A plugin-provided recipe step kind: `recipe_steps[]`.

    `backend` is a `"module.path:ClassName"` reference to a
    `src.plugin_api.recipes.StepExecutor` implementation, loaded the same way
    a `requirement_checkers[].backend` is. `kind` is the recipe step `kind:`
    this executor runs (e.g. `"collections.ensure"`) - it must not collide
    with a core kind (see
    `src.features.recipes.schema.RECOGNIZED_STEP_KINDS`) or one already
    registered by another plugin.
    """

    model_config = ConfigDict(extra="forbid")

    kind: str
    backend: str


class SamplingOptionSpec(BaseModel):
    """One knob a plugin sampler or schedule reads out of its options dict:
    `samplers[].options[]` / `schedules[].options[]`.

    Pure metadata - it drives the catalog and the `sampler`/`schedule` form
    field types; the value itself reaches the handler through
    `sampler_options` / `schedule_options` unchanged.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    type: str = "float"
    default: Optional[Any] = None
    description: str = ""
    min_value: Optional[float] = None
    max_value: Optional[float] = None


class SamplerSpec(BaseModel):
    """A plugin-provided step algorithm: `samplers[]`.

    `handler` is a `"module.path:func"` reference to a callable with the
    uniform sampler signature (`src.plugin_api.sampling`, whose docstring
    carries the contract), loaded the same way a `hooks:` handler is. `key` is
    the name a preset's `sampler` field selects - it must not collide with a
    core algorithm or one another plugin already registered. `stochastic`
    marks an algorithm whose per-step noise draw needs the request's seeded
    generator; leave it False for a deterministic one. `families` restricts
    the algorithm to specific model families (`ModelSpec.family`); the default
    `["*"]` offers it everywhere.
    """

    model_config = ConfigDict(extra="forbid")

    key: str
    handler: str
    label: str
    stochastic: bool = False
    families: List[str] = Field(default_factory=lambda: ["*"])
    options: List[SamplingOptionSpec] = Field(default_factory=list)
    description: str = ""


class ScheduleSpec(BaseModel):
    """A plugin-provided sigma schedule: `schedules[]`.

    `handler` is a `"module.path:func"` reference to a
    `build(ctx: ScheduleContext) -> Tensor` callable (see
    `src.plugin_api.sampling`), loaded like a `samplers[].handler`.
    `owns_steps` marks a schedule whose own length dictates the step count, so
    the denoise truncation is skipped for it (core's `manual` list is the one
    example). `requires_image_seq_len` makes `build_sigmas` reject the
    schedule when the caller has no packed token count to give it.
    """

    model_config = ConfigDict(extra="forbid")

    key: str
    handler: str
    label: str
    families: List[str] = Field(default_factory=lambda: ["*"])
    options: List[SamplingOptionSpec] = Field(default_factory=list)
    description: str = ""
    owns_steps: bool = False
    requires_image_seq_len: bool = False


class ModelClassifierSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1)
    handler: str = Field(min_length=1)
    label: str = Field(min_length=1)
    version: int = Field(ge=1)
    formats: List[str] = Field(min_length=1)
    priority: int = 0

    @field_validator("handler")
    @classmethod
    def _dotted_handler(cls, value: str) -> str:
        module, _, function = value.rpartition(".")
        if not module or not function:
            raise ValueError("handler must be 'module.function', for example 'classifiers.classify_hidream'")
        return value

    @field_validator("formats")
    @classmethod
    def _known_formats(cls, value: List[str]) -> List[str]:
        unknown = sorted(set(value) - {"safetensors", "gguf"})
        if unknown:
            raise ValueError(f"unknown model file format(s): {', '.join(unknown)}")
        return value


class RecipesRootSpec(BaseModel):
    """A plugin-contributed recipe root: `recipes[]`.

    `path` is a directory (relative to the plugin dir) scanned for
    `*.yml` recipe files, exactly like the core `content/recipes/` tree.
    Recipes keep the identity declared in their own `id:`, so a recipe moved
    from core into a plugin keeps referring to the same recipe runs.
    """

    model_config = ConfigDict(extra="forbid")

    path: str


class PluginRelativePathSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str

    @field_validator("path")
    @classmethod
    def _contained_relative_path(cls, value: str) -> str:
        normalized = value.replace("\\", "/")
        if not normalized or normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
            raise ValueError("must be a relative path inside the plugin directory")
        if ".." in normalized.split("/"):
            raise ValueError("must not contain '..' segments")
        return value


class ModelLayoutsRootSpec(PluginRelativePathSpec):
    pass


class FiltersRootSpec(PluginRelativePathSpec):
    pass


class EffectsRootSpec(PluginRelativePathSpec):
    pass

class LLMProfilesRootSpec(PluginRelativePathSpec):
    pass


class FilterOpParamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1)
    type: Literal["int", "float"] = "int"
    min: float
    max: float
    default: float = 0
    unit: Optional[str] = None

    @model_validator(mode="after")
    def _validate_range(self) -> "FilterOpParamSpec":
        if self.max < self.min:
            raise ValueError("max must be >= min")
        if not self.min <= self.default <= self.max:
            raise ValueError("default must be within min..max")
        return self


class FilterOpSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9-]+\.[a-z][a-z0-9_]*$")
    label: str = Field(min_length=1)
    kind: Literal["colour", "spatial"]
    params: List[FilterOpParamSpec] = Field(default_factory=list)
    python: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_][A-Za-z0-9_./-]*\.py:[A-Za-z_][A-Za-z0-9_]*$")

    @field_validator("params")
    @classmethod
    def _unique_params(cls, value: List[FilterOpParamSpec]) -> List[FilterOpParamSpec]:
        ids = [param.id for param in value]
        if len(ids) != len(set(ids)):
            raise ValueError("param ids must be unique")
        return value

    @field_validator("python")
    @classmethod
    def _contained_python_path(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and ".." in value.split(":", 1)[0].split("/"):
            raise ValueError("must not contain '..' segments")
        return value


class PresetModeContributionSpec(BaseModel):
    """A plugin-contributed MODE targeting an existing preset: `preset_modes[]`
    - distinct from `presets[]`, which contributes whole new presets.

    `modes_root` is a directory (relative to the plugin dir) shaped exactly
    like a preset root's own layout minus `preset.yml`: it must contain a
    `modes/<name>/` subtree (`pipeline.yml` + `form.yml`(`/variants`)), and
    every mode dir found there is contributed to `target` - there is no
    separate per-mode enable list. `target` names the preset by its `id:`;
    a target that isn't installed/enabled is not an error (see
    `docs/presets.md` "Plugin-contributed modes").
    """

    model_config = ConfigDict(extra="forbid")

    target: str
    modes_root: str


class PresetExtensionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str
    modes: List[str]
    file: str

    @field_validator("target")
    @classmethod
    def _non_empty_target(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must name a preset id")
        return value

    @field_validator("modes")
    @classmethod
    def _named_modes(cls, value: List[str]) -> List[str]:
        if not value:
            raise ValueError("must name at least one mode")
        if any(not isinstance(mode, str) or not mode.strip() for mode in value):
            raise ValueError("mode names must be non-empty strings")
        if len(set(value)) != len(value):
            raise ValueError("names a mode more than once")
        return value

    @field_validator("file")
    @classmethod
    def _contained_file(cls, value: str) -> str:
        normalized = value.replace("\\", "/")
        if not value or normalized.startswith("/") or ":" in value or ".." in normalized.split("/"):
            raise ValueError("must be a relative path inside the plugin, without '..'")
        return value


class AdminTabSpec(BaseModel):
    """A plugin-contributed tab on its own Admin -> Plugins detail panel:
    `admin_tabs[]`.

    Delivered through the same `hooks.frontend` pipeline as any other
    frontend hook (`hook_name = "admin.plugin.tabs"`, `position = id`) - see
    `src/features/plugins/operations/scan.py`. `require_role` gates the tab
    the same way `SidebarItemSpec.require_role` gates a sidebar entry.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    component: str
    order: int = 100
    require_role: Optional[str] = None


class PageSpec(BaseModel):
    """A page registration: `pages[]`."""

    model_config = ConfigDict(extra="allow")

    route: str
    component: str
    label: str
    icon: Optional[str] = None


class ToolTabSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    label: str
    component: str
    icon: Optional[str] = None
    accepts: List[Literal["image", "video", "audio"]] = Field(default_factory=list)
    handles: List[str] = Field(default_factory=list)

    @field_validator("component")
    @classmethod
    def _component_stays_in_dist(cls, value: str) -> str:
        parts = value.split("/")
        if not value or "\\" in value or value.startswith("/") or ":" in value or ".." in parts:
            raise ValueError("component must be a relative path inside frontend/dist")
        return value


class SidebarItemSpec(BaseModel):
    """A sidebar entry: `sidebar[]`."""

    model_config = ConfigDict(extra="allow")

    label: str
    route: str
    icon: Optional[str] = None
    order: int = 100
    require_role: Optional[str] = None


class QuickActionSpec(BaseModel):
    """A quick action button: `quick_actions[]`."""

    model_config = ConfigDict(extra="allow")

    id: str
    label: str
    endpoint: str
    method: str = "POST"
    icon: Optional[str] = None
    confirm: Optional[str] = None
    require_role: Optional[str] = None


class SidebarWidgetSpec(BaseModel):
    """A sidebar widget: `sidebar_widgets[]`."""

    model_config = ConfigDict(extra="allow")

    id: str
    component: str
    position: str = "bottom"
    order: int = 100
    label: Optional[str] = None
    require_role: Optional[str] = None
    role_setting: Optional[str] = None


class SettingSpec(BaseModel):
    """A plugin setting definition: `settings[]`. Shape varies by `type`."""

    model_config = ConfigDict(extra="allow")

    name: str
    type: str
    label: Optional[str] = None
    description: Optional[str] = None
    required: bool = False
    default: Optional[Any] = None
    is_secret: bool = False
    group: Optional[str] = None
    widget: Optional[Literal["chips", "range", "live_select"]] = None
    help: Optional[str] = None
    unit: Optional[str] = None
    step: Optional[float] = None
    suggestions: List[str] = Field(default_factory=list)
    live_options: Optional[str] = None
    test_connection: Optional[str] = None

    @model_validator(mode="after")
    def _check_widget(self) -> "SettingSpec":
        extra = self.model_extra or {}

        def numeric(key: str) -> bool:
            value = extra.get(key)
            return isinstance(value, (int, float)) and not isinstance(value, bool)

        if self.widget == "chips" and self.type != "string":
            raise ValueError(f"setting '{self.name}': widget 'chips' needs type 'string'")
        if self.widget == "range" and (self.type != "number" or not numeric("min") or not numeric("max")):
            raise ValueError(f"setting '{self.name}': widget 'range' needs type 'number' with numeric min and max")
        if self.widget == "live_select" and (self.type != "string" or not self.live_options):
            raise ValueError(f"setting '{self.name}': widget 'live_select' needs type 'string' and live_options")
        if self.test_connection and not self.is_secret:
            raise ValueError(f"setting '{self.name}': test_connection belongs on the secret setting")
        return self


# ---------------------------------------------------------------------------
# Inert sections - validated now, consumed by later phases (A3/A4/A5).
# ---------------------------------------------------------------------------

class FieldTypeSpec(BaseModel):
    """A plugin-provided form field type: `field_types[]` (used by A3/A4)."""

    model_config = ConfigDict(extra="forbid")

    type: str
    schema_class: Optional[str] = None
    options_handler: Optional[str] = None
    component: Optional[str] = None
    axis_editor: Optional[str] = None
    # Opts this type's values into the Inspirations allowlist snapshot
    # (default-deny: see FieldTypeDefinition.shareable). A plugin field type
    # carrying a file path/upload/user-storage reference must leave this False.
    shareable: bool = False


class ModelMetadataFieldEntry(BaseModel):
    """A plugin-provided model attribute definition: `model_metadata_fields[]`.

    Pure data - upserted directly into `model_attribute_definitions` (source =
    this plugin's id) by `PluginRegistry._register_plugin_model_metadata_fields`,
    no `schema_class`/`options_handler` code loading (unlike `FieldTypeSpec`).
    """

    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    field_type: str
    model_types: List[str] = Field(default_factory=list)
    config: Dict[str, Any] = Field(default_factory=dict)
    default_value: Optional[Any] = None
    description: Optional[str] = None
    per_user: bool = False
    admin_only: bool = False


class RequirementCheckerSpec(BaseModel):
    """A plugin-provided preset requirement checker: `requirement_checkers[]`.

    `backend` is a `"module.path:ClassName"` reference to a
    `src.plugin_api.presets.RequirementChecker` subclass, loaded the same way
    a `field_types[].schema_class` is. `type` is the `requirements:` entry
    `type:` name this checker evaluates (e.g. `"comfyui_node"`) - it must not
    collide with a core type (`binary`, `python_package`, `model`,
    `vram_min_gb`, `platform`) or one already registered by another plugin.
    """

    model_config = ConfigDict(extra="forbid")

    type: str
    backend: str


class LLMProviderSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    label: str
    backend: str
    default_base_url: Optional[str] = None


SETUP_STEP_KINDS = (
    "plugin.settings",
    "backend.added",
    "cloud.models_enabled",
    "presets.installed",
    "presets.assigned",
    "check",
)
DRIVER_SETUP_STEP_KINDS = ("backend.added", "cloud.models_enabled")


class SetupStepSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal[SETUP_STEP_KINDS]
    label: Optional[str] = None
    description: Optional[str] = None
    driver: Optional[str] = None
    check: Optional[str] = None

    @model_validator(mode="after")
    def _kind_parameters(self) -> "SetupStepSpec":
        if self.kind in DRIVER_SETUP_STEP_KINDS and not self.driver:
            raise ValueError(f"setup step '{self.kind}' needs a 'driver'")
        if self.kind == "check" and not (self.check and self.label):
            raise ValueError("setup step 'check' needs a 'check' reference and a 'label'")
        return self


class PromptImporterSpec(BaseModel):
    """A plugin-provided prompt import source: `prompt_importers[]`.

    `component` is the plugin frontend asset that renders the import modal;
    `backend` is a `"module.path:ClassName"` reference to a
    `src.plugin_api.prompts.PromptImporter` subclass, loaded the same way a
    `field_types[].schema_class` is.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    component: str
    backend: str


class PromptResourceSourceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    field_type: str
    label: str
    badge: str
    members: str


class PhrasebookOpSpec(BaseModel):
    """A plugin-provided phrasebook batch tool: `phrasebook_ops[]`.

    `backend` is a `"module.path:ClassName"` reference to a
    `src.plugin_api.phrasebook.PhrasebookBatchOperation` subclass, loaded the
    same way a `prompt_importers[].backend` is; `component` is the optional
    plugin frontend asset that collects the operation's parameters.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    backend: str
    component: Optional[str] = None


MEDIA_TOOL_KINDS = ("image", "video", "audio")
MEDIA_TOOL_SCOPES = ("library", "history", "field")
MEDIA_TOOL_SCOPE_VALUES = (*MEDIA_TOOL_SCOPES, "editor")
EDITOR_KINDS = ("image", "video", "audio")
MEDIA_TOOL_PARAM_TYPES = ("integer", "float", "select", "checkbox", "color", "string", "anchor")


class MediaToolParamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    type: Literal[MEDIA_TOOL_PARAM_TYPES]
    label: Optional[str] = None
    default: Any = None
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    unit: Optional[str] = None
    options: List[Union[Dict[str, Any], str, int, float]] = Field(default_factory=list)
    allow_transparent: bool = False
    when: Optional[Union[Dict[str, Any], List[Any]]] = None
    description: Optional[str] = None

    @model_validator(mode="after")
    def _select_needs_options(self) -> "MediaToolParamSpec":
        if self.type == "select" and not self.options:
            raise ValueError(f"select param '{self.name}' needs options")
        for option in self.options:
            if isinstance(option, dict) and "value" not in option:
                raise ValueError(f"param '{self.name}' option {option!r} needs a 'value'")
        if self.min is not None and self.max is not None and self.max < self.min:
            raise ValueError(f"param '{self.name}' max must be >= min")
        return self

    @model_serializer(mode="wrap")
    def _only_declared_keys(self, handler):
        data = handler(self)
        declared = self.model_fields_set | {"name", "type"}
        return {key: value for key, value in data.items() if key in declared}


class MediaToolRequires(BaseModel):
    model_config = ConfigDict(extra="forbid")

    has_audio: Optional[bool] = None
    has_alpha: Optional[bool] = None
    min_duration: Optional[float] = Field(default=None, ge=0)

    @model_serializer(mode="wrap")
    def _only_declared_keys(self, handler):
        data = handler(self)
        return {key: value for key, value in data.items() if value is not None}


class MediaToolSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min: Optional[int] = Field(default=None, ge=1)
    max: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "MediaToolSelection":
        if self.min is not None and self.max is not None and self.max < self.min:
            raise ValueError("selection max must be >= min")
        return self

    @model_serializer(mode="wrap")
    def _only_declared_keys(self, handler):
        data = handler(self)
        return {key: value for key, value in data.items() if value is not None}


class EditorTaskFallbackSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(min_length=1)
    prompt: str = Field(min_length=1)


class EditorTaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9-]+\.[a-z0-9][a-z0-9_-]*$")
    label: str = Field(min_length=1)
    icon: str = "extension"
    editors: List[Literal["image", "video", "audio"]] = Field(default_factory=lambda: ["image"], min_length=1)
    region: Literal["required", "optional", "none"] = "optional"
    prompt: Literal["required", "optional", "none"] = "required"
    produces: Literal["patch", "replace", "matte"] = "patch"
    tool: Optional[str] = Field(default=None, min_length=1)
    step_kind: Optional[str] = Field(default=None, min_length=1)
    fallback: Optional[EditorTaskFallbackSpec] = None
    grow: float = Field(default=0.0, ge=0.0, le=0.5)
    feather: float = Field(default=1.0, ge=0.0, le=8.0)
    matte: bool = False
    internal: bool = False
    grows: bool = False

def _dist_relative_path(value: Optional[str]) -> Optional[str]:
    if value is None:
        return value
    parts = value.split("/")
    if not value or "\\" in value or value.startswith("/") or ":" in value or ".." in parts:
        raise ValueError("must be a relative path inside frontend/dist")
    return value

EDITOR_ENTRY_ID = r"^[a-z0-9-]+\.[a-z0-9][a-z0-9_-]*$"

class EditorStepSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=EDITOR_ENTRY_ID)
    editor: Literal[EDITOR_KINDS]
    module: str
    label: str = Field(min_length=1)
    icon: str = "extension"
    lane: Optional[str] = Field(default=None, min_length=1)

    @field_validator("module")
    @classmethod
    def _module_stays_in_dist(cls, value: str) -> str:
        return _dist_relative_path(value)

class EditorToolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str = Field(pattern=EDITOR_ENTRY_ID)
    editor: Literal[EDITOR_KINDS]
    group: str = Field(min_length=1)
    label: str = Field(min_length=1)
    icon: str = "extension"
    order: Optional[int] = None
    keys: Optional[str] = Field(default=None, min_length=1)
    options: Optional[str] = None
    bar: Optional[str] = None
    schema_file: Optional[str] = Field(default=None, alias="schema")
    overlay: Optional[str] = Field(default=None, min_length=1)
    task: Optional[str] = Field(default=None, min_length=1)
    ai: bool = False

    @field_validator("options", "bar", "schema_file")
    @classmethod
    def _component_stays_in_dist(cls, value: Optional[str]) -> Optional[str]:
        return _dist_relative_path(value)

    @field_validator("schema_file")
    @classmethod
    def _schema_is_a_json_file(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value.endswith(".json"):
            raise ValueError("schema must be a .json file inside frontend/dist")
        return value

class EditorMenuSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=EDITOR_ENTRY_ID)
    editor: Literal[EDITOR_KINDS]
    menu: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    group: str = Field(default="plugins", min_length=1)
    order: Optional[int] = None
    label: str = Field(min_length=1)
    icon: str = "extension"
    keys: Optional[str] = Field(default=None, min_length=1)
    menu_label: Optional[str] = Field(default=None, min_length=1)
    module: str

    @field_validator("module")
    @classmethod
    def _module_stays_in_dist(cls, value: str) -> str:
        return _dist_relative_path(value)

class EditorGroupSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=EDITOR_ENTRY_ID)
    editor: Literal[EDITOR_KINDS]
    label: str = Field(min_length=1)
    order: int = 500

class EditorOverlaySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=EDITOR_ENTRY_ID)
    editor: Literal[EDITOR_KINDS]
    component: str
    cursor: Optional[Literal["crosshair", "brush", "default"]] = None
    produces: Optional[Literal["selection"]] = None

    @field_validator("component")
    @classmethod
    def _component_stays_in_dist(cls, value: str) -> str:
        return _dist_relative_path(value)


class MediaToolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9-]+\.[a-z0-9][a-z0-9_-]*$")
    label: str = Field(min_length=1)
    description: str = ""
    icon: str = "extension"
    accepts: List[Literal[MEDIA_TOOL_KINDS]] = Field(min_length=1)
    produces: Literal["same", "image", "video", "audio"] = "same"
    cardinality: Literal["one_to_one", "one_to_many", "many_to_one"] = "one_to_one"
    params: List[MediaToolParamSpec] = Field(default_factory=list)
    requires: MediaToolRequires = Field(default_factory=MediaToolRequires)
    selection: Optional[MediaToolSelection] = None
    scopes: List[Literal[MEDIA_TOOL_SCOPE_VALUES]] = Field(default_factory=lambda: list(MEDIA_TOOL_SCOPES), min_length=1)
    preview: bool = False
    python: Optional[str] = Field(
        default=None, pattern=r"^[A-Za-z0-9_][A-Za-z0-9_/-]*\.py:[A-Za-z_][A-Za-z0-9_]*$"
    )
    component: Optional[str] = Field(default=None, min_length=1)

    @field_validator("params")
    @classmethod
    def _unique_params(cls, value: List[MediaToolParamSpec]) -> List[MediaToolParamSpec]:
        names = [param.name for param in value]
        if len(names) != len(set(names)):
            raise ValueError("param names must be unique")
        return value

    @field_validator("python")
    @classmethod
    def _contained_python_path(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and ".." in value.split(":", 1)[0].split("/"):
            raise ValueError("must not contain '..' segments")
        return value

    @model_validator(mode="after")
    def _has_an_implementation(self) -> "MediaToolSpec":
        if not self.python and not self.component:
            raise ValueError("a media tool needs 'python', 'component', or both")
        if self.preview and not self.python:
            raise ValueError("'preview' needs a 'python' implementation")
        return self


class DocEntry(BaseModel):
    """A plugin-provided documentation page: `docs[]` (used by the docs feature)."""

    model_config = ConfigDict(extra="forbid")

    title: str
    path: str
    audience: str = "user"
    order: int = 100
    category: Optional[str] = None
    category_order: Optional[int] = None


class RendererSpec(BaseModel):
    """A plugin-provided renderer: `renderers[]` (used by A5)."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    key: str
    component: str


class ProvidedHookSpec(BaseModel):
    """A plugin-provided hook point with structured docs: `provides_hooks[]` object form."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    payload: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    mutable: List[str] = Field(default_factory=list)
    use_when: List[str] = Field(default_factory=list)
    example: str = ""


class ContributionSpec(BaseModel):
    """A plugin-provided UI extension slot contribution: `contributions[]` (used by A5)."""

    model_config = ConfigDict(extra="forbid")

    slot: str
    component: str
    label: Optional[str] = None
    icon: Optional[str] = None
    route: Optional[str] = None
    order: int = 100
    require_role: Optional[str] = None
    frame: Literal["shell", "bare"] = "shell"


class ChatModeSpec(BaseModel):
    """A plugin-provided chat mode: `chat_modes[]`.

    Exactly one of `system_prompt` (inline text) or `system_prompt_file`
    (plugin-relative path) must be provided. The prompt may contain the
    ``{{TOOL_HINTS}}`` placeholder.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str = ""
    icon: Optional[str] = None
    system_prompt: Optional[str] = None
    system_prompt_file: Optional[str] = None
    tools: List[str] = Field(default_factory=list)
    default_route_prefixes: List[str] = Field(default_factory=list)
    resource_namespaces: Optional[List[str]] = None
    context_contributor: Optional[str] = None  # "module.function" handler ref
    llm_options: Dict[str, Any] = Field(default_factory=dict)
    structured_reply: bool = True
    admin_only: bool = False

    @model_validator(mode="after")
    def _validate_prompt_source(self) -> "ChatModeSpec":
        if self.system_prompt is not None and self.system_prompt_file is not None:
            raise ValueError("system_prompt and system_prompt_file are mutually exclusive")
        if self.system_prompt is None and self.system_prompt_file is None:
            raise ValueError("one of system_prompt or system_prompt_file is required")
        return self


class ChatToolSpec(BaseModel):
    """A plugin-provided LLM chat tool: `tools[]`."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    tool_class: str = Field(alias="class")  # "module.path:ClassName"
    modes: Optional[List[str]] = None  # omitted/None = global tool
    mcp: Optional[bool] = None


class ResourceProviderSpec(BaseModel):
    """A plugin-provided @resource provider: `resources[]`."""

    model_config = ConfigDict(extra="forbid")

    namespace: str
    provider: str  # "module.path:ClassName"
    modes: Optional[List[str]] = None  # omitted/None = visible in all modes


class AutomationNodeSpec(BaseModel):
    """A plugin-provided automation node type: `automation_nodes[]`."""

    model_config = ConfigDict(extra="forbid")

    key: str
    kind: str  # "trigger" | "condition" | "action"
    title: str
    description: str = ""
    icon: str = ""
    category: str = "general"
    config_schema: List[Dict[str, Any]] = Field(default_factory=list)
    # Mirrors `NodeTypeSpec.outputs` - the data contract this node hands
    # downstream, one dict per field: {key, type?, label?, description?, example?}.
    # `extra="forbid"` above means a plugin cannot declare these unless they are
    # named here.
    outputs: List[Dict[str, Any]] = Field(default_factory=list)
    # Mirrors `NodeTypeSpec.dynamic_outputs` - set when the payload shape isn't
    # statically knowable (a custom trigger firing arbitrary data).
    dynamic_outputs: bool = False
    handler: Optional[str] = None  # "module.function" - execute() for condition/action nodes
    start_handler: Optional[str] = None  # "module.function" - start() for custom trigger nodes
    stop_handler: Optional[str] = None  # "module.function" - stop() for custom trigger nodes
    # Mirrors `NodeTypeSpec.dynamic_ports_config_key` (src/platform/plugins/automation_nodes.py) -
    # lets a plugin-provided condition/action derive its output ports from its
    # own config at edit/run time (switch-style nodes), same as `condition.switch`.
    dynamic_ports_config_key: Optional[str] = None


class AutomationTemplateSpec(BaseModel):
    """A plugin-provided immutable automation template: `automation_templates[]`."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    title: str = Field(min_length=1)
    path: str = Field(min_length=1)
    description: str = ""
    category: str = "general"
    icon: str = "bolt"
    tags: List[str] = Field(default_factory=list)


class OrganizeFactSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*\.[a-z0-9][a-z0-9_.-]*$")
    label: str = Field(min_length=1)
    subjects: List[Literal["generation", "upload", "model"]] = Field(min_length=1)
    kind: Literal["model_ref", "enum", "size", "number", "text", "tag_list", "bool", "attribute"]
    operators: List[str] = Field(default_factory=list)
    handler: str = Field(min_length=1)
    sql_handler: Optional[str] = None
    options_handler: Optional[str] = None
    options: List[Dict[str, Any]] = Field(default_factory=list)
    picker: Dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    triggers: List[Literal["item_created", "tags_changed", "metadata_changed"]] = Field(default_factory=lambda: ["item_created"])
    component: Optional[str] = None


class OrganizeActionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*\.[a-z0-9][a-z0-9_.-]*$")
    label: str = Field(min_length=1)
    subjects: List[Literal["generation", "upload", "model"]] = Field(min_length=1)
    handler: str = Field(min_length=1)
    undo_handler: Optional[str] = None
    config_schema: List[Dict[str, Any]] = Field(default_factory=list)
    requires_admin: bool = False
    description: str = ""
    component: Optional[str] = None
    scope: Literal["user", "instance"] = "user"
    notes: List[str] = Field(default_factory=list)
    needs: List[Literal["digest"]] = Field(default_factory=list)
    done_label: str = ""
    paced: bool = False


class LimitKindSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*\.[a-z0-9][a-z0-9_.-]*$")
    label: str = Field(min_length=1)
    short_label: str = ""
    description: str = ""
    value_type: Literal["bytes", "count", "usd"]
    unit: Optional[str] = None
    format: Optional[Literal["bytes", "count", "percent"]] = None
    window: Literal["none", "day", "month"] = "none"
    enforce_at: List[Literal["submit", "upload"]] = Field(min_length=1)
    ledger: bool = False
    measure_handler: Optional[str] = None
    applies_handler: Optional[str] = None
    incoming_handler: Optional[str] = None
    refusal_message: str = ""
    refusal_code: Optional[str] = Field(default=None, pattern=r"^[a-z0-9_.-]+$")
    admin_only_values: Optional[bool] = None
    warn_at: float = Field(default=0.8, gt=0, le=1)
    icon: str = ""


class ModelTypeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    folder: str = Field(min_length=1)
    purpose: str = ""
    aliases: List[str] = Field(default_factory=list)
    extensions: List[str] = Field(default_factory=list)
    layout: Literal["file", "directory"] = "file"
    header_classified: bool = False
    assignable: bool = True


class PluginManifestSchema(BaseModel):
    """
    Canonical plugin manifest schema.

    Validated with `model_validate()` against the raw YAML dict loaded from
    `manifest.yml`. Unknown top-level keys are rejected (`extra="forbid"`).
    """

    model_config = ConfigDict(extra="forbid")

    # Required
    id: str
    name: str
    version: str
    description: str
    author: str
    type: Literal["frontend-only", "backend-only", "full-stack"]

    # Optional metadata
    category: PluginCategory = PluginCategory.OTHER
    capabilities: List[str] = Field(default_factory=list)
    default_enabled: bool = False
    homepage: Optional[str] = None
    repository: Optional[str] = None
    license: Optional[str] = None
    tags: List[str] = Field(default_factory=list)

    # Hooks / dependencies (canonical formats only)
    hooks: HooksSpec = Field(default_factory=HooksSpec)
    dependencies: DependenciesSpec = Field(default_factory=DependenciesSpec)

    # Backend components
    pipes: List[PipeSpec] = Field(default_factory=list)
    api: Optional[ApiSpec] = None

    # Preset roots this plugin contributes, scanned like the core presets/ tree
    presets: List[PresetsRootSpec] = Field(default_factory=list)
    # Modes this plugin contributes to OTHER (already-installed) presets - see
    # PresetModeContributionSpec.
    preset_modes: List[PresetModeContributionSpec] = Field(default_factory=list)
    preset_extensions: List[PresetExtensionSpec] = Field(default_factory=list)
    # Recipe roots this plugin contributes, scanned like the core
    # content/recipes/ tree - see RecipesRootSpec.
    recipes: List[RecipesRootSpec] = Field(default_factory=list)
    model_layouts: List[ModelLayoutsRootSpec] = Field(default_factory=list)
    llm_profiles: List[LLMProfilesRootSpec] = Field(default_factory=list)
    filters: List[FiltersRootSpec] = Field(default_factory=list)
    effects: List[EffectsRootSpec] = Field(default_factory=list)
    filter_ops: List[FilterOpSpec] = Field(default_factory=list)
    # Recipe step kinds this plugin contributes - see RecipeStepSpec.
    recipe_steps: List[RecipeStepSpec] = Field(default_factory=list)
    # Step algorithms and sigma schedules this plugin contributes to the native
    # sampling core - see SamplerSpec / ScheduleSpec.
    samplers: List[SamplerSpec] = Field(default_factory=list)
    schedules: List[ScheduleSpec] = Field(default_factory=list)
    model_classifiers: List[ModelClassifierSpec] = Field(default_factory=list)
    model_types: List[ModelTypeSpec] = Field(default_factory=list)

    # Frontend components
    frontend: Optional[str] = None  # Path to a frontend entry point, if any
    pages: List[PageSpec] = Field(default_factory=list)
    sidebar: List[SidebarItemSpec] = Field(default_factory=list)
    # Tabs this plugin contributes to its own Admin -> Plugins detail panel,
    # alongside the core Overview/Settings tabs - see AdminTabSpec.
    admin_tabs: List[AdminTabSpec] = Field(default_factory=list)
    tool_tabs: List[ToolTabSpec] = Field(default_factory=list)
    quick_actions: List[QuickActionSpec] = Field(default_factory=list)
    sidebar_widgets: List[SidebarWidgetSpec] = Field(default_factory=list)
    settings: List[SettingSpec] = Field(default_factory=list)

    # Inert sections used by later phases
    field_types: List[FieldTypeSpec] = Field(default_factory=list)
    model_metadata_fields: List[ModelMetadataFieldEntry] = Field(default_factory=list)
    renderers: List[RendererSpec] = Field(default_factory=list)
    contributions: List[ContributionSpec] = Field(default_factory=list)
    provides_hooks: List[Union[str, ProvidedHookSpec]] = Field(default_factory=list)

    # Documentation pages this plugin contributes to the in-app Documentation feature
    docs: List[DocEntry] = Field(default_factory=list)

    # LLM chat extensions
    chat_modes: List[ChatModeSpec] = Field(default_factory=list)
    tools: List[ChatToolSpec] = Field(default_factory=list)
    resources: List[ResourceProviderSpec] = Field(default_factory=list)
    llm_providers: List[LLMProviderSpec] = Field(default_factory=list)

    # Automation module node types
    automation_nodes: List[AutomationNodeSpec] = Field(default_factory=list)
    automation_templates: List[AutomationTemplateSpec] = Field(default_factory=list)
    organize_facts: List[OrganizeFactSpec] = Field(default_factory=list)
    organize_actions: List[OrganizeActionSpec] = Field(default_factory=list)
    limit_kinds: List[LimitKindSpec] = Field(default_factory=list)

    # Prompt library import sources
    prompt_importers: List[PromptImporterSpec] = Field(default_factory=list)

    prompt_resource_sources: List[PromptResourceSourceSpec] = Field(default_factory=list)

    # Phrasebook batch tools
    phrasebook_ops: List[PhrasebookOpSpec] = Field(default_factory=list)

    media_tools: List[MediaToolSpec] = Field(default_factory=list)

    editor_tasks: List[EditorTaskSpec] = Field(default_factory=list)
    editor_steps: List[EditorStepSpec] = Field(default_factory=list)
    editor_tools: List[EditorToolSpec] = Field(default_factory=list)
    editor_groups: List[EditorGroupSpec] = Field(default_factory=list)
    editor_menu: List[EditorMenuSpec] = Field(default_factory=list)
    editor_overlays: List[EditorOverlaySpec] = Field(default_factory=list)

    # Preset requirement checkers (see docs/presets.md "Requirements")
    requirement_checkers: List[RequirementCheckerSpec] = Field(default_factory=list)

    setup: List[SetupStepSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _filter_ops_belong_to_this_plugin(self) -> "PluginManifestSchema":
        seen = set()
        for op in self.filter_ops:
            if not op.id.startswith(f"{self.id}."):
                raise ValueError(f"filter_ops id '{op.id}' must start with '{self.id}.'")
            if op.id in seen:
                raise ValueError(f"filter_ops id '{op.id}' is declared twice")
            seen.add(op.id)
        return self

    @model_validator(mode="after")
    def _tool_tab_ids_are_unique(self) -> "PluginManifestSchema":
        seen = set()
        for tab in self.tool_tabs:
            if tab.id in seen:
                raise ValueError(f"tool_tabs id '{tab.id}' is declared twice")
            seen.add(tab.id)
        return self

    @model_validator(mode="after")
    def _editor_tasks_belong_to_this_plugin(self) -> "PluginManifestSchema":
        seen = set()
        for task in self.editor_tasks:
            if not task.id.startswith(f"{self.id}."):
                raise ValueError(f"editor_tasks id '{task.id}' must start with '{self.id}.'")
            if task.id in seen:
                raise ValueError(f"editor_tasks id '{task.id}' is declared twice")
            seen.add(task.id)
        return self

    @model_validator(mode="after")
    def _editor_entries_belong_to_this_plugin(self) -> "PluginManifestSchema":
        for section in ("editor_steps", "editor_tools", "editor_groups", "editor_overlays", "editor_menu"):
            seen = set()
            for entry in getattr(self, section):
                if not entry.id.startswith(f"{self.id}."):
                    raise ValueError(f"{section} id '{entry.id}' must start with '{self.id}.'")
                key = (entry.editor, entry.id)
                if key in seen:
                    raise ValueError(f"{section} id '{entry.id}' is declared twice for the {entry.editor} editor")
                seen.add(key)
        return self

    @model_validator(mode="after")
    def _media_tools_belong_to_this_plugin(self) -> "PluginManifestSchema":
        seen = set()
        for tool in self.media_tools:
            if not tool.id.startswith(f"{self.id}."):
                raise ValueError(f"media_tools id '{tool.id}' must start with '{self.id}.'")
            if tool.id in seen:
                raise ValueError(f"media_tools id '{tool.id}' is declared twice")
            seen.add(tool.id)
        return self
