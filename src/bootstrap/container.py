"""Application composition root.

`build_container()` constructs the process singletons in explicit dependency
order and returns them on a typed `AppContainer`. Construction is ordered:
a singleton may only depend on ones built above it.

Boundaries that were duplicated or wired in two phases are built by typed
builders in `src.bootstrap.composition` — a frozen `<Feature>Deps` in, a frozen
`<Feature>Components` out — and handed to `AppContainer` explicitly. The rest is
still matched from this function's locals by name.

Three constructs need care when editing:

- `generation_orchestrator.router` is assigned after construction. This one is a
  real cycle, not an ordering artefact: `build_model_index_collaborators` takes a
  closure over the orchestrator's queue, and the orchestrator's router reads the
  model index. One of the two edges has to close late.
- `preset_template_loader.on_presets_changed` is assigned after construction, for
  the same reason: the prerender queue reads the loader it notifies.
- `BackendRegistry` receives a factory closure rather than an instance: a
  `GenerationEngine` is created per backend, not once per process.

Routers and the controllers bound to them are assembled in `src.bootstrap.app`.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, TYPE_CHECKING

import src.platform.plugins.runtime_registries as _rr

from src.features.generation.engine import GenerationEngine
from src.features.generation.finished_feed import FinishedFeed
from src.features.generation.finished_repository import FinishedGenerationRepository
from src.features.generation.history_facade import GenerationHistoryFacade
from src.features.mcp.push import McpPushSwitch
from src.platform.templating import TemplateProcessor
from src.platform.runtime.gpu import GpuMonitor
from src.platform.observability.system_probe import SystemMonitor
from src.platform.runtime.memory_advisor import MemoryAdvisor
from src.platform.runtime.model_lifecycle.lifecycle import ModelLifecycle
from src.features.models.locator import ModelLocator
from src.features.models.roots import ModelRootsManager
from src.platform.filesystem.model_roots import ModelRootResolver, RootProbe, ensure_home_bindings
from src.platform.filesystem.model_types import ModelTypeRegistry, model_type_registry as _shared_model_type_registry
from src.platform.filesystem.model_roots_repository import ModelRootRepository
from src.pipelines.catalog import PipeCatalog
from src.pipelines.installer import PipeInstaller
from src.features.pipes import PipeInstallRunner
from src.features.presets import PresetTemplateLoader, PresetProcessor
from src.platform.settings.settings import Settings
from src.features.backends.backend_registry import BackendRegistry
from src.features.generation.backend_pin import BackendPinPolicy
from src.platform.plugins import PluginRegistry
from src.platform.plugins.router_mounter import PluginRouterMounter
from src.features.generation.hooks import OUTPUT_TYPE_HOOKS
from src.platform.security import (
    AuthConfig,
    PasswordHasher,
    TokenCodec,
    Auth,
    ClaimTokenStore,
    LoginHandoffStore,
)
from src.features.setup import InstanceClaimRepository
from src.features.recipes.runner import RecipeRunner
from src.features.recipes.catalog import RecipeCatalog
from src.features.model_layouts.catalog import ModelLayoutCatalog
from src.features.recipes.preset_links import RecipePresetLinks
from src.features.recipes.slot_variants import RecipeSlotVariants
from src.features.recipes.mode_plans import ModePlanner
from src.features.recipes.removal import ModeFileRemoval
from src.features.recipes.targets import InstallTargets
from src.features.models.availability_repository import model_availability_repo
from src.features.models.form_refs import resolve_installed_model_filename
from src.features.phrasebook.preview_generator import PhrasebookPreviewGenerator
from src.features.chat import ChatRuntime, ResponseProcessor
from src.features.downloads import DownloadQueue, DownloadRepository
from src.platform.plugins.field_types import FieldTypeRegistry, field_type_registry as _shared_field_type_registry
from src.platform.plugins.prompt_importers import (
    PromptImporterRegistry,
    prompt_importer_registry as _shared_prompt_importer_registry,
)
from src.platform.plugins.prompt_resource_sources import PromptResourceSourceRegistry
from src.features.prompt.resource_sources import prompt_resource_sources
from src.platform.plugins.phrasebook_ops import (
    PhrasebookOperationRegistry,
    phrasebook_operation_registry as _shared_phrasebook_operation_registry,
)
from src.platform.plugins.requirement_checkers import (
    RequirementCheckerRegistry,
    requirement_checker_registry as _shared_requirement_checker_registry,
)
from src.platform.plugins.recipe_steps import (
    RecipeStepKindRegistry,
    recipe_step_kind_registry as _shared_recipe_step_kind_registry,
)
from src.platform.plugins.llm_providers import llm_provider_registry as _shared_llm_provider_registry
from src.platform.plugins.organize import (
    OrganizeRegistry,
    organize_registry as _shared_organize_registry,
)
from src.platform.plugins.limit_kinds import (
    LimitKindRegistry,
    limit_kind_registry as _shared_limit_kind_registry,
)
from src.platform.media_tools import MediaToolRegistry
from src.platform.media_tools.effects.runtime import EffectRuntime, LifecycleGpuPolicy
from src.platform.media_tools.ops import register_core_tools as register_core_media_tools
from src.features.fields.builtin import register_builtin_fields
from src.features.presets.requirements.builtin import register_builtin_requirement_checkers
from src.features.presets.requirements.evaluator import RequirementsCache
from src.features.models.attributes.repository import AttributeDefinitionRepository
from src.features.models.attributes.user_repository import UserModelAttributeRepository
from src.features.models.attributes.editor import ModelAttributeDefinitionsEditor
from src.features.models.attributes.seeding import ensure_builtin_attribute_definitions
from src.features.models import ModelIndexCollaborators, build_model_index_collaborators
from src.features.presets.collaborators import PresetCollaborators
from src.features.presets.name_resolver import PresetNameResolver
from src.features.system_monitor import SystemMonitorCoordinator

from src.features.fields.field_factory import FieldFactory
from src.platform.filesystem import FileStore
from src.features.generation.orchestrator import GenerationOrchestrator
from src.features.generation.scheduling import SchedulingPolicy
from src.features.generation.routing.registry import build_routing_rules
from src.features.generation.routing.router import GenerationRouter
from src.features.generation.output_processor import OutputProcessor
from src.features.generation.pipeline_builder import PipelineBuilder
from src.features.generation.status_tracker import GenerationStatusTracker
from src.platform.settings.repository import SettingRepository
from src.features.llm.repository import LLMRepository
from src.features.plugins.repository import PluginRepository
from src.features.plugins import operations as plugin_operations
from src.features.plugins.operations import refresh_known_plugin_hooks
from src.features.users.repository import UserRepository
from src.features.phrasebook.repository import (
    PhrasebookCategoryRepository,
    PhrasebookValueRepository,
)
from src.features.chat.repository import ChatRepository
from src.features.generation.repository import GenerationRepository
from src.features.generation.model_repository import GenerationModelRepository
from src.features.generation.parameter_repository import GenerationParameterRepository
from src.features.generation.run_report_repository import GenerationRunReportRepository
from src.platform.database.migration_runner import MigrationRunner
from src.features.generation.run_report_recorder import RunReportRecorder
from src.features.generation.output_broadcaster import GenerationOutputBroadcaster
from src.features.segments.repository import (
    SavedSegmentRepository,
    SegmentCategoryRepository,
    SegmentTemplateRepository,
)
from src.features.llm.gateway import LLMGateway
from src.features.llm.harness.adapters.anthropic_messages import AnthropicMessagesAdapter
from src.features.llm.harness.adapters.gemini_interactions import GeminiInteractionsAdapter
from src.features.llm.harness.adapters.native import NativeAdapter
from src.features.llm.harness.adapters.ollama_chat import OllamaChatAdapter
from src.features.llm.harness.adapters.openai_chat import OpenAIChatAdapter
from src.features.llm.harness.adapters.openai_responses import OpenAIResponsesAdapter
from src.features.llm.harness.adapters.openrouter import DEFAULT_BASE_URL as OPENROUTER_BASE_URL, OpenRouterAdapter
from src.features.llm.harness.replay import policy_replay
from src.features.llm.harness.engine import TurnEngine
from src.features.llm.harness.profile_seed_catalog import SeedCatalog
from src.features.llm.harness.profiles import LayeredProfileResolver
from src.features.llm.harness.retry import BackoffRetry
from src.features.llm.harness.store import SqliteTurnStore
from src.features.llm.harness.tool_runner import ParallelToolRunner
from src.features.llm.types import LLMType, LLMTypes
from src.bootstrap.composition import ChatDeps, build_chat
from src.bootstrap.composition.chat import register_session_memory_cleanup

from src.platform.filesystem.storage_settings import StorageSettings
from src.platform.settings.runtime_flags import configure_runtime_flags, warn_ignored_env_vars
from src.features.llm import trace_collector as _chat_trace_collector
from src.features.llm.trace_recorder import ChatCallTraceRecorder
from src.features.llm.tools.registry import ToolRegistry
from src.features.llm.tools.builtin import register_builtin_tools
from src.features.chat.modes import (
    ChatModeRegistry,
    build_conversation_mode,
    build_elixirs_mode,
    build_generation_mode,
    build_history_mode,
    build_models_mode,
    build_phrasebook_mode,
    build_prompts_mode,
)
from src.platform.resources import ResourceRegistry
from src.platform.resources.builtin import register_builtin_resource_providers
from src.platform.plugins.automation_templates import AutomationTemplateRegistry
from src.features.automation.templates import register_builtin_templates
from src.features.phrasebook.operations.core_ops import register_core_batch_operations
from src.features.plans.components import build_plans
from src.features.content_safety.policy import ContentPolicyResolver
from src.features.llm.tools.governance import ToolGovernanceRepository, ToolGovernanceEditor
from src.features.auth.repository import ExternalIdentityRepository
from src.features.phrasebook import operations as phrasebook_operations
from src.features.provisioning.monitor import ComputeStatusMonitor
from src.features.providers.registry import ensure_providers_discovered, get_provider_registry
from src.features.remote_execution.known_sources import KnownDownloadSources
from src.features.remote_execution.model_stager import RemoteModelStager
from src.features.remote_execution.transfers import RemotePushTracker
from src.features.provisioning.operations import ComputeProvisioningJobs
from src.features.provisioning.registry import ComputeProvisionerRegistry
from src.features.provisioning.repository import ProvisionedComputeRepository
from src.features.provisioning.routes import ProvisioningController
from src.features.model_packages.fetcher import ModelPackageFetcher
from src.features.model_packages.manager import ModelPackageManager
from src.features.model_packages.repository import ModelPackageRepository
from src.features.model_packages.routes import ModelPackageController
from src.features.model_packages.sizes import PackageSizeManager
from src.features.system_monitor.routes import SystemMonitorController
from src.features.plugins.routes import PluginController
from src.features.llm.routes import LLMController
from src.features.users.routes import UserController
from src.features.notifications import NotificationCollaborators, operations as notification_operations
from src.features.notifications.routes import NotificationController
from src.features.notifications.admin_alerts import (
    HANDLER_ID as _ADMIN_ALERTS_ID,
    GenerationFailureAdminAlerts,
)
from src.features.llm_memory.repository import LLMMemoryRepository
from src.features.llm.tools.executor import ToolExecutor
from src.features.llm.tools.governance_routes import ToolGovernanceController
from src.features.developer.output_types_documenter import OutputTypesDocumenter
from src.features.developer.pipes_documenter import PipesDocumenter
from src.features.developer.template_functions_documenter import TemplateFunctionsDocumenter
from src.features.developer.routes import DeveloperController
from src.features.forms.routes import FormController
from src.features.fields.routes import FieldController
from src.platform.websocket.connection_hub import ConnectionHub
from src.features.presets.file_repository import FilePresetRepository
from src.features.models.access_policy import ModelAccessPolicy
from src.features.cloud.capabilities import CloudCapabilities
from src.features.cloud.policy import CloudGenerationPolicy
from src.features.cloud.repository import CloudCatalogRepository
from src.features.cloud.cost_repository import GenerationCostRepository
from src.features.cloud.scope_repository import ModelPresetScopeRepository
from src.features.media_index.repository import MediaIndexRepository
from src.features.media_index.indexer import MediaIndexer
from src.features.media_index.tagger import build_tagger_provider
from src.features.media_index.vision_embedder import build_vision_embedder
from src.features.media_index.gallery_vector_store import GalleryVectorStore
from src.features.media_index.gallery_prompt_vector_store import GalleryPromptVectorStore
from src.features.media_index.routes import MediaIndexController
from src.platform.vector.chroma_client import ChromaClientProvider
from src.features.prompt_database.embedding import build_embedding_provider
from src.features.content_safety.gate import ContentGate
from src.features.content_safety.ledger_repository import ContentLedger
from src.features.content_safety.manager import ContentSafetyManager
from src.features.phrasebook.routes import PhrasebookController
from src.features.segments.routes import SegmentController
from src.features.models.routes import ModelController
from src.features.model_library.routes import ModelCollectionController
from src.features.cloud.catalog import CloudCatalog
from src.features.cloud.scopes import CloudModelScopes
from src.features.tags.routes import TagController
from src.features.collections.routes import CollectionController
from src.features.automation.context import AutomationServices
from src.features.automation.engine import AutomationEngine
from src.features.automation.runtime import AutomationRuntime
from src.features.automation.routes import AutomationController
from src.features.media import (
    MediaStore,
    MediaTypeResolver,
    FilePathResolver,
    ImageProcessor,
    UploadRepository,
)
from src.features.media.routes import MediaController
from src.features.media.access import MediaAccess
from src.features.media.thumbnail_regeneration import ThumbnailRegeneration
from src.features.notes.manager import NoteManager
from src.features.notes.observers import NoteNotifier
from src.features.notes.presenter import NotePresenter
from src.features.notes.repository import NoteRepository
from src.features.notes.routes import NoteController
from src.features.notes.subject_repository import NoteSubjects
from src.features.tab_drafts.manager import TabDraftManager
from src.features.tab_drafts.repository import TabDraftRepository
from src.features.tab_drafts.routes import TabDraftController
from src.features.housekeeping.worker import HousekeepingWorker, build_tasks
from src.features.backup.admin import BackupRuns
from src.features.backup.settings import repo_root as backup_repo_root
from src.features.media.preset_prerender import PresetMediaPrerenderQueue
from src.features.media_tools.repository import MediaToolParamsRepository
from src.features.media_tools.routes import MediaToolController
from src.features.media_tools.jobs import MediaToolJobManager
from src.features.media_tools.pool_limits import SettingsLimits
from src.features.media_tools.service import MediaToolService
from src.platform.media_tools.ffmpeg import set_thread_cap_provider as set_ffmpeg_thread_cap_provider
from src.features.library import LibraryCollaborators, LibraryRepository
from src.features.library.routes import LibraryController
from src.features.kits import KitRepository
from src.features.kits.expansion import KitExpander
from src.features.kits.resource_provider import KitsResourceProvider
from src.features.kits.routes import KitController
from src.features.edits.manager import EditManager
from src.features.editor_tasks.default_repository import TaskDefaultRepository
from src.features.editor_tasks.formats import SETTING_KEY as EXPAND_FORMATS_SETTING, ExpandFormats
from src.features.editor_tasks.detection import DetectorRegistry, EditorDetectionService
from src.features.editor_tasks.yolo_detector import DETECTOR_ID as YOLO_DETECTOR_ID, YoloDetector
from src.features.editor_tasks.manager import EditorTaskManager
from src.features.editor_tasks.registry import TaskRegistry, register_core_tasks
from src.features.editor_tasks.repository import EditorRunRepository
from src.features.editor_tasks.runs import EditorRunManager
from src.features.generation.routes import GenerationController
from src.features.edits.repository import EditRepository
from src.features.edits.routes import EditController
from src.features.inspirations import InspirationCollaborators, InspirationRepository
from src.features.inspirations.routes import InspirationController
from src.features.presets.routes import PresetController
from src.features.plugins.setup import PluginSetup
from src.features.presets import operations as preset_operations
from src.features.recipes.executors import build_default_executor_registry
from src.features.setup import WorkspaceActivateExecutor
from src.features.prompt_database.collaborators import PromptDatabaseCollaborators
from src.features.prompt_database.vector_store import PromptVectorStore
from src.features.prompt_database.routes import PromptDatabaseController
from src.features.prompt_enhancement import PromptEnhancementCollaborators
from src.features.prompt_enhancement.repository import EnhancementFeedbackRepository
from src.features.llm.tools.base import ToolServices
from src.features.llm.tools.domains import DomainServices
from src.features.mcp.operations.tools import counts_for_keys
from src.features.mcp.tool_repository import McpToolRepository
from src.features.api_keys.operations.keys import ApiKeyCollaborators
from src.features.api_keys.operations.resolver import ApiKeyResolver
from src.features.api_keys.repository import ApiKeyEventRepository, ApiKeyRepository, UserApiAccessRepository
from src.features.developer.mcp_tools_documenter import McpToolsDocumenter
from src.features.docs.routes import DocsController
from src.features.sessions.generate import SessionRequests
from src.features.sessions.routes import SessionController
from src.features.sessions.version_repository import SessionVersionRepository
from src.features.formulas.collaborators import FormulaCollaborators
from src.features.formulas.repository import FormulaRepository
from src.features.formulas.routes import FormulaController
from src.features.formulas.sources import ModelRepositoryRefChecker, PresetFormSource
from src.features.filters.catalog import FilterCatalog
from src.features.filters.looks import FilterLooks
from src.features.filters.collaborators import FilterCollaborators
from src.features.filters.repository import UserFilterRepository
from src.features.filters.routes import FilterController
from src.features.organize.components import build_organize
from src.features.elixirs.assistant import ElixirAssistant, SessionWriter
from src.features.elixirs.components import ElixirsComponents, build_elixirs
from src.features.workspaces.repository import WorkspaceRepository
from src.features.workspaces.routes import WorkspaceController
from src.features.user_groups.routes import UserGroupController
from src.features.auth.external_login import ExternalLoginManager

if TYPE_CHECKING:
    # Types constructed inside build_container via lazy imports; referenced only
    # by the AppContainer field annotations (never evaluated at runtime thanks
    # to `from __future__ import annotations`).
    from src.features.notifications.repository import NotificationRepository
    from src.platform.websocket.download_connection_hub import DownloadConnectionHub
    from src.features.models.repository import ModelRepository
    from src.features.models.progress_broadcast import IndexingProgressBroadcaster
    from src.features.tags.repository import TagRepository
    from src.features.model_library.repository.model_collection_repository import ModelCollectionRepository
    from src.features.model_library.repository.user_model_meta_repository import UserModelMetaRepository
    from src.features.collections.repository import CollectionRepository
    from src.features.presets.repository import DatabasePresetRepository
    from src.features.presets.cover_store import PresetCoverStore
    from src.features.presets.fixed_prompt_repository import PresetFixedPromptRepository
    from src.features.generation.applied_prompt_repository import GenerationAppliedPromptRepository
    from src.features.prompt_database.repository import PromptRepository
    from src.features.stats.repository import StatsRepository
    from src.features.stats.generation_stats_repository import GenerationStatsRepository
    from src.features.sessions.repository import SessionRepository
    from src.features.user_groups.repository import UserGroupRepository
    from src.features.chat.routes import ChatController
    from src.features.chat.turns import ChatTurnRegistry
    from src.features.stats.routes import StatsController
    from src.features.organize.manager import OrganizeManager
    from src.features.organize.routes import OrganizeController
    from src.features.organize.worker import OrganizeWorker
    from src.features.plans.components import PlansComponents
    from src.features.plans.guard import LimitGuard
    from src.features.plans.routes import PlansController
    from src.features.mcp.protocol import McpToolCollaborators


@dataclass
class AppContainer:
    """Typed handle to every process singleton built by `build_container()`.

    Grouped to mirror the sections of the original `AppModule.configure()`.
    Field names match the local variable names in `build_container()`; the
    container is assembled by name at the end of construction.
    """

    # Core registries / settings
    setting_repository: SettingRepository
    settings: Settings
    plugin_registry: PluginRegistry
    plugin_router_mounter: PluginRouterMounter
    field_type_registry: FieldTypeRegistry
    attribute_definition_repository: "AttributeDefinitionRepository"
    user_model_attribute_repository: "UserModelAttributeRepository"
    model_attributes_manager: "ModelAttributeDefinitionsEditor"
    prompt_importer_registry: PromptImporterRegistry
    prompt_resource_source_registry: PromptResourceSourceRegistry
    phrasebook_operation_registry: PhrasebookOperationRegistry
    requirement_checker_registry: RequirementCheckerRegistry
    recipe_step_kind_registry: RecipeStepKindRegistry
    requirements_cache: RequirementsCache
    tool_registry: "ToolRegistry"
    media_tool_registry: MediaToolRegistry
    tool_executor: "ToolExecutor"
    chat_mode_registry: "ChatModeRegistry"
    resource_registry: "ResourceRegistry"

    # Core managers
    gpu_monitor: GpuMonitor
    system_monitor: SystemMonitor
    system_monitor_coordinator: SystemMonitorCoordinator
    memory_advisor: MemoryAdvisor
    model_lifecycle: ModelLifecycle
    model_roots: ModelRootResolver
    model_type_registry: ModelTypeRegistry
    model_roots_manager: ModelRootsManager
    model_locator: ModelLocator
    pipe_catalog: PipeCatalog
    pipe_install_runner: PipeInstallRunner
    preset_template_loader: PresetTemplateLoader
    preset_cover_store: "PresetCoverStore"
    preset_processor: PresetProcessor
    template_processor: TemplateProcessor
    backend_registry: BackendRegistry
    field_factory: FieldFactory

    # Compute provisioning
    provisioned_compute_repository: "ProvisionedComputeRepository"
    compute_status_monitor: "ComputeStatusMonitor"
    remote_push_tracker: "RemotePushTracker"
    indexing_progress_broadcaster: "IndexingProgressBroadcaster"
    provisioning_controller: "ProvisioningController"
    model_package_controller: "ModelPackageController"

    # LLM
    llm_repository: LLMRepository
    llm_service: LLMGateway
    turn_store: "SqliteTurnStore"
    turn_engine: "TurnEngine"
    llm_memory_repository: "LLMMemoryRepository"
    chat_call_trace_recorder: "ChatCallTraceRecorder"

    # Plugins
    plugin_repository: PluginRepository
    plugin_controller: "PluginController"
    plugin_setup: "PluginSetup"
    llm_controller: "LLMController"
    tool_governance_repository: "ToolGovernanceRepository"
    tool_governance_controller: "ToolGovernanceController"
    api_key_collaborators: "ApiKeyCollaborators"
    api_key_resolver: "ApiKeyResolver"
    mcp_tool_counts: Callable
    mcp_tool_collaborators: "McpToolCollaborators"

    # Auth
    user_repository: UserRepository
    instance_claim_repository: InstanceClaimRepository
    migration_runner: MigrationRunner
    claim_token_store: ClaimTokenStore
    password_hasher: PasswordHasher
    auth: Auth
    login_handoff: LoginHandoffStore
    external_identity_repository: "ExternalIdentityRepository"
    external_login: "ExternalLoginManager"
    recipe_runner: RecipeRunner
    recipe_catalog: RecipeCatalog
    model_layout_catalog: ModelLayoutCatalog
    recipe_preset_links: RecipePresetLinks
    recipe_slot_variants: RecipeSlotVariants
    install_targets: InstallTargets
    mode_planner: ModePlanner
    mode_file_removal: ModeFileRemoval
    user_controller: "UserController"

    # Downloads
    download_repository: DownloadRepository
    download_connection_hub: "DownloadConnectionHub"
    download_queue: DownloadQueue

    # Notification
    notification_repository: "NotificationRepository"
    # A bound callable (`functools.partial(operations.notify, collaborators)`),
    # not a class instance - see its construction below.
    notification_manager: Callable[..., Any]
    notification_controller: "NotificationController"

    # Phrasebook
    phrasebook_category_repo: PhrasebookCategoryRepository
    phrasebook_value_repo: PhrasebookValueRepository

    # Chat
    chat_repository: ChatRepository
    response_processor: ResponseProcessor
    chat_runtime: ChatRuntime
    chat_turn_registry: "ChatTurnRegistry"
    chat_controller: "ChatController"

    # Developer / docs
    developer_controller: "DeveloperController"
    docs_controller: "DocsController"

    # Forms / fields
    form_controller: "FormController"
    field_controller: "FieldController"

    # Generation
    generation_status_tracker: GenerationStatusTracker
    finished_feed: FinishedFeed
    mcp_push: McpPushSwitch
    pipeline_builder: PipelineBuilder
    output_processor: OutputProcessor
    connection_hub: "ConnectionHub"
    generation_orchestrator: GenerationOrchestrator
    backend_pins: BackendPinPolicy
    file_service: FileStore
    phrasebook_controller: "PhrasebookController"
    generation_repository: GenerationRepository
    generation_history_facade: GenerationHistoryFacade
    run_report_repository: GenerationRunReportRepository
    run_report_recorder: RunReportRecorder
    output_broadcaster: GenerationOutputBroadcaster
    app_loop: Optional[asyncio.AbstractEventLoop]

    # Segments
    segment_category_repo: SegmentCategoryRepository
    saved_segment_repo: SavedSegmentRepository
    segment_template_repo: SegmentTemplateRepository
    segment_controller: "SegmentController"

    # Model index / library
    model_repository: "ModelRepository"
    tag_repository: "TagRepository"
    model_index_manager: ModelIndexCollaborators
    model_controller: "ModelController"
    cloud_catalog: "CloudCatalog"
    cloud_capabilities: "CloudCapabilities"
    generation_cost_repository: "GenerationCostRepository"
    cloud_model_scopes: "CloudModelScopes"
    model_collection_repository: "ModelCollectionRepository"
    user_model_meta_repository: "UserModelMetaRepository"
    model_collection_controller: "ModelCollectionController"

    # Tags
    tag_controller: "TagController"

    # Collections
    collection_repository: "CollectionRepository"
    collection_controller: "CollectionController"

    # Automation
    automation_runtime: "AutomationRuntime"
    automation_controller: "AutomationController"
    automation_template_registry: "AutomationTemplateRegistry"

    # Media
    file_resolver: "FilePathResolver"
    image_processor: "ImageProcessor"
    media_store: "MediaStore"
    thumbnail_regeneration: "ThumbnailRegeneration"
    housekeeping_worker: "HousekeepingWorker"
    backup_runs: "BackupRuns"
    media_controller: "MediaController"
    media_access: "MediaAccess"
    media_tool_repository: "MediaToolParamsRepository"
    media_tool_service: "MediaToolService"
    media_tool_controller: "MediaToolController"

    # Library
    library_repository: "LibraryRepository"
    library_collaborators: "LibraryCollaborators"
    library_controller: "LibraryController"

    kit_repository: "KitRepository"
    kit_expander: "KitExpander"
    kit_controller: "KitController"

    # Inspirations
    inspiration_repository: "InspirationRepository"
    inspiration_collaborators: "InspirationCollaborators"
    inspiration_controller: "InspirationController"

    # Presets
    file_preset_repository: "FilePresetRepository"
    database_preset_repository: "DatabasePresetRepository"
    preset_fixed_prompt_repository: "PresetFixedPromptRepository"
    generation_applied_prompt_repository: "GenerationAppliedPromptRepository"
    preset_collaborators: PresetCollaborators
    preset_controller: "PresetController"

    # Prompt database / enhancement
    prompt_repository: "PromptRepository"
    prompt_database: "PromptDatabaseCollaborators"
    prompt_database_controller: "PromptDatabaseController"
    enhancement_feedback_repository: "EnhancementFeedbackRepository"
    prompt_enhancement_manager: "PromptEnhancementCollaborators"

    # Media index (system tags + reusable index queue)
    media_index_repository: "MediaIndexRepository"
    media_indexer: "MediaIndexer"
    media_index_controller: "MediaIndexController"

    content_policy_resolver: "ContentPolicyResolver"
    content_safety: "ContentSafetyManager"

    # Stats
    stats_repository: "StatsRepository"
    stats_controller: "StatsController"
    # Durable generation_stats store (separate from the StatsRepository above,
    # which aggregates the live `generations` table).
    generation_stats_repository: "GenerationStatsRepository"

    # Sessions
    session_repository: "SessionRepository"
    # Session history (versions) -- separate repository over session_versions
    # (migration 092); see src/features/sessions/manager.py.
    session_version_repository: "SessionVersionRepository"
    session_controller: "SessionController"
    session_requests: "SessionRequests"
    formula_controller: "FormulaController"
    filter_controller: "FilterController"
    organize_registry: OrganizeRegistry
    organize_manager: "OrganizeManager"
    organize_controller: "OrganizeController"
    organize_worker: "OrganizeWorker"
    elixirs: ElixirsComponents
    limit_kind_registry: LimitKindRegistry
    plans: "PlansComponents"
    limit_guard: "LimitGuard"
    plans_controller: "PlansController"

    # Workspaces
    workspace_repository: "WorkspaceRepository"
    workspace_controller: "WorkspaceController"

    tab_draft_manager: "TabDraftManager"
    tab_draft_controller: "TabDraftController"

    note_manager: "NoteManager"
    note_controller: "NoteController"

    edit_manager: "EditManager"
    edit_controller: "EditController"

    editor_task_registry: TaskRegistry
    editor_tasks: EditorTaskManager
    editor_runs: EditorRunManager
    expand_formats: ExpandFormats
    editor_detector_registry: DetectorRegistry
    editor_detection: EditorDetectionService

    # User groups
    user_group_repository: "UserGroupRepository"
    user_group_controller: "UserGroupController"

    # System monitor controller (built alongside the manager, above)
    system_monitor_controller: "SystemMonitorController"


def _sync_enabled_plugins(registry: PluginRegistry, plugin_repo: PluginRepository):
    """Sync enabled plugins from database to registry on startup.

    `registry.enable_plugin` only registers a plugin's handlers; the
    `plugin.lifecycle.enable` chain is not run here, because a restart is not a
    disabled->enabled transition. Per-process initialization is
    `plugin.lifecycle.boot`, fired for every enabled plugin once the whole set
    is up so a boot handler can see its peers.
    """
    import logging
    logger = logging.getLogger(__name__)

    try:
        # Get all plugins from database that are enabled
        all_plugins = plugin_repo.get_all_plugins()
        enabled_count = 0

        for plugin in all_plugins:
            if plugin.enabled:
                # Enable the plugin in the registry
                if registry.enable_plugin(plugin.id):
                    enabled_count += 1
                    logger.info(f"Enabled plugin from database: {plugin.id}")
                else:
                    logger.warning(f"Failed to enable plugin from database: {plugin.id}")

        logger.info(f"Synced {enabled_count} enabled plugins from database")

        registry.run_boot_hooks()

    except Exception as e:
        logger.error(f"Error syncing enabled plugins: {e}")


def _bind_model_types(repository: ModelRootRepository, resolver: ModelRootResolver, settings: Settings) -> None:
    ensure_home_bindings(repository, settings.get_setting("models_dir", "models"), base_dir=Path.cwd())
    resolver.invalidate()


def build_container(generation_engine_factory: Optional[Callable[[], Any]] = None) -> AppContainer:
    # Initialize settings repository and manager first
    setting_repository = SettingRepository()
    settings = Settings(setting_repository)
    models_dir = Path(settings.get_setting("models_dir", "models"))

    model_root_repository = ModelRootRepository()
    ensure_home_bindings(model_root_repository, settings.get_setting("models_dir", "models"), base_dir=Path.cwd())
    model_root_probe = RootProbe()
    model_roots = ModelRootResolver(model_root_repository, model_root_probe, Path.cwd())
    model_type_registry = _shared_model_type_registry
    model_type_registry.set_listener(
        "model_roots",
        functools.partial(_bind_model_types, model_root_repository, model_roots, settings),
    )
    model_locator = ModelLocator(model_roots)

    # Where saved bytes actually live - local disk by default, optionally S3
    # (see StorageSettings). Built this early because it is a single
    # process-wide singleton every writer/reader of uploads and generation
    # output shares (FileStore, OutputProcessor, MediaStore, the generation
    # history archive, the phrasebook preview generator, ...) - none of them
    # build their own.

    storage_settings = StorageSettings(settings)
    storage_driver = storage_settings.build_driver(
        settings.get_file_storage_directory()
    )

    configure_runtime_flags(settings)
    warn_ignored_env_vars()

    # Wire the chat LLM call-trace collector (admin session-debug viewer) —
    # provider clients call trace_collector.record() unconditionally; it is a
    # no-op until this recorder is installed and stays gated by the
    # chat_llm_call_tracing setting from here on.
    from src.features.llm.trace_repository import chat_call_trace_repository
    chat_call_trace_recorder = ChatCallTraceRecorder(chat_call_trace_repository, settings)
    _chat_trace_collector.set_recorder(chat_call_trace_recorder)

    # Field-type registry (src/platform/plugins/field_types.py) - the single
    # source of truth for form field dispatch, shared by FieldFactory,
    # src.features.forms.operations, the field_controller endpoint, and the
    # plugin enable/disable path. This is the process-wide singleton (mirrors
    # `output_type_registry`) so any ad-hoc `FieldFactory(...)`
    # construction elsewhere (e.g. PresetFormSerializer)
    # sees the same, already-populated registry. Populated before plugins
    # are discovered/enabled so core types are registered first (a plugin
    # claiming a core type name fails to enable with a collision error,
    # rather than a core registration silently failing later).
    field_type_registry = _shared_field_type_registry

    # Model attribute definitions (a LoRA's default `strength`, trigger words,
    # ...) - DB-backed and UI-managed (Attributes v2, migration 135). Built
    # before the plugin registry for the same reason as field_type_registry
    # above: a plugin claiming a core-owned key fails to enable with a
    # collision error rather than silently overriding it. `ensure_...` only
    # inserts a builtin that's missing - it never overwrites an admin's edits.
    attribute_definition_repository = AttributeDefinitionRepository()
    user_model_attribute_repository = UserModelAttributeRepository()
    model_attributes_manager = ModelAttributeDefinitionsEditor(
        attribute_definition_repository, user_model_attribute_repository
    )
    ensure_builtin_attribute_definitions(attribute_definition_repository)

    # Built ahead of the rest of the module graph so builtin field types
    # (which need `template_processor` for the select-options loader) can be
    # registered before any plugin is enabled.
    template_processor = TemplateProcessor(settings)

    # Initialize plugin system first (so it can be used by other managers).
    # PluginRouterMounter mounts/unmounts `api.module` routers on plugin
    # enable/disable at runtime - it's dependency-free until `attach(app)`
    # is called in create_app() once the FastAPI app exists.
    # LLM chat extension registries, created BEFORE the plugin registry so
    # plugins enabled at startup (_sync_enabled_plugins below) can register
    # their tools/chat_modes/resources into them. Builtins are registered
    # first so a plugin colliding with a builtin fails plugin enable.

    editor_task_registry = register_core_tasks(TaskRegistry())
    media_tool_registry = MediaToolRegistry()
    effects_runtime = EffectRuntime()
    register_core_media_tools(media_tool_registry, effects_runtime)
    effects_runtime.use_asset_dirs(lambda kind: [entry.path for entry in model_roots.type_dirs(kind)])

    tool_registry = ToolRegistry()
    _rr._global_tool_registry = tool_registry
    register_builtin_tools(tool_registry, media_tool_registry)

    chat_mode_registry = ChatModeRegistry()
    builtin_modes = [
        build_generation_mode(),
        build_history_mode(),
        build_models_mode(),
        build_phrasebook_mode(),
        build_prompts_mode(),
        build_elixirs_mode(),
        build_conversation_mode(),
    ]
    for mode in builtin_modes:
        chat_mode_registry.register(mode)
    import logging
    logging.getLogger(__name__).info(
        f"Registered {len(builtin_modes)} builtin chat modes: {[m.id for m in builtin_modes]}"
    )

    resource_registry = ResourceRegistry()
    register_builtin_resource_providers(resource_registry)
    kit_repository = KitRepository()
    kit_expander = KitExpander(kit_repository)
    resource_registry.register(KitsResourceProvider(kit_repository), source="builtin")

    # Automation module node-type registry (src.platform.plugins.automation_nodes) -
    # created before the plugin registry so plugin-provided
    # `automation_nodes:` entries can be registered during
    # `_sync_enabled_plugins` below.
    from src.platform.plugins.automation_nodes import node_type_registry as automation_node_type_registry
    from src.features.automation.nodes.actions import bind_media_tool_registry

    automation_template_registry = AutomationTemplateRegistry()
    register_builtin_templates(automation_template_registry)

    # Prompt-library import source registry - created before the plugin
    # registry so plugin-provided `prompt_importers:` entries can be
    # registered during `_sync_enabled_plugins` below. There are no builtin
    # importers, so this starts empty.
    prompt_importer_registry = _shared_prompt_importer_registry
    prompt_resource_source_registry = prompt_resource_sources()

    # Phrasebook batch tools - core's replace/set_active/move/delete register
    # first so a plugin colliding with one of them fails its enable.

    phrasebook_operation_registry = _shared_phrasebook_operation_registry
    register_core_batch_operations(phrasebook_operation_registry)

    # Preset requirement checker registry (src/platform/plugins/
    # requirement_checkers.py) - core's five checkers register first so a
    # plugin colliding with one of them (binary/python_package/model/
    # vram_min_gb/platform) fails its enable. See docs/presets.md
    # "Requirements".
    requirement_checker_registry = _shared_requirement_checker_registry
    register_builtin_requirement_checkers(requirement_checker_registry)
    requirements_cache = RequirementsCache()

    # Recipe step kinds a plugin contributes (manifest `recipe_steps:`, see
    # src/platform/plugins/recipe_steps.py). Core's own kinds live on the
    # recipes executor registry, wired further down; this holds only what
    # plugins add, and both the executor registry and the recipe catalog
    # (for lint) read from it.
    recipe_step_kind_registry = _shared_recipe_step_kind_registry
    llm_provider_registry = _shared_llm_provider_registry

    organize_registry = _shared_organize_registry
    limit_kind_registry = _shared_limit_kind_registry

    plugin_router_mounter = PluginRouterMounter()
    plugin_registry = PluginRegistry(
        marketplace_dir="content/plugins/marketplace",
        local_dir="content/plugins/local",
        field_registry=field_type_registry,
        model_attributes_manager=model_attributes_manager,
        router_mounter=plugin_router_mounter,
        tool_registry=tool_registry,
        chat_mode_registry=chat_mode_registry,
        resource_registry=resource_registry,
        automation_node_registry=automation_node_type_registry,
        automation_template_registry=automation_template_registry,
        prompt_importer_registry=prompt_importer_registry,
        prompt_resource_source_registry=prompt_resource_source_registry,
        phrasebook_operation_registry=phrasebook_operation_registry,
        requirement_checker_registry=requirement_checker_registry,
        recipe_step_kind_registry=recipe_step_kind_registry,
        llm_provider_registry=llm_provider_registry,
        limit_kind_registry=limit_kind_registry,
        media_tool_registry=media_tool_registry,
        effect_runtime=effects_runtime,
        editor_task_registry=editor_task_registry,
    )
    _rr._global_plugin_registry = plugin_registry  # Set the global reference

    # Built after the plugin registry so enabled plugins that own a `presets:`
    # root contribute their presets at load time (loading is lazy, so the
    # startup plugin sync below is applied before the first load).
    from src.features.presets.mappers import read_overlays
    from src.features.presets.repository import DatabasePresetRepository

    database_preset_repository = DatabasePresetRepository()
    presets_root = os.getenv("POTIONUI_PRESETS_DIR", "content/presets")
    preset_template_loader = PresetTemplateLoader(
        [f"{presets_root}/marketplace", f"{presets_root}/local"],
        plugin_registry=plugin_registry,
        overlay_source=functools.partial(read_overlays, database_preset_repository),
    )

    register_builtin_fields(field_type_registry, template_processor=template_processor)

    # Register the 13 builtin automation node types (triggers/conditions/
    # actions) onto the shared node_type_registry. Imported for
    # side-effect, mirroring register_builtin_fields above.
    import src.features.automation.nodes  # noqa: F401

    # Sync enabled plugins from database to registry - after builtin field
    # types are registered, so a plugin field type colliding with a core
    # one fails plugin enable rather than crashing builtin registration.
    plugin_repository = PluginRepository()
    _sync_enabled_plugins(plugin_registry, plugin_repository)
    plugin_operations.enable_default_plugins(plugin_repository, plugin_registry)


    plans = build_plans(limit_kind_registry, settings, plugin_registry)
    limit_guard = plans.guard
    plans_controller = plans.controller

    # A manifest hook/page added since the plugin's last DB scan (e.g. a
    # marketplace update) must take effect on restart, not wait for an admin
    # to click "Scan for Plugins" - see refresh_known_plugin_hooks.
    refreshed_plugin_count = refresh_known_plugin_hooks(plugin_repository, plugin_registry)
    if refreshed_plugin_count:
        logging.getLogger(__name__).info(
            f"Refreshed hooks/pages for {refreshed_plugin_count} known plugin(s) at startup"
        )

    # Download queue: built early (repository only - see below) because model
    # fetches across the app (admin queueing, model recommendations, setup
    # runs, lazy first-use HF loaders) all route through this one manager for
    # unified history. The connection manager is the module-level singleton
    # from the platform websocket layer, injected as an instance (mirrors the
    # notification wiring below).
    from src.platform.websocket.download_connection_hub import download_connection_hub

    download_repository = DownloadRepository()

    # Initialize core managers
    gpu_monitor = GpuMonitor()
    system_monitor = SystemMonitor()
    memory_advisor = MemoryAdvisor(gpu_monitor=gpu_monitor, settings=settings)
    model_lifecycle = ModelLifecycle(gpu_monitor=gpu_monitor, settings=settings, roots=model_roots)
    effects_runtime.use_gpu_policy(LifecycleGpuPolicy(model_lifecycle))
    pipe_catalog = PipeCatalog("src/pipelines/pipes", "pipes/custom", plugin_registry=plugin_registry)
    pipe_install_runner = PipeInstallRunner(pipe_catalog, PipeInstaller(pipe_catalog))
    from src.features.user_groups.repository import UserGroupRepository

    user_group_repository = UserGroupRepository()
    content_policy_resolver = ContentPolicyResolver(settings, user_group_repository)
    preset_processor = PresetProcessor(
        template_processor, settings, preset_template_loader, content_policy=content_policy_resolver,
        user_resolver=lambda user_id: user_repository.get_by_id(user_id),
    )

    # Initialize LLM components
    llm_repository = LLMRepository()
    llm_types = LLMTypes(
        core=(
            LLMType(type="ollama", adapter=OllamaChatAdapter()),
            LLMType(type="openai", adapter=OpenAIResponsesAdapter(), default_base_url="https://api.openai.com/v1"),
            LLMType(type="openai-compatible", adapter=OpenAIChatAdapter()),
            LLMType(type="openrouter", adapter=OpenRouterAdapter(), default_base_url=OPENROUTER_BASE_URL),
            LLMType(type="anthropic", adapter=AnthropicMessagesAdapter(), default_base_url="https://api.anthropic.com"),
            LLMType(
                type="gemini",
                adapter=GeminiInteractionsAdapter(),
                default_base_url="https://generativelanguage.googleapis.com",
            ),
            LLMType(type="native", adapter=NativeAdapter(model_lifecycle, model_roots)),
        ),
        provider_registry=llm_provider_registry,
    )
    llm_profiles = LayeredProfileResolver(
        llm_types.adapter_for,
        SeedCatalog(Path(os.getenv("POTIONUI_LLM_PROFILES_DIR", "content/llm-profiles")), plugin_registry),
    )
    llm_service = LLMGateway(
        llm_repository=llm_repository,
        types=llm_types,
        profiles=llm_profiles,
    )

    tool_governance_repository = ToolGovernanceRepository()

    # Initialize auth components
    user_repository = UserRepository()
    instance_claim_repository = InstanceClaimRepository()
    migration_runner = MigrationRunner()
    claim_token_store = ClaimTokenStore(settings)
    auth_config = AuthConfig(settings)
    password_hasher = PasswordHasher()
    token_codec = TokenCodec(auth_config)
    auth = Auth(
        user_repository=user_repository,
        password_hasher=password_hasher,
        token_codec=token_codec,
        auth_config=auth_config,
        plugin_registry=plugin_registry,
        instance_claim=instance_claim_repository,
        claim_tokens=claim_token_store,
        settings=settings,
    )

    login_handoff = LoginHandoffStore()
    external_identity_repository = ExternalIdentityRepository()
    recipe_runner = RecipeRunner()
    # Recipe catalog (discovers/validates content/recipes/{marketplace,local}/*.yml).
    # The executor registry is wired further down (see "recipe executors")
    # because it needs preset_collaborators/backend_registry, built later in this
    # function. `POTIONUI_RECIPES_DIR` lets an ephemeral/test instance point
    # the catalog at a disposable directory instead of the repo's real
    # `content/recipes/`.
    recipe_catalog = RecipeCatalog(
        os.getenv("POTIONUI_RECIPES_DIR", "content/recipes"),
        plugin_registry=plugin_registry,
        step_kind_registry=recipe_step_kind_registry,
    )
    model_layout_catalog = ModelLayoutCatalog(
        os.getenv("POTIONUI_MODEL_LAYOUTS_DIR", "content/model-layouts"),
        plugin_registry=plugin_registry,
    )

    # Initialize phrasebook components

    phrasebook_category_repo = PhrasebookCategoryRepository()
    phrasebook_value_repo = PhrasebookValueRepository()
    # Bound partial handed to the @phrasebook resource provider (platform code,
    # which must not import a feature module directly - see tests/architecture).
    phrasebook_search = functools.partial(
        phrasebook_operations.search_phrasebook, phrasebook_category_repo, phrasebook_value_repo
    )
    phrasebook_preview_generator = PhrasebookPreviewGenerator(
        category_repository=phrasebook_category_repo,
        value_repository=phrasebook_value_repo,
        settings=settings,
        storage_driver=storage_driver,
    )

    def make_generation_engine() -> GenerationEngine:
        """One manager per backend, over shared collaborators. See BackendRegistry."""
        return GenerationEngine(
            gpu=gpu_monitor,
            pipe_catalog=pipe_catalog,
            settings=settings,
            system_monitor=system_monitor,
            memory_advisor=memory_advisor,
            llm_service=llm_service,
            models=model_lifecycle,
            assets=download_queue,
            media_tools=media_tool_registry,
        )

    backend_registry = BackendRegistry(
        generation_engine_factory=generation_engine_factory or make_generation_engine,
        plugin_registry=plugin_registry,
        pipe_catalog=pipe_catalog,
        model_locator=model_locator,
    )

    # Now that backend_registry exists, the download queue can validate and
    # dispatch a `destination_backend_id` (fetch straight onto a native.remote
    # worker's depot) alongside its always-available local-disk path.
    from src.features.models.backend_indexer import backend_model_indexer
    backend_model_indexer.model_locator = model_locator

    download_queue = DownloadQueue(
        download_repository=download_repository,
        plugin_registry=plugin_registry,
        settings=settings,
        connection_hub=download_connection_hub,
        backend_registry=backend_registry,
        backend_model_indexer=backend_model_indexer,
        resolver=model_roots,
    )

    field_factory = FieldFactory(preset_template_loader, template_processor, field_registry=field_type_registry)

    # Compute provisioning (rented GPU compute running the Remote Native worker -
    # see docs/remote-native.md). Provisioners are collected from plugins via
    # the compute.register hook, mirroring BackendRegistry's own plugin-engine
    # discovery, one line above.
    from src.platform.websocket.admin_connection_hub import admin_connection_hub

    compute_provisioner_registry = ComputeProvisionerRegistry(plugin_registry=plugin_registry)
    provisioned_compute_repository = ProvisionedComputeRepository()
    compute_provisioning_jobs = ComputeProvisioningJobs(
        compute_provisioner_registry, provisioned_compute_repository, backend_registry, admin_connection_hub
    )
    remote_push_tracker = RemotePushTracker()
    compute_status_monitor = ComputeStatusMonitor(
        compute_provisioner_registry,
        provisioned_compute_repository,
        backend_registry,
        admin_connection_hub,
        compute_provisioning_jobs,
        settings=settings,
        load_source=lambda backend_id: generation_orchestrator.backend_load_snapshot(backend_id),
        transfer_source=lambda backend_id: (
            remote_push_tracker.is_pushing_to(backend_id)
            or (download_queue.worker is not None and download_queue.worker.is_transferring_to(backend_id))
        ),
    )
    provisioning_controller = ProvisioningController(
        compute_provisioner_registry,
        provisioned_compute_repository,
        backend_registry,
        compute_provisioning_jobs,
        admin_connection_hub,
    )

    # Initialize system monitor manager
    system_monitor_coordinator = SystemMonitorCoordinator(
        system_monitor=system_monitor,
        gpu_monitor=gpu_monitor,
        plugin_registry=plugin_registry
    )

    # Initialize system monitor controller
    system_monitor_controller = SystemMonitorController(system_monitor_coordinator)

    # Initialize plugin components
    # Wire the preset loader + pipe catalog so enabling/disabling a
    # plugin rescans both live (plugin-shipped presets, plugin-contributed
    # modes, and plugin-shipped pipes appear/disappear without a restart).
    plugin_controller = PluginController(
        plugin_repository=plugin_repository,
        plugin_registry=plugin_registry,
        preset_loader=preset_template_loader,
        pipe_catalog=pipe_catalog,
        recipe_catalog=recipe_catalog,
        model_layout_catalog=model_layout_catalog,
    )

    # Initialize LLM controller
    llm_controller = LLMController(
        llm_repository=llm_repository,
        llm_service=llm_service,
        settings=settings,
        plugin_registry=plugin_registry,
        tool_governance_repository=tool_governance_repository,
        download_queue=download_queue,
        model_roots=model_roots,
        profile_resolver=llm_profiles,
    )

    # Initialize user components
    user_controller = UserController(
        user_repository=user_repository,
        password_hasher=password_hasher,
        plugin_registry=plugin_registry,
        settings=settings,
    )

    # Initialize notification components. The connection manager is the
    # module-level singleton from the platform websocket layer
    # (src/platform/websocket), injected here as an instance rather than
    # imported at module scope.
    from src.features.notifications.repository import NotificationRepository
    from src.platform.websocket.notification_connection_hub import notification_connection_hub

    notification_repository = NotificationRepository()
    notification_collaborators = NotificationCollaborators(
        repository=notification_repository,
        users=user_repository,
        plugins=plugin_registry,
        connections=notification_connection_hub,
        settings=settings,
    )
    # A bound callable, not a class instance: every unrelated feature that
    # takes a `notification_manager` collaborator (generation, automation,
    # inspirations, the plugin lifecycle hooks) only ever calls it, duck-typed
    # as `notification_manager(...)` - see `operations.notify`'s docstring.
    notification_manager = functools.partial(notification_operations.notify, notification_collaborators)
    _rr._global_notification_manager = notification_manager
    notification_controller = NotificationController(notification_collaborators)

    from src.features.generation.hooks import GENERATION_HOOKS

    plugin_registry.hook_chain.register(
        GENERATION_HOOKS.failed,
        _ADMIN_ALERTS_ID,
        GenerationFailureAdminAlerts(settings, user_repository, notification_manager),
    )

    # Initialize LLM memory components

    llm_memory_repository = LLMMemoryRepository()

    # Initialize the LLM tool executor. The tool/chat-mode/resource
    # registries themselves were created earlier (before the plugin
    # registry) so startup plugin enabling could populate them.

    tool_executor = ToolExecutor(tool_registry=tool_registry)
    turn_store = SqliteTurnStore()
    turn_engine = TurnEngine(
        gateway=llm_service,
        tools=tool_executor,
        runner=ParallelToolRunner(tool_executor),
        store=turn_store,
        retry=BackoffRetry(),
    )

    # Global tool governance (admin enable/lock + per-user opt-out), layered
    # on top of the mode/session tool filtering above.

    tool_governance_editor = ToolGovernanceEditor(
        repository=tool_governance_repository, tool_registry=tool_registry
    )
    tool_governance_controller = ToolGovernanceController(
        repository=tool_governance_repository,
        manager=tool_governance_editor,
        tool_registry=tool_registry,
        llm_repository=llm_repository,
    )

    # Chat is built by `build_chat` near the end of this function, once every
    # domain its tool context reaches exists.

    # Developer components
    from src.features.generation.output_types import output_type_registry
    pipes_documenter = PipesDocumenter(pipe_catalog)
    output_types_documenter = OutputTypesDocumenter(output_type_registry)
    template_functions_documenter = TemplateFunctionsDocumenter()
    developer_controller = DeveloperController(
        template_functions_documenter,
        preset_template_loader,
        registered_drivers=lambda: set(backend_registry.get_registered_config_types()),
    )

    # Docs components (in-app Documentation feature - aggregates repo
    # markdown, plugin-manifest `docs:` entries, and live-reference APIs
    # into a role-filtered tree) are built below, once `mcp_tool_collaborators`
    # (its MCP tools reference needs) exists.

    # Form components (the field-type registry was populated earlier, ahead
    # of plugin discovery, so builtin field types could be registered first)

    # Field-type registry controller
    field_controller = FieldController(field_type_registry)

    # Application layer services

    pipeline_builder = PipelineBuilder(preset_template_loader, preset_processor)
    output_processor = OutputProcessor(settings, storage_driver=storage_driver, model_locator=model_locator)

    # Let plugins register additional GenerationOutput types (handler,
    # WS serializer, message type) on the shared output_type_registry.
    from src.features.generation.output_types import output_type_registry
    try:
        plugin_registry.execute_hook(
            OUTPUT_TYPE_HOOKS.register,
            initial_data={'registry': output_type_registry}
        )
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"Error executing output_type.register hook: {e}")

    # Let plugins register additional notification types on the shared
    # notification_type_registry (so they show up in the preferences UI).
    from src.features.notifications.types import notification_type_registry
    from src.features.notifications.hooks import NOTIFICATION_TYPE_HOOKS
    try:
        plugin_registry.execute_hook(
            NOTIFICATION_TYPE_HOOKS.register,
            initial_data={'registry': notification_type_registry}
        )
    except Exception as e:
        import logging
        logging.getLogger(__name__).error(f"Error executing notification_type.register hook: {e}")

    connection_hub = ConnectionHub()
    generation_status_tracker = GenerationStatusTracker()
    generation_status_tracker.add_terminal_listener(limit_guard.on_generation_terminal)

    from src.features.models.repository import ModelRepository

    form_controller = FormController(field_type_registry, plugin_registry, database_preset_repository)
    file_preset_repository = FilePresetRepository(preset_template_loader)
    preset_name_resolver = PresetNameResolver(preset_template_loader)
    model_repository = ModelRepository()
    model_access_policy = ModelAccessPolicy(model_repository)


    cloud_catalog_repository = CloudCatalogRepository()

    generation_cost_repository = GenerationCostRepository()
    cloud_capabilities = CloudCapabilities(
        backend_registry=backend_registry,
        repository=cloud_catalog_repository,
        model_repository=model_repository,
        model_access_policy=model_access_policy,
    )

    cloud_scope_repository = ModelPresetScopeRepository()
    cloud_policy = CloudGenerationPolicy(
        cloud_catalog_repository, model_repository, cloud_scope_repository
    )

    # Durable per-generation stats store. Built here (ahead of the main "Stats
    # components" block) because the orchestrator needs it at construction time
    # to write a row at its generation.after_complete seam (see
    # `src.features.stats.operations.record_completion`; the orchestrator
    # builds its own `FilePresetRepository` wrapper around
    # `preset_template_loader` to resolve a preset's display name at write time).
    from src.features.stats.generation_stats_repository import GenerationStatsRepository

    generation_stats_repository = GenerationStatsRepository()

    file_service = FileStore(storage_driver=storage_driver)

    # Media index: built ahead of the orchestrator (like the stats manager)
    # so completed generations can queue their files for system tagging.
    # Reuses the prompt-database text embedder (see the "Prompt database
    # components" block below) rather than standing up a second one - built
    # here, ahead of that block, since the media index is wired first.

    media_index_repository = MediaIndexRepository()
    vision_embedder = build_vision_embedder(
        settings, model_roots, download_queue=download_queue, model_lifecycle=model_lifecycle,
    )
    # Shared across the gallery, gallery-prompt and prompt-library vector
    # stores below - they all persist to this same directory, so one
    # ChromaClientProvider gives them one underlying client instead of three.
    chroma_persist_dir = str(Path(settings.get_setting("file_storage_directory", "storage")) / "chromadb")
    chroma_client_provider = ChromaClientProvider(chroma_persist_dir)
    gallery_vector_store = GalleryVectorStore(
        persist_dir=chroma_persist_dir,
        embedder_slug=vision_embedder.embedder_slug,
        client_provider=chroma_client_provider,
    )
    text_embedding_provider = build_embedding_provider(settings, model_roots, download_queue=download_queue)
    gallery_prompt_vector_store = GalleryPromptVectorStore(
        persist_dir=chroma_persist_dir,
        embedder_slug=text_embedding_provider.embedder_slug,
        client_provider=chroma_client_provider,
    )

    tagger_provider = build_tagger_provider(
        settings, model_roots, download_queue=download_queue, model_lifecycle=model_lifecycle,
    )
    content_ledger = ContentLedger(settings)
    content_safety = ContentSafetyManager(
        settings=settings,
        resolver=content_policy_resolver,
        ledger=content_ledger,
        gate=ContentGate(tagger_provider, settings),
        file_service=file_service,
        download_queue=download_queue,
    )
    media_indexer = MediaIndexer(
        repository=media_index_repository,
        tagger_provider=tagger_provider,
        content_safety=content_safety,
        file_service=file_service,
        vision_embedder=vision_embedder,
        gallery_vector_store=gallery_vector_store,
        text_embedding_provider=text_embedding_provider,
        gallery_prompt_vector_store=gallery_prompt_vector_store,
        plugins=plugin_registry,
    )
    media_index_controller = MediaIndexController(media_indexer)

    def _scheduling_policy_for(backend_id: str) -> SchedulingPolicy:
        """Read a backend's persisted scheduling settings for the queue.

        `get_backend` returns `None` for an id the config store doesn't know
        (e.g. a backend deleted after a generation was already queued against
        it) - FIFO is the safe default rather than raising, since the queue
        will simply fail to find that backend's items runnable either way.
        """
        backend_config = backend_registry.backend_config_store.get_backend(backend_id)
        if backend_config is None:
            return SchedulingPolicy()
        return SchedulingPolicy(
            name=backend_config.scheduling_policy,
            max_consecutive_same_model=backend_config.scheduling_max_consecutive_same_model,
        )

    run_report_repository = GenerationRunReportRepository()
    run_report_recorder = RunReportRecorder(run_report_repository, file_service)
    app_loop = None
    output_broadcaster = GenerationOutputBroadcaster(
        connection_hub, generation_status_tracker, run_report_recorder
    )

    from src.features.presets.fixed_prompt_repository import PresetFixedPromptRepository
    from src.features.generation.applied_prompt_repository import GenerationAppliedPromptRepository
    preset_fixed_prompt_repository = PresetFixedPromptRepository()
    generation_applied_prompt_repository = GenerationAppliedPromptRepository()
    backend_pins = BackendPinPolicy(settings, backend_registry)
    generation_orchestrator = GenerationOrchestrator(
        pipeline_builder, backend_registry, connection_hub, settings, output_processor,
        preset_template_loader, status_tracker=generation_status_tracker,
        model_locator=model_locator,
        notification_manager=notification_manager,
        database_preset_repository=database_preset_repository,
        model_access_policy=model_access_policy,
        user_repository=user_repository,
        generation_stats_repository=generation_stats_repository,
        media_indexer=media_indexer,
        gpu_monitor=gpu_monitor,
        router=None,  # Will be set after model_index_manager is created - see docs/generation-routing.md
        scheduling_policy_for=_scheduling_policy_for,
        content_safety=content_safety,
        cloud_capabilities=cloud_capabilities,
        model_filename_resolver=resolve_installed_model_filename,
        cloud_policy=cloud_policy,
        output_broadcaster=output_broadcaster,
        limit_guard=limit_guard,
        prompt_resource_source_registry=prompt_resource_source_registry,
        plugin_registry=plugin_registry,
        fixed_prompt_repository=preset_fixed_prompt_repository,
        applied_prompt_repository=generation_applied_prompt_repository,
        kit_expander=kit_expander,
        backend_pins=backend_pins,
    )

    # Initialize generation history manager
    api_key_repository = ApiKeyRepository()
    note_repository = NoteRepository()
    generation_repository = GenerationRepository()
    generation_parameter_repository = GenerationParameterRepository()
    generation_model_repository = GenerationModelRepository()
    generation_history_facade = GenerationHistoryFacade(
        generation_repo=generation_repository,
        file_service=file_service,
        plugin_registry=plugin_registry,
        run_report_repository=run_report_repository,
        media_index_repository=media_index_repository,
        settings=settings,
        media_indexer=media_indexer,
        preset_name_resolver=preset_name_resolver,
        content_safety=content_safety,
        limit_guard=limit_guard,
        origin_key_names=api_key_repository.names_for_user,
        note_counts=note_repository.counts_for_generations,
        note_facets=note_repository.open_generation_facets,
    )

    # Phrasebook controller (needs generation_orchestrator)
    phrasebook_controller = PhrasebookController(
        category_repository=phrasebook_category_repo,
        value_repository=phrasebook_value_repo,
        plugin_registry=plugin_registry,
        preview_generator=phrasebook_preview_generator,
        generation_orchestrator=generation_orchestrator,
        operation_registry=phrasebook_operation_registry,
    )

    # Segment components
    segment_category_repo = SegmentCategoryRepository()
    saved_segment_repo = SavedSegmentRepository()
    segment_template_repo = SegmentTemplateRepository()
    segment_controller = SegmentController(
        category_repository=segment_category_repo,
        segment_repository=saved_segment_repo,
        template_repository=segment_template_repo,
        plugin_registry=plugin_registry,
    )

    # Model index components
    from src.features.tags.repository import TagRepository
    tag_repository = TagRepository()
    def _generation_active() -> bool:
        snapshot = generation_orchestrator.queue.snapshot()
        return bool(snapshot["pending"]) or any(snapshot["running"].values())

    from src.features.models.indexing_governor import local_generation_probe, local_native_backend_ids

    model_index_manager = build_model_index_collaborators(
        model_repository=model_repository,
        tag_repository=tag_repository,
        plugin_registry=plugin_registry,
        settings=settings,
        download_queue=download_queue,
        model_roots=model_roots,
        model_locator=model_locator,
        storage_driver=storage_driver,
        attribute_definition_repository=attribute_definition_repository,
        user_attribute_repository=user_model_attribute_repository,
        backend_registry=backend_registry,
        generation_busy=local_generation_probe(
            generation_status_tracker, lambda: local_native_backend_ids(backend_registry)
        ),
    )

    backend_registry.bind_model_digests(model_index_manager.digests)

    async def _reindex_remote_backend(backend_id: str) -> None:
        backend = backend_registry.get_backend(backend_id)
        if backend is not None:
            await backend_model_indexer.index_backend(backend)

    model_stager = RemoteModelStager(
        settings=settings,
        model_repository=model_repository,
        model_locator=model_locator,
        downloads=download_queue,
        known_sources=KnownDownloadSources(preset_template_loader),
        provider_registry=get_provider_registry,
        push_tracker=remote_push_tracker,
        index_backend=_reindex_remote_backend,
    )
    backend_registry.bind_model_stager(model_stager)

    from src.features.models.progress_broadcast import IndexingProgressBroadcaster, indexing_is_active
    from src.platform.websocket.admin_connection_hub import admin_connection_hub as _indexing_hub

    indexing_progress_broadcaster = IndexingProgressBroadcaster(
        status=model_index_manager.indexing.status,
        probe=lambda: (
            model_index_manager.indexing.state,
            model_index_manager.digests.version,
            model_index_manager.digests.pending_count(),
            model_index_manager.digests.paused,
        ),
        is_active=indexing_is_active,
        hub=_indexing_hub,
    )

    model_roots_manager = ModelRootsManager(
        repository=model_root_repository,
        resolver=model_roots,
        probe=model_root_probe,
        indexing_coordinator=model_index_manager.indexing,
        setting_repository=setting_repository,
        generation_active=_generation_active,
        base_dir=Path.cwd(),
    )

    # Model library components (favorites/custom names + model collections)
    from src.features.model_library.repository.model_collection_repository import ModelCollectionRepository
    from src.features.model_library.repository.user_model_meta_repository import UserModelMetaRepository

    model_collection_repository = ModelCollectionRepository()
    user_model_meta_repository = UserModelMetaRepository()

    def model_smart_counts(user, all_models=False):
        return model_index_manager.catalog.smart_counts(
            user, all_models, restricted=content_safety.is_restricted(user.id)
        )

    model_collection_controller = ModelCollectionController(model_collection_repository, model_smart_counts)

    download_queue.local_model_indexer = model_index_manager.indexing.index_downloaded
    download_queue.verify_throttle = model_index_manager.indexing.scanner.governor.verification_throttle
    output_processor.model_file_indexer = model_index_manager.indexing.index_downloaded

    model_controller = ModelController(
        model_index_manager, user_model_meta_repository, download_queue,
        attribute_definition_repository=attribute_definition_repository,
        model_attributes_manager=model_attributes_manager,
        content_safety=content_safety,
    )

    from src.features.models.backend_indexer import backend_model_indexer as _cloud_backend_model_indexer

    cloud_catalog = CloudCatalog(
        backend_registry=backend_registry,
        repository=cloud_catalog_repository,
        model_repository=model_repository,
        backend_indexer=_cloud_backend_model_indexer,
    )


    cloud_model_scopes = CloudModelScopes(cloud_scope_repository, preset_template_loader, model_repository)

    # Tag components

    tag_controller = TagController(
        tag_repository=tag_repository,
        plugin_registry=plugin_registry,
        database_preset_repository=database_preset_repository,
        file_preset_repository=file_preset_repository,
    )

    # Collection components
    from src.features.collections.repository import CollectionRepository

    collection_repository = CollectionRepository()

    # Automation module components. The connection manager is the module-level
    # singleton from the platform websocket layer (src/platform/websocket),
    # imported here as an instance rather than at module scope, mirroring the
    # notification wiring above.
    from src.features.automation.repository import automation_repo
    from src.platform.websocket.automation_connection_hub import automation_connection_hub

    # `action.index_models` runs the same per-backend availability indexing the
    # admin "Index models" button does: live backend instances come from the
    # registry, the reconciliation from the module-singleton indexer.
    from src.features.models.backend_indexer import backend_model_indexer

    automation_services = AutomationServices(
        model_index_manager=model_index_manager,
        model_indexing_coordinator=model_index_manager.indexing,
        model_locator=model_index_manager.locator,
        model_repository=model_repository,
        tag_repository=tag_repository,
        notification_manager=notification_manager,
        gpu_monitor=gpu_monitor,
        settings=settings,
        backend_config_store=backend_registry.backend_config_store,
        model_lifecycle=model_lifecycle,
        backend_registry=backend_registry,
        backend_model_indexer=backend_model_indexer,
        user_group_repository=user_group_repository,
        media_indexer=media_indexer,
        generation_status_tracker=generation_status_tracker,
        model_collection_repository=model_collection_repository,
    )
    automation_engine = AutomationEngine(
        automation_repo,
        services=automation_services,
        plugin_registry=plugin_registry,
        registry=automation_node_type_registry,
        emit_ws=automation_connection_hub.broadcast,
    )
    automation_runtime = AutomationRuntime(
        automation_repo,
        automation_engine,
        plugin_registry=plugin_registry,
        registry=automation_node_type_registry,
        template_registry=automation_template_registry,
    )
    automation_controller = AutomationController(automation_runtime, registry=automation_node_type_registry)

    # Media components
    from src.features.generation.file_repository import file_repo

    media_type_resolver = MediaTypeResolver()
    from src.features.presets.cover_store import PresetCoverStore

    preset_cover_store = PresetCoverStore(settings, database_preset_repository)
    file_resolver = FilePathResolver(settings, preset_template_loader, cover_store=preset_cover_store)
    image_processor = ImageProcessor()
    upload_repository = UploadRepository()
    media_store = MediaStore(
        file_resolver=file_resolver,
        image_processor=image_processor,
        media_type_resolver=media_type_resolver,
        file_repository=file_repo,
        generation_repository=generation_repository,
        settings=settings,
        file_service=file_service,
        plugin_registry=plugin_registry,
        upload_repository=upload_repository,
        storage_driver=storage_driver,
        limit_guard=limit_guard,
    )

    media_access = MediaAccess(
        generation_repository=generation_repository,
        file_repository=file_repo,
        upload_repository=upload_repository,
        model_repository=model_repository,
        content_safety=content_safety,
    )
    media_controller = MediaController(media_store, media_access)


    thumbnail_regeneration = ThumbnailRegeneration(
        settings=settings,
        storage_driver=storage_driver,
        file_repository=file_repo,
        upload_repository=upload_repository,
    )


    from src.platform.websocket.notification_connection_hub import notification_connection_hub as tab_draft_hub

    tab_draft_manager = TabDraftManager(TabDraftRepository(), notifier=tab_draft_hub)
    tab_draft_controller = TabDraftController(tab_draft_manager)

    note_subjects = NoteSubjects()
    note_presenter = NotePresenter(note_repository, note_subjects, key_names=api_key_repository.names_for_user)
    note_manager = NoteManager(note_repository, note_subjects, note_presenter)
    note_manager.observe(NoteNotifier(notification_manager, tab_draft_hub))
    note_controller = NoteController(note_manager)

    edit_repository = EditRepository()
    edit_manager = EditManager(edit_repository, upload_repository)
    edit_controller = EditController(edit_manager)

    from src.features.sessions.repository import SessionRepository as _EditorSessionRepository

    editor_tasks = EditorTaskManager(
        editor_task_registry,
        file_preset_repository.templates,
        lambda user: set(database_preset_repository.get_available_preset_ids_for_user(user.id)),
        lambda engine: bool(engine) and bool(backend_registry.get_backends_for_engine(engine)),
        TaskDefaultRepository(),
        _EditorSessionRepository().get_many_for_user,
        FormulaRepository().get_many_for_owner,
    )


    housekeeping_worker = HousekeepingWorker(
        settings,
        build_tasks(
            settings=settings,
            run_report_repository=run_report_repository,
            run_report_recorder=run_report_recorder,
            trace_repository=chat_call_trace_repository,
            tab_draft_manager=tab_draft_manager,
        ),
    )


    backup_runs = BackupRuns(settings, backup_repo_root())

    # Pre-render preset media thumbnails ("install" - see docs/presets.md)
    # off the request path: wired as the loader's change callback so every
    # future rescan (admin reload, plugin enable/disable) schedules renders
    # too, then run once now for whatever the loader already holds (empty if
    # nothing has forced a load yet - the callback covers that first load).

    preset_media_prerender_queue = PresetMediaPrerenderQueue(media_store)
    preset_template_loader.on_presets_changed = preset_media_prerender_queue.schedule_scan
    preset_media_prerender_queue.schedule_scan(preset_template_loader.presets)


    media_tool_repository = MediaToolParamsRepository()
    media_tool_limits = SettingsLimits(settings)
    set_ffmpeg_thread_cap_provider(lambda: media_tool_limits().ffmpeg_threads)
    media_tool_jobs = MediaToolJobManager(limits=media_tool_limits)
    media_tool_service = MediaToolService(
        registry=media_tool_registry,
        params_repository=media_tool_repository,
        upload_repository=upload_repository,
        file_repository=file_repo,
        media_type_resolver=media_type_resolver,
        storage_driver=storage_driver,
        limit_guard=limit_guard,
        artifact_store=media_store,
        collection_repository=collection_repository,
        jobs=media_tool_jobs,
        edit_repository=edit_repository,
    )
    media_tool_controller = MediaToolController(media_tool_service)
    automation_services.media_tool_service = media_tool_service
    automation_services.media_tool_registry = media_tool_registry
    bind_media_tool_registry(media_tool_registry)

    generation_controller = GenerationController(
        generation_orchestrator,
        generation_history_facade,
        file_service,
        run_report_recorder,
        generation_cost_repository,
        output_broadcaster,
        generation_applied_prompt_repository,
    )

    async def start_editor_generation(request, user):
        return (await generation_controller.start_generation(request, user)).data

    editor_runs = EditorRunManager(
        EditorRunRepository(),
        editor_tasks,
        edit_manager,
        media_tool_service,
        media_store,
        start_editor_generation,
        generation_controller.cancel_generation,
        generation_repository,
        generation_parameter_repository,
        output_broadcaster.connection_hub,
    )
    editor_runs.subscribe(plugin_registry.hook_chain)
    expand_formats = ExpandFormats(
        lambda: settings.get_setting(EXPAND_FORMATS_SETTING),
        lambda user_id: [group.id for group in user_group_repository.get_user_groups(user_id)],
    )

    editor_detector_registry = DetectorRegistry()
    editor_detector_registry.register(YOLO_DETECTOR_ID, YoloDetector.kinds, YoloDetector(model_roots))
    editor_detection = EditorDetectionService(editor_detector_registry, editor_task_registry, media_tool_service)

    # Library components (uploads as first-class, curatable resources)

    library_repository = LibraryRepository()
    library_collaborators = LibraryCollaborators(
        repository=library_repository,
        upload_repository=upload_repository,
        tag_repository=tag_repository,
        file_repository=file_repo,
        file_resolver=file_resolver,
        file_store=file_service,
        storage_driver=storage_driver,
        limit_guard=limit_guard,
        edit_repository=edit_repository,
        note_counts=note_repository.counts_for_library,
    )
    library_controller = LibraryController(library_collaborators)
    from src.features.library import operations as library_operations

    kit_controller = KitController(
        kit_repository, kit_expander, preset_template_loader.load_preset_by_id, media_store,
        copy_to_library=lambda file_id, user_id: library_operations.copy_generation_file(
            library_collaborators, file_id, user_id
        ).id,
    )

    collection_controller = CollectionController(
        collection_repository,
        {
            "history": generation_history_facade.delete,
            "library": functools.partial(library_operations.delete_item, library_collaborators),
        },
    )

    # Inspirations components (cross-user publishing of generations)

    inspiration_repository = InspirationRepository()
    inspiration_collaborators = InspirationCollaborators(
        repository=inspiration_repository,
        generation_repository=generation_repository,
        generation_parameter_repository=generation_parameter_repository,
        preset_name_resolver=preset_name_resolver,
        preset_template_loader=preset_template_loader,
        field_type_registry=field_type_registry,
        file_store=file_service,
        file_resolver=file_resolver,
        storage_driver=storage_driver,
        upload_repository=upload_repository,
        notification_manager=notification_manager,
        content_safety=content_safety,
        limit_guard=limit_guard,
    )
    inspiration_controller = InspirationController(inspiration_collaborators)

    # Preset manager components

    preset_collaborators = PresetCollaborators(
        preset_loader=preset_template_loader,
        preset_processor=preset_processor,
        template_processor=template_processor,
        file_repo=file_preset_repository,
        db_repo=database_preset_repository,
        user_repo=user_repository,
        group_repo=user_group_repository,
        pipeline_builder=pipeline_builder,
        pipe_catalog=pipe_catalog,
        plugins=plugin_registry,
        settings=settings,
        model_index=model_index_manager,
        gpu_monitor=gpu_monitor,
        backend_registry=backend_registry,
        requirements_cache=requirements_cache,
        cover_store=preset_cover_store,
    )

    plugin_setup = PluginSetup(
        plugin_registry=plugin_registry,
        plugin_repository=plugin_repository,
        backend_registry=backend_registry,
        catalog_repository=cloud_catalog_repository,
        preset_loader=preset_template_loader,
        preset_db_repo=database_preset_repository,
        group_repo=user_group_repository,
    )
    preset_lookup = functools.partial(preset_operations.get_preset, preset_collaborators)
    preset_form_schema_lookup = functools.partial(preset_operations.get_form_schema, preset_collaborators)
    recipe_catalog.attach_presets(preset_template_loader)
    install_targets = InstallTargets(
        backend_registry=backend_registry,
        model_roots=model_roots,
        download_repository=download_repository,
    )
    mode_planner = ModePlanner(
        preset_template_loader,
        model_repository,
        preset_db_repo=database_preset_repository,
        targets=install_targets,
        digests=model_index_manager.digests,
        type_manager=model_index_manager.types,
        availability_repository=model_availability_repo,
    )
    model_package_repository = ModelPackageRepository()
    model_package_controller = ModelPackageController(
        ModelPackageManager(model_package_repository, mode_planner, model_repository),
        PackageSizeManager(
            mode_planner,
            model_repository,
            lambda package_id: [
                {"id": row.id, "backend_id": row.backend_id, "profile_name": row.profile_name, "status": row.status}
                for row in provisioned_compute_repository.list_all()
                if package_id in row.package_ids
            ],
        ),
    )
    compute_provisioning_jobs.bind_package_fetcher(ModelPackageFetcher(
        repository=model_package_repository,
        mode_planner=mode_planner,
        model_repository=model_repository,
        model_locator=model_locator,
        digests=model_index_manager.digests,
        stager=model_stager,
        downloads=download_queue,
        backend_registry=backend_registry,
        push_tracker=remote_push_tracker,
        provider_registry_factory=ensure_providers_discovered,
        index_backend=_reindex_remote_backend,
    ))
    mode_file_removal = ModeFileRemoval(
        recipe_catalog,
        mode_planner,
        model_repository,
        model_locator,
        model_roots,
        preset_db_repo=database_preset_repository,
        preset_loader=preset_template_loader,
    )
    recipe_preset_links = RecipePresetLinks(
        recipe_catalog,
        recipe_runner,
        preset_loader=preset_template_loader,
        preset_db_repo=database_preset_repository,
        mode_planner=mode_planner,
    )
    recipe_slot_variants = RecipeSlotVariants(
        recipe_catalog,
        model_repository,
        download_queue=download_queue,
        digests=model_index_manager.digests,
    )
    preset_controller = PresetController(
        preset_collaborators, backend_registry, media_store,
        model_access_policy=model_access_policy,
        recipe_links=recipe_preset_links,
    )

    # Recipe executors: wire the built-in step executors (one per recipe step
    # `kind` - see src/features/recipes/executors/) onto the run manager's
    # executor-registry seam. Built here, not up near `recipe_catalog`, because
    # it needs preset_collaborators/backend_registry/pipeline_builder, constructed above.

    _recipe_executors = build_default_executor_registry(
        recipe_catalog=recipe_catalog,
        plugin_registry=plugin_registry,
        enable_plugin=functools.partial(
            plugin_operations.enable_plugin,
            plugin_repository,
            plugin_registry,
            preset_loader=preset_template_loader,
            pipe_catalog=pipe_catalog,
            recipe_catalog=recipe_catalog,
            model_layout_catalog=model_layout_catalog,
        ),
        backend_registry=backend_registry,
        preset_collaborators=preset_collaborators,
        user_repository=user_repository,
        preset_template_loader=preset_template_loader,
        template_processor=template_processor,
        pipeline_builder=pipeline_builder,
        model_repository=model_repository,
        generation_orchestrator=generation_orchestrator,
        backend_model_indexer=backend_model_indexer,
        download_queue=download_queue,
        step_kind_registry=recipe_step_kind_registry,
        indexing_coordinator=model_index_manager.indexing,
        type_manager=model_index_manager.types,
        app_loop=_rr.get_app_loop,
        digests=model_index_manager.digests,
        mode_planner=mode_planner,
        install_targets=install_targets,
    )
    # `workspace.activate` is the first-run wizard's own step, so setup - not
    # recipes - contributes it. Recipes mark it `onboarding_only`, so an admin
    # run never reaches it.
    _recipe_executors.register("workspace.activate", WorkspaceActivateExecutor())
    recipe_runner.register_executor_registry(_recipe_executors)

    # Prompt database components
    from src.features.prompt_database.repository import PromptRepository

    prompt_repository = PromptRepository()
    # `text_embedding_provider`, built above for the media index's prompt_embed
    # pass, is the same provider/model - reused here under its established
    # name rather than constructing a second instance.
    embedding_provider = text_embedding_provider
    prompt_vector_store = PromptVectorStore(
        persist_dir=chroma_persist_dir,
        embedder_slug=embedding_provider.embedder_slug,
        client_provider=chroma_client_provider,
    )
    prompt_database = PromptDatabaseCollaborators(
        repository=prompt_repository,
        vector_store=prompt_vector_store,
        embedding_provider=embedding_provider,
        plugin_registry=plugin_registry,
        model_repository=model_repository,
        content_safety=content_safety,
    )
    prompt_database_controller = PromptDatabaseController(prompt_database)

    # The orchestrator and the model index are mutually dependent: the index
    # asks the orchestrator whether a generation is running (a closure, above),
    # and the orchestrator's router reads the index. One of the two edges has
    # to close after construction; this is it.
    generation_orchestrator.router = GenerationRouter(
        build_routing_rules(plugin_registry),
        backend_registry=backend_registry,
        requirements_cache=requirements_cache,
        model_index=model_index_manager,
        gpu_monitor=gpu_monitor,
    )
    generation_orchestrator.router.bind_load(generation_orchestrator.load_ledger)
    generation_orchestrator.router.bind_health(generation_orchestrator.backend_health)

    # Prompt enhancement pipeline (used by the enhance_prompt tool)

    enhancement_feedback_repository = EnhancementFeedbackRepository()
    prompt_enhancement_manager = PromptEnhancementCollaborators(
        llm_service=llm_service,
        prompt_database=prompt_database,
        model_index_manager=model_index_manager,
        llm_memory_repository=llm_memory_repository,
        feedback_repository=enhancement_feedback_repository,
        preset_collaborators=preset_collaborators,
        plugins=plugin_registry,
    )

    # MCP (Model Context Protocol): per-user tokens exposing the same tool
    # surface a `generation`-mode chat session sees. Built here, after every
    # collaborator the tool context needs (segment/model/preset/prompt
    # database/generation/memory/media managers) is available — the same
    # ordering constraint that puts `build_chat` below.
    from src.features.mcp.protocol import McpToolCollaborators

    from src.features.sessions.repository import SessionRepository
    from src.platform.websocket.notification_connection_hub import notification_connection_hub as elixir_hub

    session_repository = SessionRepository()
    session_version_repository = SessionVersionRepository()
    session_requests = SessionRequests(
        sessions=session_repository,
        versions=session_version_repository,
        preset_loader=preset_template_loader,
        preset_db=database_preset_repository,
        users=user_repository,
        models=model_access_policy,
        settings=settings,
        prompt_batch=backend_registry.engine_supports_prompt_batch,
    )
    elixirs = build_elixirs(
        users=user_repository,
        orchestrator=generation_orchestrator,
        broadcaster=output_broadcaster,
        generations=generation_repository,
        generation_files=file_repo,
        history=generation_history_facade,
        file_service=file_service,
        media_store=media_store,
        prompt_writer=prompt_enhancement_manager,
        presets=file_preset_repository,
        settings=settings,
        setting_repository=setting_repository,
        session_repository=session_repository,
        session_version_repository=session_version_repository,
        phrasebook_values=phrasebook_value_repo,
        prompt_batch=backend_registry.engine_supports_prompt_batch,
    )
    elixirs.runtime.subscribe(plugin_registry.hook_chain)
    elixir_assistant = ElixirAssistant(
        elixirs,
        session_writer=SessionWriter(
            session_repository, plugin_registry, session_version_repository, file_preset_repository, notifier=elixir_hub
        ),
        notifier=elixir_hub,
        storage_root=settings.get_file_storage_directory,
    )

    user_api_access_repository = UserApiAccessRepository()
    api_key_collaborators = ApiKeyCollaborators(
        keys=api_key_repository,
        events=ApiKeyEventRepository(),
        access=user_api_access_repository,
        settings=settings,
    )
    api_key_resolver = ApiKeyResolver(
        api_key_repository, user_api_access_repository, user_repository, settings
    )
    tool_services = ToolServices(
        segment_category_repository=segment_category_repo,
        saved_segment_repository=saved_segment_repo,
        segment_template_repository=segment_template_repo,
        model_index_manager=model_index_manager,
        preset_collaborators=preset_collaborators,
        phrasebook_category_repository=phrasebook_category_repo,
        phrasebook_value_repository=phrasebook_value_repo,
        llm_repository=llm_repository,
        prompt_database=prompt_database,
        generation_orchestrator=generation_orchestrator,
        llm_memory_repository=llm_memory_repository,
        prompt_enhancement_manager=prompt_enhancement_manager,
        media_indexer=media_indexer,
        settings=settings,
        collection_repository=collection_repository,
        kit_repository=kit_repository,
        tag_repository=tag_repository,
        plugin_registry=plugin_registry,
        generation_history_facade=generation_history_facade,
        content_safety=content_safety,
        library_collaborators=library_collaborators,
        tab_drafts=tab_draft_manager,
        notes=note_manager,
        media_tool_service=media_tool_service,
        elixirs=elixir_assistant,
        sessions=session_requests,
        media_store=media_store,
        domains=DomainServices(
            automation=automation_controller,
            library=library_controller,
            notifications=notification_controller,
            inspirations=inspiration_controller,
            downloads=download_queue,
            elixirs=elixirs,
        ),
    )
    mcp_tool_collaborators = McpToolCollaborators(
        tool_registry=tool_registry,
        tool_repository=McpToolRepository(),
        settings=settings,
        services=tool_services,
    )


    mcp_tool_counts = functools.partial(counts_for_keys, mcp_tool_collaborators)
    mcp_push = McpPushSwitch(settings)

    def finished_preset_name(preset_id: str) -> Optional[str]:
        try:
            return getattr(preset_collaborators.file_repo.find_preset_by_id(preset_id), "name", None)
        except Exception:
            return None

    finished_feed = FinishedFeed(
        generation_status_tracker, FinishedGenerationRepository(), mcp_push.effective, finished_preset_name
    )
    mcp_tools_documenter = McpToolsDocumenter(mcp_tool_collaborators)
    docs_controller = DocsController(
        plugin_registry,
        base_docs_path="docs",
        pipes_documenter=pipes_documenter,
        output_types_documenter=output_types_documenter,
        mcp_tools_documenter=mcp_tools_documenter,
    )

    chat = build_chat(
        ChatDeps(
            llm_service=llm_service,
            llm_repository=llm_repository,
            plugin_registry=plugin_registry,
            settings=settings,
            chat_mode_registry=chat_mode_registry,
            resource_registry=resource_registry,
            tool_executor=tool_executor,
            tool_governance_repository=tool_governance_repository,
            tool_services=tool_services,
            phrasebook_search=phrasebook_search,
            preset_lookup=preset_lookup,
            preset_form_schema_lookup=preset_form_schema_lookup,
            generation_repository=generation_repository,
            generation_parameter_repository=generation_parameter_repository,
            generation_model_repository=generation_model_repository,
            turn_engine=turn_engine,
            replay_selector=policy_replay,
        )
    )
    chat.pre_chat_action_registry.discover_actions()
    register_session_memory_cleanup(plugin_registry, llm_memory_repository)

    # Stats components (depends on file_preset_repository for preset display names)
    from src.features.stats.repository import StatsRepository
    from src.features.stats.routes import StatsController

    stats_repository = StatsRepository()
    # `generation_stats_repository` was built earlier, ahead of
    # `generation_orchestrator`'s construction -- reused here, not rebuilt.
    stats_controller = StatsController(
        stats_repository=stats_repository,
        file_preset_repository=file_preset_repository,
        generation_stats_repository=generation_stats_repository,
        generation_cost_repository=generation_cost_repository,
    )

    # Session components
    # --- Session history (versions) ---
    # Appends an immutable snapshot on every save; `sessions` itself stays the
    # "current" state. `file_preset_repository` resolves a preset id's on-disk
    # display name, denormalized into each version's `summary` column at write
    # time (see migration 092 / SessionVersionRepository).

    from src.platform.websocket.notification_connection_hub import notification_connection_hub as session_hub

    session_controller = SessionController(
        session_repository=session_repository,
        plugin_registry=plugin_registry,
        session_version_repository=session_version_repository,
        file_preset_repository=file_preset_repository,
        notifier=session_hub,
        editor_owned_fields=editor_tasks.owned_fields,
        editor_mode_check=editor_tasks.mode_status,
    )


    formula_controller = FormulaController(
        FormulaCollaborators(
            repository=FormulaRepository(),
            forms=PresetFormSource(preset_collaborators),
            models=ModelRepositoryRefChecker(model_repository),
        )
    )


    filter_catalog = FilterCatalog(
        os.getenv("POTIONUI_FILTERS_DIR", "content/filters"),
        plugin_registry=plugin_registry,
    )
    user_filter_repository = UserFilterRepository()
    filter_controller = FilterController(
        FilterCollaborators(repository=user_filter_repository, catalog=filter_catalog)
    )
    effects_runtime.use_looks(FilterLooks(filter_catalog, user_filter_repository))

    from src.features.notifications.types import notification_type_registry as _organize_notification_types

    organize = build_organize(
        organize_registry,
        content_safety,
        notification_manager,
        lambda: [(p["id"], p["name"]) for p in file_preset_repository.list_all_presets()],
        notification_types=_organize_notification_types,
        groups=user_group_repository,
        plugins=plugin_registry,
        types=model_index_manager.types,
        busy=local_generation_probe(
            generation_status_tracker, lambda: local_native_backend_ids(backend_registry)
        ),
    )
    organize_manager = organize.manager
    organize_controller = organize.controller
    organize_worker = organize.worker
    organize_worker.subscribe(plugin_registry.hook_chain)


    # Workspace components

    workspace_repository = WorkspaceRepository()
    workspace_controller = WorkspaceController(workspace_repository=workspace_repository)

    # User group components

    user_group_controller = UserGroupController(
        user_group_repository=user_group_repository,
        plugin_registry=plugin_registry,
    )


    external_login = ExternalLoginManager(
        auth=auth,
        users=user_repository,
        external_identities=external_identity_repository,
        user_groups=user_group_repository,
        settings=settings,
        handoff=login_handoff,
    )

    # Assemble the container. Migrated boundaries hand over a typed
    # `<Feature>Components`; everything else is still matched from the locals
    # built above by name, where a missing/misnamed field surfaces here.
    typed = {
        "chat_repository": chat.chat_repository,
        "response_processor": chat.response_processor,
        "chat_runtime": chat.chat_runtime,
        "chat_turn_registry": chat.chat_turn_registry,
        "chat_controller": chat.chat_controller,
    }
    _locals = locals()
    container = AppContainer(
        **typed,
        **{f.name: _locals[f.name] for f in dataclasses.fields(AppContainer) if f.name not in typed},
    )
    container._generation_controller = generation_controller
    return container
