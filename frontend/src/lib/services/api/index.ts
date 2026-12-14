import { APIClient } from './client';

// Re-export all types so existing imports continue to work
export type {
	APIResponse,
	PromptPair,
	SegmentInput,
	SegmentPhrasebookInput,
	GenerationSegment,
	GenerationRequest,
	GenerationStatus,
	PresetInfo,
	PresetStyle,
	PresetModeVariant,
	PresetModeInfo,
	PresetConfigurationEntry,
	PresetConfigurationResponse,
	PresetFormOverrideOption,
	PresetFormOverridePatch,
	PresetFormOverrideField,
	PresetFormOverridesResponse,
	TagUsageRef,
	ModelRecommendation,
	ModelRecommendationSource,
	ModelDownloadStatus,
	PromptTabSessionData,
	SessionData,
	ModeBasedSessionData,
	Session,
	SaveSessionRequest,
	UpdateSessionRequest,
	SessionVersionSummary,
	SessionVersionDetail,
	PhrasebookStateFilter,
	PhrasebookCategory,
	PhrasebookValue,
	PhrasebookSearchResult,
	GeneratePreviewRequest,
	GeneratePreviewResult,
	ChatMessageResponse,
	ChatMessagesPageResponse,
	ChatSessionResponse,
	ChatSessionWithMessagesResponse,
	SendChatMessageResponse,
	ToolExecution,
	DocItem,
	DocSection,
	DocTree,
	DocContent
} from '$lib/types/api';
import { createPresetsApi } from './presets';
import { createGenerationsApi } from './generations';
import { createCollectionsApi } from './collections';
import { createSessionsApi } from './sessions';
import { createModelsApi } from './models';
import { createStatsApi } from './stats';
import { createModelCollectionsApi } from './modelCollections';
import { createPhrasebookApi } from './phrasebook';
import { createChatApi } from './chat';
import { createLlmApi } from './llm';
import { createMediaApi } from './media';
import { createLibraryApi } from './library';
import { createPromptsApi } from './prompts';
import { createSegmentsApi } from './segments';
import { createDeveloperApi } from './developer';
import { createDocsApi } from './docs';
import { createPipesApi } from './pipes';
import { createNotificationsApi } from './notifications';
import { createAutomationsApi } from './automations';
import { createSetupApi } from './setup';
import { createAuthProvidersApi } from './authProviders';
import { createRecipesApi } from './recipes';
import { createRecipeModesApi } from './recipeModes';
import { createApiKeysApi } from './apiKeys';
import { createKitsApi } from './kits';
import { createMcpToolsApi } from './mcpTools';
import { createMcpPushApi } from './mcpPush';
import { createSessionScriptsApi } from './sessionScripts';
import { createInspirationsApi } from './inspirations';
import { createFormulasApi } from './formulas';
import { createFiltersApi } from './filters';
import { createOrganizeApi } from './organize';
import { createTabDraftsApi } from './tabDrafts';
import { createNotesApi } from './notes';
import { createEditsApi } from './edits';
import { createEditorTasksApi } from './editorTasks';

const apiClient = new APIClient();

export const api = {
	// Auth + client methods
	login: apiClient.login.bind(apiClient),
	register: apiClient.register.bind(apiClient),
	getCurrentUser: apiClient.getCurrentUser.bind(apiClient),
	endMediaSession: apiClient.endMediaSession.bind(apiClient),
	changePassword: apiClient.changePassword.bind(apiClient),
	uploadAvatar: apiClient.uploadAvatar.bind(apiClient),
	deleteAvatar: apiClient.deleteAvatar.bind(apiClient),
	setAuthHeader: apiClient.setAuthHeader.bind(apiClient),
	clearAuth: apiClient.clearAuth.bind(apiClient),
	getToken: apiClient.getToken.bind(apiClient),
	getBaseURL: apiClient.getBaseURL.bind(apiClient),
	getClient: apiClient.getClient.bind(apiClient),
	setOnAuthExpired: apiClient.setOnAuthExpired.bind(apiClient),
	triggerAuthExpired: apiClient.triggerAuthExpired.bind(apiClient),
	setOnTokenRefreshed: apiClient.setOnTokenRefreshed.bind(apiClient),

	// Domain modules
	...createPresetsApi(apiClient.getClient()),
	...createGenerationsApi(apiClient.getClient()),
	...createCollectionsApi(apiClient.getClient()),
	...createSessionsApi(apiClient.getClient()),
	...createModelsApi(apiClient.getClient()),
	...createStatsApi(apiClient.getClient()),
	...createModelCollectionsApi(apiClient.getClient()),
	...createPhrasebookApi(apiClient.getClient()),
	...createChatApi(
		apiClient.getClient(),
		apiClient.getToken.bind(apiClient),
		apiClient.getBaseURL.bind(apiClient),
		apiClient.triggerAuthExpired.bind(apiClient)
	),
	...createLlmApi(apiClient.getClient()),
	...createMediaApi(apiClient.getClient(), apiClient.getBaseURL.bind(apiClient)),
	...createLibraryApi(apiClient.getClient()),
	...createPromptsApi(apiClient.getClient()),
	...createSegmentsApi(apiClient.getClient()),
	...createDeveloperApi(apiClient.getClient()),
	...createDocsApi(apiClient.getClient()),
	...createPipesApi(apiClient.getClient()),
	...createNotificationsApi(apiClient.getClient()),
	...createAutomationsApi(apiClient.getClient()),
	...createSetupApi(apiClient.getClient()),
	...createAuthProvidersApi(apiClient.getClient()),
	...createRecipesApi(apiClient.getClient()),
	...createRecipeModesApi(apiClient.getClient()),
	...createApiKeysApi(apiClient.getClient()),
	...createKitsApi(apiClient.getClient()),
	...createMcpToolsApi(apiClient.getClient()),
	...createMcpPushApi(apiClient.getClient()),
	...createSessionScriptsApi(apiClient.getClient()),
	...createInspirationsApi(apiClient.getClient()),
	...createFormulasApi(apiClient.getClient()),
	...createFiltersApi(apiClient.getClient()),
	...createOrganizeApi(apiClient.getClient()),
	...createTabDraftsApi(apiClient.getClient()),
	...createNotesApi(apiClient.getClient()),
	...createEditsApi(apiClient.getClient()),
	...createEditorTasksApi(apiClient.getClient())
};

export type { APIClient };
export type {
	SetupStatus,
	ReadinessArea,
	ReadinessStatus,
	ReadinessCheck,
	ReadinessReport,
	SetupRunStatus,
	SetupStepStatus,
	SetupRunAction,
	SetupStepAttempt,
	SetupRunStepView,
	SetupRun,
	SetupRecipe,
	SetupMachine,
	SetupMachineGpu,
	SetupMachineDisk,
	SetupConsentArtifact,
	SetupConsentRequest
} from './setup';
export type { LoginProvider, ExternalLoginToken } from './authProviders';
export type {
	RecipeSource,
	RecipeRunMode,
	RecipeSummary,
	RecipeStepView,
	RecipeArtifact,
	RecipePresetLink,
	RecipeSmoke,
	RecipeDetail,
	RecipeRun,
	RecipeStepKind
} from './recipes';
export type {
	ApiKey,
	ApiKeyScope,
	ApiKeyStatus,
	ApiKeyLimits,
	ApiKeyListing,
	ApiKeyCreated,
	ApiKeyCreateRequest,
	ApiKeyUpdateRequest,
	ApiKeyExpiryDays,
	ApiKeyEvent,
	ApiKeyEventsPage,
	AdminApiKey,
	AdminApiKeysPage,
	AdminApiKeysQuery,
	AdminKeyStatusFilter,
	AdminKeyCounts,
	UserKeyCounts,
	ApiKeyOwner,
	UserApiAccess
} from './apiKeys';
export type {
	McpTool,
	McpToolState,
	McpToolsLevel,
	McpToolsListing,
	McpToolsPolicy,
	McpToolsSummary,
	McpToolOverrides
} from './mcpTools';
export type {
	InspirationAuthor,
	InspirationMedia,
	InspirationParamPreview,
	InspirationDto,
	InspirationsListResult,
	InspirationsListQuery,
	InspirationParamsResult,
	InspirationComment,
	InspirationCollection
} from './inspirations';
