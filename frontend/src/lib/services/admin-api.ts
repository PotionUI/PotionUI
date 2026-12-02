import { api } from '$lib/services/api/index';
import type { APIResponse, PresetUninstallData } from '$lib/types/api';
import type { User } from '$lib/stores/auth';
import type { MessageUsage } from '$lib/types/chat';
import type {
	AdminToolsetEntry,
	LLMConfig,
	LLMProfile,
	LLMProfileOverrides,
	LLMProfileSchema
} from '$lib/types/llm';
import type { GenerationHistoryItem } from '$lib/types/history';
import type { CostSummary, GenerationCost } from '$lib/utils/cloudCost';

/**
 * Admin-specific API methods
 * These methods are only available to admin users
 */

// Admin API - Settings
export async function getSettings(): Promise<APIResponse<Record<string, unknown>>> {
	const response = await api.getClient().get('/api/settings');
	return response.data;
}

export async function updateSettings(settings: Record<string, unknown>): Promise<APIResponse> {
	const response = await api.getClient().put('/api/settings', settings);
	return response.data;
}

// Admin API - Thumbnail profiles
export type ThumbnailProfileName = 'compact' | 'balanced' | 'full';

export interface ThumbnailProfileSettings {
	sizes: string[];
	video_fps: number;
	video_seconds: number;
	video_quality: number;
	image_quality: number;
}

export interface ThumbnailProfile extends ThumbnailProfileSettings {
	estimated_bytes: number;
}

export type ThumbnailProfiles = Record<ThumbnailProfileName, ThumbnailProfile>;

export interface ThumbnailJobError {
	file_id: string;
	path: string;
	error: string;
}

export interface ThumbnailJob {
	id: string;
	status: 'running' | 'cancelling' | 'done' | 'failed' | 'cancelled';
	total: number;
	done: number;
	failed: number;
	current: string | null;
	started_at: string | null;
	finished_at: string | null;
	last_error: string | null;
	errors: ThumbnailJobError[];
}

export interface ThumbnailUsage {
	static_bytes: number;
	animated_bytes: number;
	total_bytes: number;
	measured_at: string;
}

export interface ThumbnailCounts {
	images: number;
	videos: number;
	uploads: number;
	stale: number;
}

export interface ThumbnailStats {
	settings: ThumbnailProfileSettings;
	profiles: ThumbnailProfiles;
	active_profile: ThumbnailProfileName | 'custom';
	counts: ThumbnailCounts;
	usage: ThumbnailUsage | null;
	job: ThumbnailJob | null;
}

export async function getThumbnailStats(): Promise<APIResponse<ThumbnailStats>> {
	const response = await api.getClient().get('/api/admin/thumbnails');
	return response.data;
}

export async function startThumbnailRegeneration(): Promise<APIResponse<ThumbnailJob>> {
	const response = await api.getClient().post('/api/admin/thumbnails/regenerate');
	return response.data;
}

export async function cancelThumbnailRegeneration(): Promise<APIResponse<ThumbnailJob>> {
	const response = await api.getClient().post('/api/admin/thumbnails/regenerate/cancel');
	return response.data;
}

export async function getThumbnailJob(): Promise<APIResponse<ThumbnailJob | null>> {
	const response = await api.getClient().get('/api/admin/thumbnails/job');
	return response.data;
}

// Admin API - Housekeeping
export interface HousekeepingSettings {
	tmp_retention_days: number;
	run_report_retention_days: number;
	llm_trace_retention_days: number;
}

export interface HousekeepingTmpResult {
	removed: number;
	bytes_freed: number;
	errors: string[];
}

export interface HousekeepingRowResult {
	rows_removed: number;
	errors: string[];
}

export interface HousekeepingRun {
	started_at: string;
	finished_at: string;
	tasks: {
		tmp: HousekeepingTmpResult;
		run_reports: HousekeepingRowResult;
		llm_traces: HousekeepingRowResult;
	};
	errors: string[];
}

export interface HousekeepingPreview {
	tmp: { files: number; bytes: number };
	run_reports: number;
	llm_traces: number;
}

export interface HousekeepingOverview {
	settings: HousekeepingSettings;
	running: boolean;
	last_run: HousekeepingRun | null;
	next_run_at: string | null;
	preview: HousekeepingPreview;
}

export async function getHousekeeping(): Promise<APIResponse<HousekeepingOverview>> {
	const response = await api.getClient().get('/api/admin/housekeeping');
	return response.data;
}

export async function runHousekeeping(): Promise<APIResponse<HousekeepingRun>> {
	const response = await api.getClient().post('/api/admin/housekeeping/run');
	return response.data;
}

export interface GenerationDeleteParams {
	older_than_days?: number;
	without_media?: boolean;
	statuses?: string;
	keep_favorites?: boolean;
}

export interface GenerationDeletePreview {
	count: number;
}

export interface GenerationDeleteSummary {
	deleted_count: number;
	files_deleted: number;
}

export async function previewHousekeepingGenerations(
	params: GenerationDeleteParams
): Promise<APIResponse<GenerationDeletePreview>> {
	const response = await api.getClient().get('/api/admin/housekeeping/generations/preview', { params });
	return response.data;
}

export async function deleteHousekeepingGenerations(
	params: GenerationDeleteParams
): Promise<APIResponse<GenerationDeleteSummary>> {
	const response = await api.getClient().delete('/api/admin/housekeeping/generations', { params });
	return response.data;
}

// Admin API - Backups
export type BackupTier = 'config' | 'media' | 'all';

export interface BackupSettings {
	destination: string;
	retention: number;
	default_tier: BackupTier;
}

export interface BackupArchive {
	name: string;
	path: string;
	bytes: number;
	created_at: string | null;
	tier: string | null;
	tiers: string[];
	app_version: string | null;
	migration_head: string | null;
	readable: boolean;
}

export interface BackupJob {
	id: string;
	status: 'running' | 'done' | 'failed';
	tier: string;
	started_at: string;
	finished_at: string | null;
	archive: string | null;
	bytes: number;
	mirror: Record<string, unknown> | null;
	last_error: string | null;
}

export interface BackupMirror {
	last_synced: string | null;
	day_count: number;
	bytes: number;
}

export interface BackupLastRun {
	time: string | null;
	bytes: number;
	tier: string | null;
}

export interface BackupOverview {
	settings: BackupSettings;
	destination_abs: string;
	/** The destination directory is on disk right now. */
	exists: boolean;
	/** The destination is writable, or does not exist yet but its nearest
	 * existing ancestor is - so the first backup can create it. */
	writable: boolean;
	archives: BackupArchive[];
	mirror: BackupMirror | null;
	last_backup: BackupLastRun | null;
	cron_line: string;
	job: BackupJob | null;
}

export async function getBackups(): Promise<APIResponse<BackupOverview>> {
	const response = await api.getClient().get('/api/admin/backups');
	return response.data;
}

export async function runBackup(tier: string): Promise<APIResponse<BackupJob>> {
	const response = await api.getClient().post('/api/admin/backups/run', { tier });
	return response.data;
}

export async function getBackupJob(): Promise<APIResponse<BackupJob | null>> {
	const response = await api.getClient().get('/api/admin/backups/job');
	return response.data;
}

export async function deleteBackup(name: string): Promise<APIResponse> {
	const response = await api.getClient().delete(`/api/admin/backups/${encodeURIComponent(name)}`);
	return response.data;
}

// Admin API - Server log tail
export type LogLevel = 'DEBUG' | 'INFO' | 'WARNING' | 'ERROR' | 'CRITICAL';

export interface LogEntry {
	ts: string;
	level: string;
	logger: string;
	message: string;
}

export interface LogTail {
	lines: LogEntry[];
	truncated: boolean;
	/** Absolute path of the log file, or null when file logging is off or it
	 * hasn't been created yet. */
	file: string | null;
	size_bytes: number;
}

export async function getLogTail(lines: number, level?: LogLevel): Promise<APIResponse<LogTail>> {
	const response = await api.getClient().get('/api/admin/logs/tail', { params: { lines, level } });
	return response.data;
}

// Admin API - Semantic search / media indexing model status
export interface ActiveModelDownload {
	id: string;
	status: 'pending' | 'downloading' | 'paused';
	progress: number;
	downloaded_bytes: number;
	total_bytes: number | null;
	speed_bytes_per_sec: number | null;
}

export interface LocalModelFetchStatus {
	present: boolean;
	path: string;
	size: number | null;
	/** Resident in memory right now - distinct from `present` (on-disk). A
	 * lifecycle-managed model can be on disk and evicted, so `present` alone
	 * cannot answer "will the next request need to reload it first". */
	loaded: boolean;
	active_download: ActiveModelDownload | null;
}

export async function getPromptEmbeddingStatus(
	modelName?: string
): Promise<APIResponse<LocalModelFetchStatus>> {
	const response = await api
		.getClient()
		.get('/api/prompts/embedding-status', { params: modelName ? { model_name: modelName } : undefined });
	return response.data;
}

export async function getMediaModelsStatus(options?: {
	taggerModel?: string;
	visionModel?: string;
}): Promise<APIResponse<{ tagger: LocalModelFetchStatus; vision: LocalModelFetchStatus }>> {
	const params: Record<string, string> = {};
	if (options?.taggerModel) params.tagger_model = options.taggerModel;
	if (options?.visionModel) params.vision_model = options.visionModel;
	const response = await api.getClient().get('/api/media-index/models-status', { params });
	return response.data;
}

export async function getContentSafetyStatus(): Promise<
	APIResponse<import('$lib/contentSafety/policy').ContentSafetyStatus>
> {
	const response = await api.getClient().get('/api/content-safety/status');
	return response.data;
}

// Admin API - Users
export async function getUsers(): Promise<APIResponse<User[]>> {
	const response = await api.getClient().get('/api/users');
	return response.data;
}

export async function createUser(userData: {
	username: string;
	email: string;
	password: string;
	account_type: string;
}): Promise<APIResponse> {
	const response = await api.getClient().post('/api/users', userData);
	return response.data;
}

export async function updateUser(
	userId: string,
	userData: Partial<{
		username: string;
		email: string;
		password: string;
		account_type: string;
	}>
): Promise<APIResponse> {
	const response = await api.getClient().put(`/api/users/${userId}`, userData);
	return response.data;
}

export async function deleteUser(userId: string): Promise<APIResponse> {
	const response = await api.getClient().delete(`/api/users/${userId}`);
	return response.data;
}

// Admin API - LLM Assignments
export async function getUserLLMAssignments(
	userId: string
): Promise<APIResponse<{ user_id: string; llm_configs: LLMConfig[] }>> {
	const response = await api.getClient().get(`/api/llm/user-assignments/${userId}`);
	return response.data;
}

export async function assignLLMToUser(userId: string, llmConfigId: string): Promise<APIResponse> {
	const response = await api.getClient().post(`/api/llm/user-assignments`, {
		user_id: userId,
		llm_config_id: llmConfigId
	});
	return response.data;
}

export async function unassignLLMFromUser(
	userId: string,
	llmConfigId: string
): Promise<APIResponse> {
	const response = await api.getClient().delete(
		`/api/llm/user-assignments/${userId}/${llmConfigId}`
	);
	return response.data;
}

export async function getLLMConfigAssignments(
	llmConfigId: string
): Promise<APIResponse<{ llm_config_id: string; assignments: { user_id: string }[] }>> {
	const response = await api.getClient().get(`/api/llm/configurations/${llmConfigId}/assignments`);
	return response.data;
}

export async function getLLMAssignmentSummary(): Promise<APIResponse<AssignmentSummary>> {
	const response = await api.getClient().get('/api/llm/assignment-summary');
	return response.data;
}

// Admin API - Preset Assignments
export async function getPresetAssignments(
	presetId: string
): Promise<APIResponse<{ preset_db_id: string; assignments: PresetAssignment[] }>> {
	const response = await api.getClient().get(`/api/presets/${presetId}/assignments`);
	return response.data;
}

export async function assignPresetToUsers(
	presetId: string,
	userIds: string[]
): Promise<APIResponse> {
	const response = await api.getClient().post(`/api/presets/${presetId}/assign`, {
		user_ids: userIds
	});
	return response.data;
}

export async function unassignPresetFromUser(
	presetId: string,
	userId: string
): Promise<APIResponse> {
	const response = await api.getClient().post(
		`/api/presets/${presetId}/unassign/${userId}`
	);
	return response.data;
}

// Admin API - Model Assignment Summary
export interface AssignmentSummaryEntry {
	assignment_count: number;
	group_count: number;
}

export type AssignmentSummary = Record<string, AssignmentSummaryEntry>;

export interface ModelUserAssignment {
	user_id: string;
	model_id: string;
	assigned_at?: string;
}

export async function getModelAssignments(
	modelId: string
): Promise<APIResponse<{ model_id: string; assignments: ModelUserAssignment[] }>> {
	const response = await api.getClient().get(`/api/models/${modelId}/assignments`);
	return response.data;
}

export async function getModelAssignmentSummary(): Promise<APIResponse<AssignmentSummary>> {
	const response = await api.getClient().get('/api/models/assignment-summary');
	return response.data;
}

// Admin API - Presets Management
export async function installPreset(presetId: string): Promise<APIResponse> {
	const response = await api.getClient().post(`/api/presets/${presetId}/install`);
	return response.data;
}

export async function uninstallPreset(presetId: string): Promise<APIResponse<PresetUninstallData>> {
	const response = await api.getClient().post(`/api/presets/${presetId}/uninstall`);
	return response.data;
}

// Admin API - LLM Configurations
export async function createLLMConfiguration(configData: {
	name: string;
	type: string;
	model: string;
	api_key?: string;
	base_url?: string;
	enabled: boolean;
}): Promise<APIResponse> {
	const response = await api.getClient().post('/api/llm/configurations', configData);
	return response.data;
}

export async function updateLLMConfiguration(
	configId: string,
	configData: Partial<{
		name: string;
		type: string;
		model: string;
		api_key?: string;
		base_url?: string;
		enabled: boolean;
	}>
): Promise<APIResponse> {
	const response = await api.getClient().put(
		`/api/llm/configurations/${configId}`,
		configData
	);
	return response.data;
}

export async function deleteLLMConfiguration(configId: string): Promise<APIResponse> {
	const response = await api.getClient().delete(`/api/llm/configurations/${configId}`);
	return response.data;
}

export async function getLLMProfile(configId: string): Promise<APIResponse<LLMProfile>> {
	const response = await api.getClient().get(`/api/llm/configurations/${configId}/profile`);
	return response.data;
}

export async function getLLMProfileSchema(): Promise<APIResponse<LLMProfileSchema>> {
	const response = await api.getClient().get('/api/llm/profile/schema');
	return response.data;
}

export async function updateLLMProfile(
	configId: string,
	overrides: LLMProfileOverrides
): Promise<APIResponse<LLMProfile>> {
	const response = await api.getClient().put(`/api/llm/configurations/${configId}/profile`, { overrides });
	return response.data;
}

export async function refreshLLMProfile(configId: string): Promise<APIResponse<LLMProfile>> {
	const response = await api.getClient().post(`/api/llm/configurations/${configId}/profile/refresh`);
	return response.data;
}

// Admin API - User Groups
export async function getUserGroups(): Promise<APIResponse<UserGroup[]>> {
	const response = await api.getClient().get('/api/user-groups');
	return response.data;
}

export async function createUserGroup(data: {
	name: string;
	description?: string;
	content_policy?: string | null;
}): Promise<APIResponse> {
	const response = await api.getClient().post('/api/user-groups', data);
	return response.data;
}

export async function updateUserGroup(
	groupId: string,
	data: { name?: string; description?: string; content_policy?: string | null }
): Promise<APIResponse> {
	const response = await api.getClient().put(`/api/user-groups/${groupId}`, data);
	return response.data;
}

export async function deleteUserGroup(groupId: string): Promise<APIResponse> {
	const response = await api.getClient().delete(`/api/user-groups/${groupId}`);
	return response.data;
}

export async function getGroupMembers(groupId: string): Promise<APIResponse<UserGroupMember[]>> {
	const response = await api.getClient().get(`/api/user-groups/${groupId}/members`);
	return response.data;
}

export async function addUsersToGroup(
	groupId: string,
	userIds: string[]
): Promise<APIResponse> {
	const response = await api.getClient().post(`/api/user-groups/${groupId}/members`, {
		user_ids: userIds
	});
	return response.data;
}

export async function removeUserFromGroup(
	groupId: string,
	userId: string
): Promise<APIResponse> {
	const response = await api.getClient().delete(
		`/api/user-groups/${groupId}/members/${userId}`
	);
	return response.data;
}

export async function getGroupPresets(groupId: string): Promise<APIResponse<GroupPreset[]>> {
	const response = await api.getClient().get(`/api/user-groups/${groupId}/presets`);
	return response.data;
}

export async function assignPresetsToGroup(
	groupId: string,
	presetIds: string[]
): Promise<APIResponse> {
	const response = await api.getClient().post(`/api/user-groups/${groupId}/presets`, {
		preset_ids: presetIds
	});
	return response.data;
}

export async function unassignPresetFromGroup(
	groupId: string,
	presetId: string
): Promise<APIResponse> {
	const response = await api.getClient().delete(
		`/api/user-groups/${groupId}/presets/${presetId}`
	);
	return response.data;
}

export async function getGroupLLMs(groupId: string): Promise<APIResponse<GroupLLM[]>> {
	const response = await api.getClient().get(`/api/user-groups/${groupId}/llms`);
	return response.data;
}

export async function assignLLMsToGroup(
	groupId: string,
	llmConfigIds: string[]
): Promise<APIResponse> {
	const response = await api.getClient().post(`/api/user-groups/${groupId}/llms`, {
		llm_config_ids: llmConfigIds
	});
	return response.data;
}

export async function unassignLLMFromGroup(
	groupId: string,
	llmConfigId: string
): Promise<APIResponse> {
	const response = await api.getClient().delete(
		`/api/user-groups/${groupId}/llms/${llmConfigId}`
	);
	return response.data;
}

export async function assignModelToUser(userId: string, modelId: string): Promise<APIResponse> {
	const response = await api.getClient().post(`/api/models/user-assignments`, {
		user_id: userId,
		model_id: modelId
	});
	return response.data;
}

export async function unassignModelFromUser(
	userId: string,
	modelId: string
): Promise<APIResponse> {
	const response = await api.getClient().delete(
		`/api/models/user-assignments/${userId}/${modelId}`
	);
	return response.data;
}

// Admin API - Group-Model Assignments
export async function getGroupModels(groupId: string): Promise<APIResponse<GroupModel[]>> {
	const response = await api.getClient().get(`/api/user-groups/${groupId}/models`);
	return response.data;
}

export async function assignModelsToGroup(
	groupId: string,
	modelIds: string[]
): Promise<APIResponse> {
	const response = await api.getClient().post(`/api/user-groups/${groupId}/models`, {
		model_ids: modelIds
	});
	return response.data;
}

export async function unassignModelFromGroup(
	groupId: string,
	modelId: string
): Promise<APIResponse> {
	const response = await api.getClient().delete(
		`/api/user-groups/${groupId}/models/${modelId}`
	);
	return response.data;
}

// ========== User/Group Assignment Types ==========

export interface UserGroup {
	id: string;
	name: string;
	description?: string;
	created_at?: string;
	updated_at?: string;
	member_count?: number;
	preset_count?: number;
	llm_count?: number;
	model_count?: number;
	/** True for the built-in ALL_USERS/ALL_ADMINS groups — hide/disable delete for these. */
	is_system?: boolean;
	content_policy?: 'allowed' | 'blur' | 'blocked' | null;
	restricted?: boolean;
}

export interface UserGroupMember {
	id: string;
	group_id: string;
	user_id: string;
	assigned_at?: string;
	updated_at?: string;
}

export interface PresetAssignment {
	user_id: string;
	/** Installed `presets.id` foreign key; compare with `PresetInfo.preset_db_id`. */
	preset_id: string;
	assigned_at?: string;
}

export interface ModelAssignment {
	model_id: string;
	model_name?: string;
	model_type?: string;
	assigned_at?: string;
}

export interface GroupPreset {
	id: string;
	group_id: string;
	/** Installed `presets.id` foreign key; mutations still accept the public preset ID. */
	preset_id: string;
	assigned_at?: string;
	updated_at?: string;
}

export interface GroupLLM {
	id: string;
	group_id: string;
	llm_config_id: string;
	assigned_at?: string;
	updated_at?: string;
}

export interface GroupModel {
	id: string;
	group_id: string;
	model_id: string;
	assigned_at?: string;
	updated_at?: string;
}

// ========== Backend API ==========

/** One configuration field an engine declares for itself. */
export interface EngineField {
	name: string;
	label: string;
	type: 'string' | 'number' | 'boolean';
	required: boolean;
	default: string | number | boolean | null;
	description: string | null;
	/** Render as a password input. */
	secret: boolean;
	/** When present, render a <select> over these choices instead of a free input. */
	options: (string | number)[] | null;
}

/**
 * One registered DRIVER as described by the server — not deduped by engine.
 * An engine with more than one driver (`native`: `native.local`, always-present
 * and singleton; `native.remote`, user-creatable) reports one descriptor per
 * driver, each with its own fields, since `driver` — not `engine` — is what
 * `createBackend` must key an engine-only-registration bypass on and what a
 * backend row's own `fields` lookup must match. Engines are an open set —
 * `native` is built in, others come from plugins — so nothing in the frontend
 * may hardcode an engine name or assume which fields a driver needs.
 */
export interface EngineDescriptor {
	engine: string;
	driver: string;
	label: string;
	/** Exactly one backend, auto-provisioned; never offered in the create form. */
	singleton: boolean;
	/** Server-computed `!singleton`, reported explicitly so the frontend never re-derives it. */
	creatable: boolean;
	timeout_seconds: number;
	fields: EngineField[];
}

/**
 * An admin-only operation a backend declares on itself (e.g. the native
 * engine's "Clear VRAM" / "Restart Backend"). The frontend never hardcodes
 * what any engine can do - it only renders what `Backend.quick_actions`
 * returns and POSTs to `endpoint`. `poll_health_after` means the action is
 * expected to interrupt the connection (e.g. a restart); the caller should
 * poll GET /health until the app responds again before refreshing state.
 */
export interface BackendQuickAction {
	id: string;
	label: string;
	icon: string;
	endpoint: string;
	method: string;
	confirm?: string;
	danger?: boolean;
	poll_health_after?: boolean;
}

export interface Backend {
	id: string;
	name: string;
	engine: string;
	/** Which registered implementation this row uses — see `EngineDescriptor`.
	 * Defaults to `engine` server-side, so always present. */
	driver: string;
	enabled: boolean;
	is_default: boolean;
	priority: number;
	timeout_seconds: number;
	/** 'fifo' (arrival order) or 'fair' (round-robins users, prefers the
	 * loaded model up to the allowance) — see docs/backends.md "Scheduling
	 * policy". */
	scheduling_policy: string;
	/** Fair policy only: consecutive same-model jobs allowed before yielding
	 * to a waiting job for a different model. */
	scheduling_max_consecutive_same_model: number;
	/** Whether this backend has everything it needs to actually run (see
	 * `BaseBackendConfig.is_configured`) — distinct from `enabled`. A
	 * `native.remote` backend can be saved with no worker connected yet;
	 * every other driver is always configured. */
	configured: boolean;
	quick_actions?: BackendQuickAction[];
	/** Engine-specific settings, flat. Which keys exist depends on the engine. */
	[key: string]: unknown;
}

export interface BackendHealth {
	backend_id: string;
	backend_name: string;
	backend_engine: string;
	enabled: boolean;
	health: {
		status: string;
		error?: string;
		message?: string;
	};
}

// List all backends
export async function getBackends(): Promise<APIResponse<Backend[]>> {
	const response = await api.getClient().get('/api/backends');
	return response.data;
}

// Get enabled backends
export async function getEnabledBackends(): Promise<APIResponse<Backend[]>> {
	const response = await api.getClient().get('/api/backends/enabled');
	return response.data;
}

// Set a backend as the default for its engine
export async function setDefaultBackend(backendId: string): Promise<APIResponse<Backend>> {
	const response = await api.getClient().post(`/api/backends/${backendId}/set-default`);
	return response.data;
}

// Create backend
export async function createBackend(backendData: Partial<Backend>): Promise<APIResponse<Backend>> {
	const response = await api.getClient().post('/api/backends', backendData);
	return response.data;
}

// Update backend
export async function updateBackend(backendId: string, backendData: Partial<Backend>): Promise<APIResponse<Backend>> {
	const response = await api.getClient().put(`/api/backends/${backendId}`, backendData);
	return response.data;
}

// Delete backend
export async function deleteBackend(backendId: string): Promise<APIResponse> {
	const response = await api.getClient().delete(`/api/backends/${backendId}`);
	return response.data;
}

// Test backend connection
export async function testBackend(backendId: string): Promise<APIResponse> {
	const response = await api.getClient().post(`/api/backends/${backendId}/test`);
	return response.data;
}

// Get all backends health
export async function getAllBackendsHealth(): Promise<APIResponse<BackendHealth[]>> {
	const response = await api.getClient().get('/api/backends/health');
	return response.data;
}

// Get supported backend engines (built-in + plugin-provided)
export async function getBackendEngines(): Promise<APIResponse<EngineDescriptor[]>> {
	const response = await api.getClient().get('/api/backends/engines');
	return response.data;
}

/** A filename that exists with different byte sizes on different backends (e.g. a quantised copy). */
export interface ModelSizeConflict {
	model_type: string;
	filename: string;
	known_size: number;
	reported_size: number;
	backend_id: string;
}

/** This backend's own copy hashes differently from the model's canonical digest - same
 *  identity, possibly even the same size, but different content. That row is excluded
 *  from routing until the file is re-synced and the backend re-indexed. */
export interface ModelDigestConflict {
	model_type: string;
	filename: string;
	known_digest: string;
	reported_digest: string;
	backend_id: string;
}

/** A file whose bytes are already indexed under another name or type (a copy in a
 *  second folder). `models.sha256` is unique, so the copy is skipped, not created. */
export interface ModelDuplicateContent {
	model_type: string;
	filename: string;
	ref: string;
	sha256: string;
	existing_model_type: string;
	existing_filename: string;
	existing_location: string;
}

export interface ModelTypeMismatch {
	model_type: string;
	filename: string;
	ref: string;
	existing_model_id: string;
	existing_model_type: string;
	existing_filename: string;
	backend_id: string;
}

export interface IndexModelsResult {
	backend_id: string;
	listed: number;
	created: number;
	matched: number;
	removed: number;
	size_conflicts: ModelSizeConflict[];
	digest_conflicts: ModelDigestConflict[];
	duplicates: ModelDuplicateContent[];
	ambiguous: string[];
	type_mismatches?: ModelTypeMismatch[];
}

// Index the models a backend can see (walk disk for native, query the server for ComfyUI, etc.)
export async function indexBackendModels(
	backendId: string
): Promise<APIResponse<IndexModelsResult>> {
	const response = await api.getClient().post(`/api/backends/${backendId}/index-models`);
	return response.data;
}

/** Per-backend model stats - from the last `indexBackendModels` run, not a live re-scan. */
export interface BackendStats {
	backend_id: string;
	indexed_models: number;
	total_size_bytes: number;
	total_size_gb: number;
	last_indexed_at: string | null;
}

export async function getBackendStats(backendId: string): Promise<APIResponse<BackendStats>> {
	const response = await api.getClient().get(`/api/backends/${backendId}/stats`);
	return response.data;
}

// ========== Backend Optimizations ==========

/** One requirement an optimization needs before it can be installed. */
export interface OptimizationRequirement {
	id: string;
	label: string;
	met: boolean;
	detail: string | null;
}

/** Server-reported hardware/toolchain state used to gate optimizations. */
export interface SystemProbeReport {
	cuda_available: boolean;
	compute_capability: [number, number] | null;
	gpu_name: string | null;
	gpu_vram_gb: number | null;
	torch_version: string;
	torch_cuda_version: string | null;
	nvcc_found: boolean;
	/** [major, minor], not a formatted string. */
	nvcc_version: [number, number] | null;
	nvcc_cuda_matches_torch: boolean;
	nvcc_source?: 'system' | 'venv' | null;
	gcc_found: boolean;
	python_h_found: boolean;
	sageattention_version: string | null;
	triton_version: string | null;
	flash_attn_version: string | null;
	xformers_version: string | null;
	active_backend: string;
	available_backends: string[];
}

/** Current install/activation state for one catalog optimization. */
export interface OptimizationStatus {
	opt_id: string;
	name: string;
	description: string;
	benefit: string;
	needs_restart: boolean;
	installed: boolean;
	installed_version: string | null;
	active: boolean;
	installable: boolean;
	requirements: OptimizationRequirement[];
}

export type EngineFlags = Record<string, boolean | string | number>;

export interface BackendOptimizations {
	system: SystemProbeReport;
	optimizations: OptimizationStatus[];
	pinned_backend: string | null;
	engine_flags: EngineFlags;
}

export interface OptimizationJobStatus {
	active: boolean;
	status?: 'running' | 'success' | 'failed' | 'cancelled';
	opt_id?: string;
	/** New lines since the requested offset, not the full log. */
	log?: string[];
	next_offset?: number;
	result?: { active_backend: string } | null;
	error?: string | null;
}

// Get system probe + optimization catalog status for a native backend
export async function getBackendOptimizations(
	backendId: string
): Promise<APIResponse<BackendOptimizations>> {
	const response = await api.getClient().get(`/api/backends/${backendId}/optimizations`);
	return response.data;
}

// Kick off (or report unmet requirements/busy for) installing one optimization
export async function installBackendOptimization(
	backendId: string,
	optId: string
): Promise<APIResponse<{ opt_id: string; status: string }>> {
	const response = await api
		.getClient()
		.post(`/api/backends/${backendId}/optimizations/${optId}/install`);
	return response.data;
}

// Poll the currently running (or last finished) install job, from a log offset
export async function getCurrentOptimizationJob(
	backendId: string,
	offset: number
): Promise<APIResponse<OptimizationJobStatus>> {
	const response = await api
		.getClient()
		.get(`/api/backends/${backendId}/optimizations/jobs/current`, { params: { offset } });
	return response.data;
}

// Cancel the currently running install job
export async function cancelCurrentOptimizationJob(
	backendId: string
): Promise<APIResponse<{ cancelled: boolean }>> {
	const response = await api
		.getClient()
		.post(`/api/backends/${backendId}/optimizations/jobs/current/cancel`);
	return response.data;
}

// Pin (or clear, via "auto") the attention backend used on the native engine
export async function setAttentionBackend(
	backendId: string,
	backend: 'auto' | 'sdpa' | 'sage' | 'sage2' | 'flash'
): Promise<APIResponse<{ pinned_backend: string | null; active_backend: string }>> {
	const response = await api
		.getClient()
		.put(`/api/backends/${backendId}/optimizations/attention-backend`, { backend });
	return response.data;
}

export async function getBackendEngineFlags(
	backendId: string
): Promise<APIResponse<{ engine_flags: EngineFlags; is_local: boolean }>> {
	const response = await api.getClient().get(`/api/backends/${backendId}/engine-flags`);
	return response.data;
}

export async function setEngineFlags(
	backendId: string,
	flags: EngineFlags
): Promise<APIResponse<{ engine_flags: EngineFlags }>> {
	const response = await api
		.getClient()
		.put(`/api/backends/${backendId}/optimizations/engine-flags`, { flags });
	return response.data;
}

// Restart the API process in place (os.execv) — used after installs that need_restart
export async function restartApp(): Promise<APIResponse> {
	const response = await api.getClient().post('/api/admin/restart');
	return response.data;
}

// Invoke one of a backend's self-described quick actions (Backend.quick_actions).
// Generic on purpose: the frontend doesn't know what any given action does,
// only that it's a method/endpoint pair the backend told it about.
export async function invokeBackendQuickAction(action: BackendQuickAction): Promise<APIResponse> {
	const method = action.method.toUpperCase();
	const client = api.getClient();
	const response =
		method === 'GET'
			? await client.get(action.endpoint)
			: method === 'PUT'
				? await client.put(action.endpoint)
				: method === 'DELETE'
					? await client.delete(action.endpoint)
					: await client.post(action.endpoint);
	return response.data;
}

/** One attention backend's measured result in a benchmark run. */
export interface AttentionBenchmarkResult {
	backend: string;
	ms: number | null;
	speedup: number | null;
	ok: boolean;
	error: string | null;
}

/** A synchronous attention-backend timing sweep for one native backend. */
export interface AttentionBenchmark {
	dtype: string;
	shape: number[];
	iterations: number;
	active_backend: string;
	results: AttentionBenchmarkResult[];
}

// Run a synchronous attention-backend timing sweep (~5-15s)
export async function runOptimizationBenchmark(
	backendId: string
): Promise<APIResponse<AttentionBenchmark>> {
	const response = await api
		.getClient()
		.post(`/api/backends/${backendId}/optimizations/benchmark`);
	return response.data;
}

// ========== Chat Session Debug Viewer ==========

/** One row of the admin session list (`GET /api/chat/admin/sessions`). */
export interface AdminChatSessionSummary {
	id: string;
	user_id: string;
	mode: string;
	name: string | null;
	status: string;
	llm_config_id: string | null;
	created_at: string;
	updated_at: string;
	username: string;
	email: string;
	message_count: number;
}

export interface AdminChatSessionsResult {
	sessions: AdminChatSessionSummary[];
	total: number;
	limit: number;
	offset: number;
	/** Whether the `chat_llm_call_tracing` setting is currently enabled. */
	tracing_enabled: boolean;
}

/** One tool call recorded on an assistant message's `metadata.tool_executions`. */
export interface AdminChatToolExecution {
	tool_name: string;
	arguments: unknown;
	result: {
		success: boolean;
		data: unknown;
		error: string | null;
	};
	duration_ms: number;
	approval_status?: 'pending' | 'approved' | 'rejected' | 'failed' | 'expired' | null;
}

/** One timed step in a `behavior_trace` manifest's `steps[]`. */
export interface AdminChatBehaviorStep {
	step: string;
	duration_ms: number;
}

/**
 * The per-message behavior-trace manifest persisted on
 * `metadata.behavior_trace` (see `_build_behavior_trace` in
 * `src/features/chat/conversation.py`). Present for assistant messages sent
 * after the tracing feature landed; older messages won't have it.
 */
export interface AdminChatBehaviorTrace {
	version: number;
	mode: string | null;
	system_prompt_source: string;
	resources: { uri: string; type: string }[];
	memory: { note_ids?: string[]; by_scope?: Record<string, unknown> } | Record<string, unknown>;
	pre_chat_actions: string[];
	tools_used: string[];
	token_counts: { prompt: number | null; completion: number | null };
	steps: AdminChatBehaviorStep[];
	history?: { messages_sent: number; messages_total: number; truncated: boolean };
}

/** Rich metadata attached to an assistant message (`message.metadata`). */
export interface AdminChatMessageMetadata {
	model?: string;
	tokens_used?: number | null;
	prompt_tokens?: number | null;
	completion_tokens?: number | null;
	tool_executions?: AdminChatToolExecution[];
	behavior_trace?: AdminChatBehaviorTrace;
	[key: string]: unknown;
}

/** A message within a session, as returned by the admin detail endpoint. */
export interface AdminChatMessage {
	id: string;
	session_id: string;
	role: 'user' | 'assistant';
	content: string;
	parsed_content: unknown;
	created_at: string;
	tokens_used: number | null;
	prompt_tokens: number | null;
	completion_tokens: number | null;
	tool_executions: unknown;
	metadata: AdminChatMessageMetadata | null;
}

export interface AdminChatSessionDetail extends AdminChatSessionSummary {
	original_text: string | null;
	title_generated: boolean;
	closed_at: string | null;
	metadata: unknown;
	messages: AdminChatMessage[];
}

/** One request message in the exact array sent to the LLM provider. */
export interface AdminChatTraceMessage {
	role: string;
	content: unknown;
	tool_calls?: unknown;
	tool_call_id?: string;
	name?: string;
}

/** One LLM call made during a chat turn (`chat_call_traces` row). */
export interface AdminChatCallTrace {
	id: string;
	session_id: string;
	user_id: string | null;
	/** Groups this trace onto a message; null = not yet attributed (e.g. title generation). */
	message_id: string | null;
	purpose: 'chat' | 'chat_tools' | 'title' | (string & {});
	iteration: number;
	provider: string;
	model: string;
	request_system: string | null;
	request_messages: AdminChatTraceMessage[];
	request_params: Record<string, unknown>;
	request_tools: string[] | null;
	response_text: string | null;
	response_tool_calls: unknown[] | null;
	prompt_tokens: number | null;
	completion_tokens: number | null;
	adapter?: string | null;
	request_body?: unknown;
	response_raw?: string | null;
	usage?: MessageUsage | null;
	cost?: number | null;
	duration_ms: number;
	created_at: string;
}

export interface AdminChatSessionDetailResult {
	session: AdminChatSessionDetail;
	traces: AdminChatCallTrace[];
}

export async function getAdminChatSessions(
	search?: string,
	limit = 20,
	offset = 0
): Promise<APIResponse<AdminChatSessionsResult>> {
	const response = await api.getClient().get('/api/chat/admin/sessions', {
		params: { search: search || undefined, limit, offset }
	});
	return response.data;
}

export async function getAdminChatSessionDetail(
	sessionId: string
): Promise<APIResponse<AdminChatSessionDetailResult>> {
	const response = await api.getClient().get(`/api/chat/admin/sessions/${sessionId}`);
	return response.data;
}

export async function clearAdminChatSessions(): Promise<APIResponse<{ deleted: number }>> {
	const response = await api.getClient().delete('/api/chat/admin/sessions');
	return response.data;
}

export interface AdminBulkDeleteChatSessionsResult {
	deleted_count: number;
	failed_count: number;
	failed_ids: string[];
}

export async function adminBulkDeleteChatSessions(
	sessionIds: string[]
): Promise<APIResponse<AdminBulkDeleteChatSessionsResult>> {
	const response = await api.getClient().post('/api/chat/admin/sessions/bulk-delete', {
		session_ids: sessionIds
	});
	return response.data;
}

export async function clearChatCallTraces(
	sessionId?: string
): Promise<APIResponse<{ deleted: number }>> {
	const response = await api.getClient().delete('/api/chat/admin/traces', {
		params: sessionId ? { session_id: sessionId } : undefined
	});
	return response.data;
}

// ========== Global Generation History (admin) ==========

/** One row of the admin generations list (`GET /api/admin/generations`) - the
 *  same shape `getGenerationHistory` returns, plus the owner and whether a
 *  persisted run report exists to drill into. */
export interface AdminGenerationListItem extends GenerationHistoryItem {
	user_id: string;
	has_run_report: boolean;
	cost?: CostSummary | null;
}

export interface AdminGenerationsResult {
	generations: AdminGenerationListItem[];
	total: number;
}

/** One status update recorded during the run (`run_report.status_history[]`). */
export interface RunReportStatusEntry {
	at: string;
	pipe_id: string | number | null;
	step: string;
	message: string | null;
	progress: number;
}

/** Wall-clock bounds for one pipe's execution (`run_report.pipe_timers`). */
export interface RunReportPipeTimer {
	started_at: string | null;
	ended_at: string | null;
}

/** Why a recorded entry carries no payload (`omitted` on an artifact or a
 *  plugin output). `bytes` is the size the payload would have taken. */
export interface RunReportOmission {
	reason: 'item_bytes' | 'report_bytes' | 'unstorable_payload';
	bytes: number;
}

/** One artifact emitted during the run (`run_report.artifacts[]`).
 *  From schema 2 on, a binary value inside `artifact_data` is a reference
 *  (`RunReportMediaRef`) rather than inline base64; schema-1 reports still
 *  carry the payload and render unchanged. */
export interface RunReportArtifact {
	at: string;
	pipe_id: string | number | null;
	artifact_type: string;
	artifact_data: Record<string, unknown> | null;
	omitted?: RunReportOmission;
}

/** Latest message recorded for a plugin `generation.output` message type
 *  (`run_report.plugin_outputs`) - unlike the live `pluginOutputs` on
 *  `GenerationState`, this carries no `asset`, so the admin viewer can't
 *  resolve the plugin's live renderer component and falls back to a generic
 *  rendering. */
export interface RunReportPluginOutput {
	plugin_id: string;
	message: unknown;
	at: string;
	omitted?: RunReportOmission;
}

/** The persisted run report for one generation (`run_report_repository`),
 *  mirroring what the user-facing history drawer showed live during the run. */
export interface RunReport {
	schema_version: number;
	status_history: RunReportStatusEntry[];
	pipe_timers: Record<string, RunReportPipeTimer>;
	artifacts: RunReportArtifact[];
	plugin_outputs: Record<string, RunReportPluginOutput>;
	prompt_template: { positive: string; negative: string } | null;
	/** How many entries were recorded without their payload because it
	 *  exceeded the recorder's byte budget. */
	artifacts_omitted: number;
	plugin_outputs_omitted: number;
	/** Bytes the report itself holds, and bytes it holds by reference. */
	artifacts_bytes: number;
	stored_bytes: number;
}

export interface AdminGenerationDetailResult {
	generation: AdminGenerationListItem;
	/** Null for generations that predate run-report persistence. */
	run_report: RunReport | null;
	cost?: GenerationCost | null;
}

export interface AdminGenerationsParams {
	limit?: number;
	offset?: number;
	status?: string;
	category?: string;
	userId?: string;
	search?: string;
	createdFrom?: string;
	createdTo?: string;
	sortBy?: string;
	sortDir?: string;
}

export interface AdminQueueRunning {
	generation_id: string;
	backend_id: string | null;
	preset_id: string | null;
	tab_id: string | null;
	user_id: string | null;
	progress: number | null;
	current_step?: string | null;
	created_at: number | null;
	started_at: number | null;
}

export interface AdminQueuePending {
	generation_id: string;
	backend_id: string | null;
	preset_id: string | null;
	tab_id: string | null;
	user_id: string | null;
	queue_position: number;
	created_at: number | null;
}

export interface AdminGenerationQueue {
	pending: AdminQueuePending[];
	running: AdminQueueRunning[];
}

export async function getAdminGenerationQueue(): Promise<APIResponse<AdminGenerationQueue>> {
	const response = await api.getClient().get('/api/admin/generations/queue');
	return response.data;
}

export async function getAdminGenerations(
	params: AdminGenerationsParams = {}
): Promise<APIResponse<AdminGenerationsResult>> {
	const response = await api.getClient().get('/api/admin/generations', {
		params: {
			limit: params.limit,
			offset: params.offset,
			status: params.status || undefined,
			error_category: params.category || undefined,
			user_id: params.userId || undefined,
			search: params.search || undefined,
			created_from: params.createdFrom || undefined,
			created_to: params.createdTo || undefined,
			sort_by: params.sortBy || undefined,
			sort_dir: params.sortDir || undefined
		}
	});
	return response.data;
}

export interface GenerationFailureDetail {
	generation_id: string;
	error_id: string;
	error_code: string | null;
	message: string | null;
	hint: string | null;
	detail: string | null;
	failed_pipe_id: string | null;
	failed_pipe_name: string | null;
	failed_at_step: string | null;
	occurred_at: string | null;
}

export async function getGenerationFailure(
	generationId: string
): Promise<APIResponse<GenerationFailureDetail>> {
	const response = await api.getClient().get(`/api/generations/${generationId}/failure`);
	return response.data;
}

export async function getAdminGenerationDetail(
	generationId: string
): Promise<APIResponse<AdminGenerationDetailResult>> {
	const response = await api.getClient().get(`/api/admin/generations/${generationId}`);
	return response.data;
}

export interface AdminBulkDeleteGenerationsResult {
	deleted_count: number;
	failed_count: number;
	failed_ids: string[];
	total_files_deleted: number;
}

export async function adminBulkDeleteGenerations(
	generationIds: string[]
): Promise<APIResponse<AdminBulkDeleteGenerationsResult>> {
	const response = await api.getClient().post('/api/admin/generations/bulk-delete', {
		generation_ids: generationIds
	});
	return response.data;
}

// Admin API - MCP per-user access (global on/off is the `mcp_enabled` SYSTEM
// setting, via getSettings/updateSettings above)

export interface McpUserSetting {
	user_id: string;
	enabled: boolean;
}

export async function getMcpUserSetting(userId: string): Promise<APIResponse<McpUserSetting>> {
	const response = await api.getClient().get(`/api/mcp/admin/users/${userId}`);
	return response.data;
}

export async function setMcpUserSetting(
	userId: string,
	enabled: boolean
): Promise<APIResponse<McpUserSetting>> {
	const response = await api.getClient().put(`/api/mcp/admin/users/${userId}`, { enabled });
	return response.data;
}

// Admin API - Tool governance (per-LLM-config tool enable/lock, see
// /api/llm/configurations/{id}/toolset - the same tool can be enabled in one
// config and disabled in another)

export async function getAdminToolset(configId: string): Promise<APIResponse<AdminToolsetEntry[]>> {
	const response = await api.getClient().get(`/api/llm/configurations/${configId}/toolset`);
	return response.data;
}

export async function updateToolGovernance(
	configId: string,
	toolName: string,
	changes: { enabled?: boolean; locked?: boolean }
): Promise<APIResponse<{ name: string; enabled: boolean; locked: boolean }>> {
	const response = await api.getClient().put(`/api/llm/configurations/${configId}/toolset/${toolName}`, changes);
	return response.data;
}

// Admin API - Compute provisioning (rented remote GPUs, see
// src/features/provisioning). Core names no provider - the list of
// providers is always whatever `compute.register` plugins contributed.

export interface ComputeProvider {
	provider_id: string;
	label: string;
	/** An optional referral/signup link for this provider (e.g. RunPod's) and
	 * the note to show alongside it - both "" when the provider has none. */
	signup_url: string;
	signup_note: string;
}

/** One choice in a `select`-typed `ComputeField`. */
export type ComputeBadgeTone = 'neutral' | 'success' | 'warning' | 'danger' | 'info' | 'signal';

export interface ComputeFieldBadge {
	label: string;
	tone: ComputeBadgeTone;
}

export type ComputeColumnKind = 'text' | 'gb' | 'money_hr' | 'stock' | 'chips' | 'percent' | 'rate';

export type ComputeCellValue = string | number | boolean | string[] | null;

export interface ComputeFieldColumn {
	key: string;
	label: string;
	kind: ComputeColumnKind;
}

export interface ComputeFieldGroup {
	key: string;
	label: string;
	detail: string | null;
}

export interface ComputeFieldOption {
	value: string;
	label: string;
	detail: string | null;
	badges?: ComputeFieldBadge[];
	cells?: Record<string, ComputeCellValue>;
	group?: string;
}

/** One field a provider declares for its own `provision()` inputs — the
 * provisioning analogue of `EngineField`, self-described by the provider
 * rather than an engine. */
export interface ComputeField {
	key: string;
	label: string;
	type: 'text' | 'number' | 'select' | 'boolean';
	required: boolean;
	default: string | number | boolean | null;
	help_text: string | null;
	options: ComputeFieldOption[] | null;
	/** Keys of other fields whose value narrows this field's own `options`
	 * (e.g. `gpu_type_id` depends on `data_center_id`) — re-POST `fields`
	 * with the current `values` whenever one of these changes. */
	depends_on: string[];
	visible_when?: { key: string; equals: unknown } | null;
	min?: number | null;
	unit?: string | null;
	display?: 'offers';
	columns?: ComputeFieldColumn[];
	groups?: ComputeFieldGroup[];
	group?: 'mode' | 'filter' | 'storage' | 'advanced' | 'summary';
}

/** One entry in a `ProvisionedCompute` row's bring-up timeline (newest last, max 50). */
export interface ProvisionProgressEntry {
	stage: string;
	message: string;
	percent: number | null;
	at: string;
}

export interface ComputeFileProgress {
	name: string;
	state: 'pending' | 'active' | 'done' | 'failed';
	downloaded_bytes: number;
	total_bytes: number | null;
	speed_bytes_per_sec: number | null;
}

export interface ComputePackageProgress {
	total: number;
	finished: number;
	failed: number;
	downloaded_bytes: number;
	total_bytes: number | null;
	speed_bytes_per_sec: number | null;
	complete: boolean;
	files: ComputeFileProgress[];
}

export interface ProvisionedCompute {
	id: string;
	provider_id: string;
	handle: string;
	profile_name: string;
	status: string;
	backend_id: string | null;
	resource_ref: string | null;
	gpu_type_id: string | null;
	region: string | null;
	created_by: string | null;
	/** Reason behind `status`, or the latest bring-up progress message. */
	status_detail: string | null;
	/** ISO-8601 UTC — when the provider was last asked about this row. */
	status_checked_at: string | null;
	/** Bring-up timeline, newest last, max 50. */
	progress: ProvisionProgressEntry[];
	package_ids?: string[];
	created_at: string | null;
	updated_at: string | null;
	rental_type?: string | null;
	bid_price?: number | null;
	price_per_hour?: number | null;
	stopped_price_per_hour?: number | null;
	billing_rate?: number | null;
	started_at?: string | null;
	billed_since?: string | null;
	accrued_cost?: number | null;
	idle_stop_minutes?: number | null;
	idle_since?: string | null;
	idle_stop_at?: string | null;
	package_progress?: ComputePackageProgress | null;
}

export interface ProvisionComputeRequest {
	provider_id: string;
	/** Existing `native.remote` backend row this provision fills in — see
	 * `src.features.provisioning.operations.provision_compute`. Provisioning
	 * no longer mints a new backend row. */
	backend_id: string;
	/** Defaults server-side to the target backend's own name. */
	name?: string;
	values: Record<string, unknown>;
	package_ids?: string[];
	idle_stop_minutes?: number;
}

export async function getComputeProviders(): Promise<APIResponse<{ providers: ComputeProvider[] }>> {
	const response = await api.getClient().get('/api/admin/provisioning/providers');
	return response.data;
}

/** `values` is whatever the form has been filled in with so far (possibly
 * partial) — a provider whose descriptors declare `depends_on` uses it to
 * resolve a dependent field's options (e.g. narrowing `gpu_type_id` once
 * `data_center_id` is picked). */
export async function getProviderFields(
	providerId: string,
	values: Record<string, unknown> = {}
): Promise<APIResponse<{ fields: ComputeField[] }>> {
	const response = await api.getClient().post(`/api/admin/provisioning/providers/${providerId}/fields`, { values });
	return response.data;
}

export interface ComputeConnectionTest {
	ok: boolean;
	summary: string;
}

export async function testProviderConnection(providerId: string): Promise<APIResponse<ComputeConnectionTest>> {
	const response = await api.getClient().post(`/api/admin/provisioning/providers/${providerId}/test-connection`);
	return response.data;
}

export async function getProviderSettingOptions(
	providerId: string,
	settingName: string
): Promise<APIResponse<{ options: ComputeFieldOption[] }>> {
	const response = await api
		.getClient()
		.get(`/api/admin/provisioning/providers/${providerId}/settings/${encodeURIComponent(settingName)}/options`);
	return response.data;
}

export async function listProvisionedCompute(): Promise<APIResponse<{ items: ProvisionedCompute[] }>> {
	const response = await api.getClient().get('/api/admin/provisioning');
	return response.data;
}

/** 200 with the linked row, or a real 404 (no provisioned infrastructure for this backend) — callers
 * distinguish "not provisioned" from an error by catching the 404, not by `response.success`. */
export async function getProvisionedComputeByBackend(backendId: string): Promise<APIResponse<ProvisionedCompute>> {
	const response = await api.getClient().get(`/api/admin/provisioning/by-backend/${backendId}`);
	return response.data;
}

export async function provisionCompute(
	request: ProvisionComputeRequest
): Promise<APIResponse<ProvisionedCompute>> {
	const response = await api.getClient().post('/api/admin/provisioning', request);
	return response.data;
}

export interface RentComputeRequest {
	provider_id: string;
	name?: string;
	values: Record<string, unknown>;
	package_ids?: string[];
	idle_stop_minutes?: number;
}

export async function rentCompute(request: RentComputeRequest): Promise<APIResponse<ProvisionedCompute>> {
	const response = await api.getClient().post('/api/admin/provisioning/rent', request);
	return response.data;
}

export type ModelPackageItem =
	| { kind: 'mode'; preset_id: string; modes: string[] }
	| { kind: 'model'; model_id: string; url?: string }
	| { kind: 'link'; url: string; model_type: string; filename?: string; sha256?: string };

export interface PackageSizeTotals {
	size_bytes: number | null;
	files: number;
	complete: boolean;
}

export interface PackageItemSize extends PackageSizeTotals {
	by_gpu: Record<string, number | null>;
}

export interface PackageSizes extends PackageSizeTotals {
	by_gpu: Record<string, PackageSizeTotals>;
	item_sizes: PackageItemSize[];
}

export interface PackageRental {
	id: string;
	backend_id: string | null;
	profile_name: string;
	status: string;
}

export interface PackageSummary extends PackageSizes {
	used_by: PackageRental[];
}

export interface ModelPackage extends Partial<PackageSizes> {
	id: string;
	name: string;
	description: string;
	items: ModelPackageItem[];
	created_at: string | null;
	updated_at: string | null;
}

export interface ModelPackageInput {
	name: string;
	description?: string;
	items: ModelPackageItem[];
}

function unwrapEnvelope<T>(body: unknown): T {
	const record = body as { success?: boolean; data?: unknown };
	return (record && record.success !== undefined && record.data !== undefined ? record.data : body) as T;
}

export async function listModelPackages(): Promise<ModelPackage[]> {
	const response = await api.getClient().get('/api/admin/model-packages');
	return unwrapEnvelope<{ packages: ModelPackage[] }>(response.data).packages ?? [];
}

export async function createModelPackage(input: ModelPackageInput): Promise<ModelPackage> {
	const response = await api.getClient().post('/api/admin/model-packages', input);
	return unwrapEnvelope<ModelPackage>(response.data);
}

export async function updateModelPackage(packageId: string, input: ModelPackageInput): Promise<ModelPackage> {
	const response = await api.getClient().put(`/api/admin/model-packages/${encodeURIComponent(packageId)}`, input);
	return unwrapEnvelope<ModelPackage>(response.data);
}

export async function getModelPackageSummary(packageId: string): Promise<PackageSummary> {
	const response = await api.getClient().get(`/api/admin/model-packages/${encodeURIComponent(packageId)}/summary`);
	return unwrapEnvelope<PackageSummary>(response.data);
}

export async function deleteModelPackage(packageId: string): Promise<void> {
	await api.getClient().delete(`/api/admin/model-packages/${encodeURIComponent(packageId)}`);
}

export async function cloneProvisionedCompute(
	rowId: string,
	name?: string
): Promise<APIResponse<ProvisionedCompute>> {
	const response = await api.getClient().post(`/api/admin/provisioning/${rowId}/clone`, name ? { name } : {});
	return response.data;
}

/** Reconciles the row's status against the provider (not a cached read) - safe to poll. */
export async function refreshProvisionedComputeStatus(rowId: string): Promise<APIResponse<ProvisionedCompute>> {
	const response = await api.getClient().get(`/api/admin/provisioning/${rowId}`);
	return response.data;
}

export async function stopProvisionedCompute(rowId: string): Promise<APIResponse<ProvisionedCompute>> {
	const response = await api.getClient().post(`/api/admin/provisioning/${rowId}/stop`);
	return response.data;
}

/** Brings a stopped row back: returns at once with the row in `starting`; the
 * bring-up streams over `compute_status` like provisioning. A row that is not
 * startable (running, still being brought up, missing) is a real 409. */
export async function startProvisionedCompute(rowId: string): Promise<APIResponse<ProvisionedCompute>> {
	const response = await api.getClient().post(`/api/admin/provisioning/${rowId}/start`);
	return response.data;
}

export async function changeProvisionedComputeBid(
	rowId: string,
	price: number
): Promise<APIResponse<ProvisionedCompute>> {
	const response = await api.getClient().post(`/api/admin/provisioning/${rowId}/bid`, { price });
	return response.data;
}

export interface ComputeSpendTotals {
	today: number;
	month: number;
	currency: string;
}

export async function getComputeSpend(): Promise<APIResponse<ComputeSpendTotals>> {
	const response = await api.getClient().get('/api/admin/provisioning/spend');
	return response.data;
}

export async function setComputeIdleStop(
	rowId: string,
	minutes: number | null
): Promise<APIResponse<ProvisionedCompute>> {
	const response = await api
		.getClient()
		.put(`/api/admin/provisioning/${rowId}/idle-stop`, { idle_stop_minutes: minutes });
	return response.data;
}

export async function terminateProvisionedCompute(rowId: string): Promise<APIResponse<{ terminated: string }>> {
	const response = await api.getClient().post(`/api/admin/provisioning/${rowId}/terminate`);
	return response.data;
}

// ========== Remote Model Sync (native.remote backends only, see
// src/features/remote_execution/ops.py) - all routes 200 with success:false
// + error: "invalid_backend" | "worker_unreachable" on failure, never a
// thrown 4xx/5xx, so callers must check `response.success`, not just catch. ==========

export type RemoteModelSyncStatus = 'on_worker' | 'missing' | 'digest_mismatch';

export interface RemoteModelSyncRow {
	model_id: string;
	filename: string;
	model_type: string;
	size_bytes: number | null;
	status: RemoteModelSyncStatus;
	/** `<directory>/<filename>` - joined with `depot_dir` this is the exact
	 * path the worker looks for the file at (see `workerModelPath`). */
	relative_path: string;
}

/** Per-model outcome of a push request - `transfer_id` can be `null`
 * even on success (a push whose upload started before the server's own
 * registration-poll window closed); correlate progress by `relative_path`
 * (see `WorkerModelTransfer`), never by `transfer_id` alone. */
export interface ModelSyncTransferResult {
	model_id: string;
	transfer_id: string | null;
	error?: string;
}

export type WorkerTransferState = 'running' | 'completed' | 'failed';

export interface WorkerModelTransfer {
	id: string;
	kind: 'upload' | 'fetch';
	/** Ends with the model's filename - the only reliable join key back to a
	 * `RemoteModelSyncRow`, since `transfer_id` can be missing. */
	relative_path: string;
	total_bytes: number;
	received_bytes: number;
	state: WorkerTransferState;
	error: string | null;
}

export async function getRemoteModelSyncView(backendId: string): Promise<
	APIResponse<{
		/** Absolute posix path of the worker's model depot root, as the worker itself reports it. */
		/** `null` when the worker predates reporting its depot root. */
		depot_dir: string | null;
		/** model_type -> directory name under `depot_dir`, e.g. `{ checkpoint: 'checkpoints', lora: 'loras' }`. */
		layout: Record<string, string>;
		models: RemoteModelSyncRow[];
	}>
> {
	const response = await api.getClient().get(`/api/admin/remote-models/${backendId}`);
	return response.data;
}

export async function pushRemoteModels(
	backendId: string,
	modelIds: string[]
): Promise<APIResponse<{ transfers: ModelSyncTransferResult[] }>> {
	const response = await api
		.getClient()
		.post(`/api/admin/remote-models/${backendId}/push`, { model_ids: modelIds });
	return response.data;
}

export async function getRemoteModelTransfers(
	backendId: string
): Promise<APIResponse<{ transfers: WorkerModelTransfer[] }>> {
	const response = await api.getClient().get(`/api/admin/remote-models/${backendId}/transfers`);
	return response.data;
}

export interface CloudPriceLine {
	unit: string;
	usd: string;
	applies_to: string | null;
}

export interface CloudCatalogParam {
	name: string;
	kind: string;
	label: string;
	tasks: string[];
}

export interface CloudCatalogInput {
	role: string;
	modality: string;
	max_items: number;
	tasks: string[];
}

export interface CloudCatalogItem {
	slug: string;
	provider_model_id: string;
	label: string;
	vendor: string | null;
	description: string | null;
	tasks: string[];
	outputs: string[];
	enabled: boolean;
	suggested: boolean;
	available: boolean;
	missing_since: string | null;
	deprecated: boolean;
	deprecated_at: string | null;
	discovered_at: string | null;
	refreshed_at: string | null;
	enabled_at: string | null;
	model_id: string | null;
	max_outputs_per_job: number;
	typical_seconds: number | null;
	max_seconds: number | null;
	params: CloudCatalogParam[];
	inputs: CloudCatalogInput[];
	pricing: CloudPriceLine[];
}

export interface CloudCatalogSkipped {
	provider_model_id: string;
	problems: string[];
}

export interface CloudCatalogPage {
	backend_id: string;
	driver: string;
	total: number;
	limit: number;
	offset: number;
	provider: {
		key: string | null;
		label: string | null;
		data_notice: string;
		supports_cancel: boolean;
	};
	state: { refreshed_at: string | null; listed: number; skipped: CloudCatalogSkipped[] } | null;
	counts: { total: number; enabled: number; missing: number };
	items: CloudCatalogItem[];
}

export interface CloudCatalogQuery {
	task?: string;
	output?: string;
	enabled?: boolean;
	suggested?: boolean;
	search?: string;
	limit?: number;
	offset?: number;
}

export interface CloudCatalogRefreshResult {
	backend_id: string;
	refreshed_at: string | null;
	listed: number;
	accepted: number;
	created: number;
	vanished: string[];
	skipped: CloudCatalogSkipped[];
	index: unknown;
	empty: boolean;
	message: string | null;
}

export interface CloudCatalogToggleResult {
	backend_id: string;
	enabled: boolean;
	changed: string[];
	unchanged: string[];
	models: Record<string, string>;
	index: unknown;
}

export async function getCloudCatalog(
	backendId: string,
	query: CloudCatalogQuery = {}
): Promise<APIResponse<CloudCatalogPage>> {
	const params: Record<string, string | number | boolean> = {};
	if (query.task) params.task = query.task;
	if (query.output) params.output = query.output;
	if (query.enabled !== undefined) params.enabled = query.enabled;
	if (query.suggested !== undefined) params.suggested = query.suggested;
	if (query.search) params.search = query.search;
	if (query.limit !== undefined) params.limit = query.limit;
	if (query.offset !== undefined) params.offset = query.offset;
	const response = await api.getClient().get(`/api/cloud/backends/${backendId}/catalog`, { params });
	return response.data;
}

export async function refreshCloudCatalog(backendId: string): Promise<APIResponse<CloudCatalogRefreshResult>> {
	const response = await api.getClient().post(`/api/cloud/backends/${backendId}/catalog/refresh`);
	return response.data;
}

export async function setCloudCatalogEnabled(
	backendId: string,
	slugs: string[],
	enabled: boolean
): Promise<APIResponse<CloudCatalogToggleResult>> {
	const response = await api
		.getClient()
		.post(`/api/cloud/backends/${backendId}/catalog/${enabled ? 'enable' : 'disable'}`, { slugs });
	return response.data;
}

export interface CloudModelScopePreset {
	id: string;
	title: string | null;
	engine: string | null;
	driver: string | null;
	missing: boolean;
	compatible: boolean;
}

export interface CloudModelScope {
	model_id: string;
	slug: string;
	label: string;
	driver: string;
	scoped: boolean;
	preset_ids: string[];
	presets: CloudModelScopePreset[];
	candidates: { id: string; title: string }[];
}

export async function getCloudModelScope(modelId: string): Promise<APIResponse<CloudModelScope>> {
	const response = await api.getClient().get(`/api/cloud/models/${encodeURIComponent(modelId)}/scope`);
	return response.data;
}

export async function setCloudModelScope(modelId: string, presetIds: string[]): Promise<APIResponse<CloudModelScope>> {
	const response = await api
		.getClient()
		.put(`/api/cloud/models/${encodeURIComponent(modelId)}/scope`, { preset_ids: presetIds });
	return response.data;
}
