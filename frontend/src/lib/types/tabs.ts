import type { Segment } from '$lib/types/segments';
import type { AudioData } from '$lib/types/audio';
import type { VideoDirectorValue } from '$lib/types/videoDirector';
import type { MusicDirectorValue } from '$lib/types/musicDirector';
import type { VariablesMap, VariableRoll } from '$lib/utils/variableDefs';
import type { DirectorPredecessorRef } from '$lib/utils/directorInputIdentity';
import type { CompareConfig } from '$lib/generation/compare/types';

// LocalStorage key for tab persistence
export const TABS_STORAGE_KEY = 'potionui_tabs_state';

// Panel layout for the generate page: two panes (form | workbench+prompts) or
// three panes (form | prompts | workbench). Per-tab so each tab keeps its own
// arrangement, persisted to localStorage alongside the rest of the tab state.
export type GenerationLayoutMode = 'two' | 'three';

// Type for persisted tab state. Started as UI chrome only (layout, colors,
// which session a tab points at) on the theory that actual content always
// round-tripped through a saved session (see comments on `Tab` below
// this was wrong for a tab that was never saved as a session — the fields
// below let that content survive a reload too. Restored through the SAME
// `buildSessionRestoreTabPatch`-adjacent paths as a session load where one
// exists (`tabs.ts`'s `createTabsStore`), so a tab with a `selectedSessionId`
// still gets overwritten by the server's copy once `restoreTabSessions` runs
// — these fields are only load-bearing for the unsaved-tab path.
export interface TabOpenedFrom {
	generationId: string;
	kind: 'mcp' | 'editor' | 'chat' | null;
	label: string | null;
}

export interface PersistedGenerationTab {
	kind?: 'generation';
	id: string;
	name: string;
	selectedPreset: string | null;
	selectedMode: string | null;
	selectedVariant?: string | null;
	selectedSessionId: string | null;
	activeGenerationId: string | null;
	openedFrom?: TabOpenedFrom | null;
	/** Ids of generations this tab has enqueued (pending or running) — used to
	 *  rehydrate the queue via GET /api/generations/queue?tab_id= on reload. */
	queuedGenerationIds?: string[];
	autoTagIds?: string[];
	autoCollectionIds?: string[];
	/** Per-tab generation-outcome sound toggles; new tabs seed from the
	 *  global default in `$lib/utils/soundSettings`. */
	soundOnComplete?: boolean;
	soundOnError?: boolean;
	color?: string | null;
	layoutMode?: GenerationLayoutMode;
	promptPanelWidth?: number;
	/** See the matching field on `Tab` below (Video Director auto-widen). */
	promptPanelWidthBeforeDirector?: number;
	promptPanelWidthFolded?: number;
	positiveSegmentsCollapsed?: boolean;
	negativeSegmentsCollapsed?: boolean;
	/** Per-section fold state for `type: section` form fields; see the
	 *  matching field on `SessionData`/`Tab`. */
	sectionCollapsed?: Record<string, boolean>;
	compare?: CompareConfig;
	compareGridId?: string | null;
	workbenchMaxHeight?: string;
	/** Width of the floating workbench window, set from the inline
	 *  pane's measured width the first time it opens and from then on by the
	 *  window's own resize handles. See the matching field on `Tab` below. */
	workbenchFloatingWidth?: string;
	leftPanelWidth?: number;
	leftPanelCollapsed?: boolean;
	/** Whether the docked workbench pane is folded to its compact rail. See
	 *  the matching field on `Tab` below. */
	workbenchCollapsed?: boolean;
	// Content fields — the actual prompt/form state, persisted so an unsaved
	// tab survives a reload. `formData`/`variables` are sanitized on save
	// (see `sanitizeForPersistence` in tabPersistence.ts) to drop any
	// `data:`-URI string a field might hold, so no image/media blob ever
	// lands in localStorage.
	prompt?: string;
	negativePrompt?: string;
	promptSegments?: Segment[];
	negativePromptSegments?: Segment[];
	promptTabs?: PromptTabData[];
	activePromptTab?: number;
	promptRelay?: PromptRelayValue;
	videoDirector?: VideoDirectorValue;
	musicDirector?: MusicDirectorValue;
	formData?: Record<string, unknown>;
	modeStateByMode?: Record<string, ModeState>;
	seed?: number;
	/** See the matching fields on `Tab` below. */
	directorRuns?: Record<string, DirectorRunState>;
	directorRunLinks?: DirectorRunLinks;
}

export interface PersistedToolTab {
	kind: 'tool';
	id: string;
	name: string;
	color?: string | null;
	tool: string;
	source: MediaRef | null;
	state: unknown;
	run?: RunRef | null;
	activeTool?: string | null;
	dirty?: number;
	thumbnail?: string | null;
	renamed?: boolean;
	key?: string | null;
	status?: ToolTabStatus | null;
}

export type PersistedTab = PersistedGenerationTab | PersistedToolTab;

export interface PersistedTabsState {
	tabs: PersistedTab[];
	activeTabId: string;
	lastGenerationTabId?: string;
}

/**
 * Per-shot generation state for the Video Director console (PLAN.md §C W3).
 * One BACKEND generation can cover several shots at once -- a chain/H3 film
 * run submits the checked span as ONE request (`render.shot_ids`), so every
 * shot in that span shares this same record's `generationId` -- see
 * `directorRunLinks` below, which is how an incoming WebSocket message
 * (carrying only a `generation_id`, plus an optional `segment_id` naming the
 * currently-active shot within a multi-shot run) is routed back to the
 * shot(s) it belongs to.
 */
export interface DirectorRunState {
	generationId: string;
	status: 'queued' | 'generating' | 'done' | 'failed';
	/** 0..1, mirrors `ProgressData.progress` -- null before the first progress
	 *  update (cold model load) or once the run is no longer 'generating'. */
	progress: number | null;
	/** Client epoch ms when this run last resolved to 'done' -- persisted so
	 *  the row's `Done · <time>` readout survives a reload. */
	finishedAt: number | null;
	/** The output video's servable URL once 'done' -- becomes the row's thumb
	 *  in place of the shot's own keyframe/slate thumb. */
	posterUrl: string | null;
	/** Canonical shot input identity (see `directorShotInputIdentity` in
	 *  utils/directorInputIdentity.ts) of this shot's complete generation-
	 *  defining input -- its own object, resolved form_ref media, and the
	 *  film-level fields (prompt/negative/fps/shared media) that reach its
	 *  wire document -- captured at the moment this run was SUBMITTED (so it
	 *  reflects what was actually sent, not whatever the document drifts to
	 *  while the run is in flight). `deriveConsoleModel`'s stale-dependency
	 *  badge compares a PREDECESSOR shot's live, freshly-recomputed identity
	 *  against the predecessor's own stored value here -- never a shot's own
	 *  live identity against its own stored one. A value from the retired
	 *  `directorShotFingerprint` (no version prefix) or `null` reads as
	 *  incomplete -- see `hasVersionedShotIdentity`. */
	inputsHash: string | null;
	/** The predecessor generation/output this run actually consumed as its
	 *  input, when this shot depends on one (`directorPredecessorShotId`) --
	 *  see `DirectorPredecessorRef`'s own doc comment. `null`/absent means
	 *  either this shot has no predecessor, or (an old stored session) the
	 *  run predates this field; either way `deriveConsoleModel` can't confirm
	 *  the dependency is still satisfied and reports `unverified` rather than
	 *  `continuous`/`stale`. */
	predecessorRef?: DirectorPredecessorRef | null;
	reported?: boolean;
	outputPath?: string | null;
	flagged?: boolean;
	message?: string | null;
}

/** Maps a generation id back to the shot id(s) it covers -- see
 *  `DirectorRunState`'s doc comment. Populated at submit time (never derived
 *  from `directorRuns`, since several shots can share one `generationId`, an
 *  intentionally non-invertible-by-lookup mapping without it). Transient
 *  same tier as `directorRuns` (persisted with the tab so a reload can still
 *  route a resumed WebSocket subscription's messages, per `PersistedTab`
 *  below). */
export type DirectorRunLinks = Record<string, string[]>;

export interface ImageData {
	url: string;
	originalUrl?: string;
	derived?: boolean;
	label?: string | null;
	promptIndex?: number;
	promptText?: string;
	promptImage?: number;
	content_flagged?: boolean;
	seed?: number;
	resolution?: [number, number];
	sampler?: string;
	clip_skip?: number;
	cfg?: number;
	denoise?: number;
	step?: number;
}

export interface VideoData {
	url: string;
	originalUrl?: string;
	derived?: boolean;
	promptIndex?: number;
	promptText?: string;
	promptImage?: number;
	content_flagged?: boolean;
	duration?: number;
	fps?: number;
	resolution?: [number, number];
	seed?: number;
	sampler?: string;
	clip_skip?: number;
	cfg?: number;
	denoise?: number;
	step?: number;
	motion_strength?: number;
}

export interface MeshData {
	url: string;
	originalUrl?: string;
	file_type?: 'mesh';
	mesh_format?: string;
	mesh_name?: string;
	derived?: boolean;
	vertex_count?: number;
	face_count?: number;
	seed?: number;
}

export interface VectorData {
	url: string;
	originalUrl?: string;
	file_type?: 'vector';
	vector_format?: string;
	vector_name?: string;
	derived?: boolean;
	width?: number;
	height?: number;
	view_box?: [number, number, number, number];
	seed?: number;
}

export interface ProgressData {
	step: string;
	/** `null`/`undefined` means this stage hasn't reported a fraction yet (e.g. a cold model load) - render indeterminate, not 0%. */
	progress: number | null;
	message?: string;
	current_step?: string;
	pipe_id?: number;
	pipe_name?: string;
	item_index?: number;
	item_count?: number;
	item_progress?: number;
	prompt_index?: number;
	prompt_count?: number;
}

/** Shape of a running/completed generation object from the WebSocket or API. */
export interface ActiveGeneration {
	id?: string;
	generation_id?: string;
	status?: string;
	progress?: number;
	image?: string;
	path?: string;
	temporary?: boolean;
	message?: string;
	hint?: string | null;
	errorId?: string | null;
	errorCode?: string | null;
	errorDetail?: string | null;
	[key: string]: unknown;
}

/** A pipe artifact received from the WebSocket. */
export interface PipeArtifact {
	pipe_id?: number;
	pipe_name?: string;
	artifact_type: string;
	artifact_data: Record<string, unknown>;
}

/** One outstanding (pending or running) generation this tab has enqueued on the backend queue. */
export interface QueuedGeneration {
	generation_id: string;
	queue_position: number | null;
	status: 'pending' | 'running';
}

export interface GenerationState {
	isGenerating: boolean;
	currentGeneration: ActiveGeneration | null;
	currentProgress: ProgressData | null;
	pipeTimers: Record<string, number>;
	/** Client epoch in milliseconds. Kept per tab so elapsed time survives tab switches. */
	startedAt: number | null;
	totalTime: number | null;
	/**
	 * Duration of the last COMPLETED generation in this tab, in milliseconds —
	 * unlike `totalTime` (reset to null the moment the next generation starts,
	 * so the live `elapsed` readout has a clean slate), this persists across
	 * the next run so the bar's `last` readout can show it throughout.
	 */
	lastDurationMs: number | null;
	batchImages: ImageData[];
	batchVideos: VideoData[];
	batchAudios: AudioData[];
	batchMeshes?: MeshData[];
	batchVectors?: VectorData[];
	artifacts: PipeArtifact[];
	workbenchIndex: number;
	workbenchTotal: number;
	/** Latest message per plugin-declared `generation.output` message type (A5 renderer extension). */
	pluginOutputs?: Record<
		string,
		{ msg: unknown; pluginId: string; asset: string; generationId: string | undefined }
	>;
	/** Generations this tab currently has queued (pending or running) on the backend queue. */
	queue: QueuedGeneration[];
	/**
	 * The exact pre-expansion prompt template (`{a|b}`/`${var}` intact) submitted
	 * for this generation — captured once at submit time, in `startGeneration()`,
	 * from the same `prompts[0]` the request actually sent. Only the FIRST
	 * authored prompt pair is ever treated as a template by the backend
	 * (`src/features/generation/prompt_expansion.py`: "Only the first authored
	 * pair is a template"), so this is the one template every `rendered_prompt`
	 * artifact's per-image text was expanded from, regardless of image index.
	 * Captured rather than read live off the tab so it can't drift if the user
	 * edits the prompt (or a forever-mode loop re-submits) while this
	 * generation is still in flight. `null` before any submission, or when the
	 * mode bypasses expansion entirely (Video Director / Prompt Relay) — the
	 * artifact card falls back to plain rendering in that case.
	 */
	submittedPromptTemplate: { positive: string; negative: string } | null;
	cancelNotice?: string | null;
	cancelledGenerationId?: string | null;
}

export interface PromptTabData {
	promptSegments: Segment[];
	negativePromptSegments: Segment[];
	prompt: string;
	negativePrompt: string;
	name?: string;
	id?: string;
}

/** The prompt- and form-editor slice of a tab, snapshotted per preset mode so
 *  switching modes swaps this content instead of sharing one set across all
 *  of them — see `Tab.modeStateByMode` and `utils/modeState.ts`. */
export interface ModeState {
	prompt: string;
	negativePrompt: string;
	promptSegments: Segment[];
	negativePromptSegments: Segment[];
	promptTabs?: PromptTabData[];
	activePromptTab?: number;
	formData: Record<string, unknown>;
	videoDirector?: VideoDirectorValue;
	musicDirector?: MusicDirectorValue;
}

export interface PromptRelaySegment {
	id: string;
	start: number;
	end: number;
	text: string;
}

export interface MediaRef {
	path: string;
	relative_path?: string;
	url?: string;
	name?: string;
	title?: string;
	type?: string;
	/** User-set handle for a multi-item media field's entry (MediaLoaderField
	 *  `multi: true`) - other systems (e.g. a `<Picture N>` prompt binding)
	 *  reference an item by this, so it's absent, not empty, when unset. */
	label?: string;
	item_id?: string;
	generation_file_id?: string;
	artifact_id?: string;
	width?: number;
	height?: number;
}

export interface PromptRelayImageSegment {
	id: string;
	start: number;
	strength: number;
	media: MediaRef | null;
}

export interface PromptRelayAudioSegment {
	id: string;
	start: number;
	trimStart: number;
	length: number;
	media: MediaRef | null;
}

export interface PromptRelayTimeline {
	duration: number;
	fps: number;
	segments: PromptRelaySegment[];
	imageSegments?: PromptRelayImageSegment[];
	audioSegments?: PromptRelayAudioSegment[];
}

export interface PromptRelayValue {
	global_prompt: string;
	timeline: PromptRelayTimeline;
}

export interface TabBase {
	id: string;
	name: string;
	color?: string | null;
}

export interface RunRef {
	runId: string;
	progress?: number | null;
}

export type ToolTabStatusTone = 'signal' | 'danger' | 'success';

export interface ToolTabStatus {
	tone: ToolTabStatusTone;
	label: string;
	count?: [number, number] | null;
	pulse?: boolean;
	ring?: boolean;
}

export interface ToolTabHint {
	look?: string;
	effect?: string;
	orientation?: 'rotate' | 'flip';
	sendTo?: { tabId: string; field: string };
	detect?: boolean;
	suggestSlice?: boolean;
}

export interface ToolTab extends TabBase {
	kind: 'tool';
	tool: string;
	source: MediaRef | null;
	state: unknown;
	run?: RunRef | null;
	activeTool?: string | null;
	hint?: ToolTabHint | null;
	dirty?: number;
	thumbnail?: string | null;
	renamed?: boolean;
	epoch?: number;
	key?: string | null;
	status?: ToolTabStatus | null;
}

export interface GenerationTab extends TabBase {
	kind: 'generation';
	selectedPreset: string | null;
	selectedMode: string | null;
	/** Name of the selected mode's preset variant (form). Also persisted to
	 *  localStorage so an unsaved tab keeps its variant across a
	 *  reload; either way it's re-validated against the mode's live variants
	 *  once modes load (see the `modesPerTab` reactive block in
	 *  `routes/generate/+page.svelte`), falling back to the mode's default
	 *  if the restored value no longer exists. */
	selectedVariant?: string | null;
	selectedSessionId?: string | null;
	/**
	 * In-memory signature of the last server-saved payload. The generate page
	 * unmounts inactive tabs, so the session bar cannot keep this only in
	 * component state. It deliberately is not persisted: a page reload always
	 * rehydrates a selected session from the server.
	 */
	savedSessionSignature?: string | null;
	sessionVersion?: number | null;
	/** One-shot marker, deliberately absent from PersistedTab. */
	sessionBaselineAwaitingFormNormalization?: boolean;
	formPublished?: boolean;
	formBaselineSignature?: string;
	formReloadGeneration?: number;
	prompt: string;
	negativePrompt: string;
	promptSegments?: Segment[];
	negativePromptSegments?: Segment[];
	// Multi-prompt support
	promptTabs?: PromptTabData[];
	activePromptTab?: number;
	// Prompt-relay support (timeline of per-segment prompts in the prompt section)
	promptRelay?: PromptRelayValue;
	// Video Director support (structured multi-mode video composition editor).
	// Round-trips via sessions/prompt_state, and via localStorage tab
	// persistence for an unsaved tab.
	videoDirector?: VideoDirectorValue;
	// Music Director support (structured multi-mode song composition editor).
	// Round-trips via sessions/prompt_state, and via localStorage tab
	// persistence for an unsaved tab -- same lifecycle as `videoDirector`.
	musicDirector?: MusicDirectorValue;
	/** Per-shot Video Director generation state -- see `DirectorRunState`.
	 *  Round-trips via localStorage tab persistence (`PersistedTab`) same tier
	 *  as `videoDirector` itself; a saved SESSION never carries it (no
	 *  server-side field for it -- a run belongs to a live tab, not a
	 *  reusable/replayable document). */
	directorRuns?: Record<string, DirectorRunState>;
	/** generationId -> shot id(s) that generation covers -- see
	 *  `DirectorRunLinks`. Same persistence tier as `directorRuns`. */
	directorRunLinks?: DirectorRunLinks;
	formData: Record<string, unknown>;
	/** Prompt variables (name -> typed definition), referenced from any segment of
	 *  this tab as `${name}`. Shared by all segments/prompt-tabs. Like `formData`,
	 *  this round-trips via sessions (see SessionData.variables) and, for an
	 *  unsaved tab, via localStorage tab persistence. A variable
	 *  has a type (`text` | `choice`); see utils/variableDefs.ts for the shape and
	 *  the pure conversion down to the unchanged `Record<string,string>` wire
	 *  format a GenerationRequest actually sends. */
	variables?: VariablesMap;
	/** The last client-side roll for each `shuffle`-mode choice
	 *  variable, keyed by name — RUN state, not definition state (see
	 *  variableDefs.ts `VariablesSubmitResult.rolls`). Deliberately separate
	 *  from `variables`/`SessionData` and absent from PersistedTab: it's what
	 *  a Generate click actually used, not something the user configured, so
	 *  it doesn't belong in a saved session and doesn't survive a reload —
	 *  same tier as `Tab.generation`. Usage chips re-render from this. */
	variableRolls?: Record<string, VariableRoll>;
	/** Snapshot of the prompt/segment/form content for every preset mode this
	 *  tab has visited other than the currently active one — the active
	 *  mode's own content lives in `prompt`/`promptSegments`/`formData`/etc.
	 *  directly. Populated and consumed by `utils/modeState.ts` on mode
	 *  switch, and by the session save/load paths (`SessionPill.svelte`,
	 *  `+page.svelte`'s `restoreTabSessions`) so a save captures every visited
	 *  mode's configuration, not just the active one, and a load re-seeds
	 *  this cache for every mode the loaded session has data for. Also
	 *  persisted to localStorage so an unsaved tab's other visited
	 *  modes survive a reload too; has no dedicated key of its own in
	 *  `SessionData` — a session's per-mode data already covers the same
	 *  fields under their own names. */
	modeStateByMode?: Record<string, ModeState>;
	seed?: number;
	activeGenerationId?: string | null;
	openedFrom?: TabOpenedFrom | null;
	embedded?: EmbeddedTabRef;
	/** Library prompt (src/features/prompt_database) applied to this tab from the
	 *  Prompt Library's "Generate with this" — rides onto GenerationRequest.source_prompt_id.
	 *  Cleared on preset change; deliberately absent from PersistedTab, same tier as
	 *  `savedSessionSignature`. */
	sourcePromptId?: string | null;
	generation: GenerationState;
	workbenchMaxHeight: string;
	leftPanelWidth: number;
	/** Whether the generation settings form is folded to its compact rail. */
	leftPanelCollapsed?: boolean;
	/** Whether the generation form is showing as the floating "quick" overlay
	 *  (`toggle_floating_form` keybinding, default `q`) — see
	 *  `$lib/generation/floatingForm.ts`. Deliberately absent from
	 *  PersistedTab, same tier as `Tab.generation`: a reload never reopens it. */
	formFloating?: boolean;
	/** `leftPanelCollapsed` to restore once the floating overlay closes —
	 *  set when it opens, cleared when it closes. Deliberately absent from
	 *  PersistedTab, same tier as `formFloating`. */
	formFloatingRestoreCollapsed?: boolean;
	/** Whether the workbench is showing as a floating overlay above the
	 *  Generation Panel (`toggle_floating_workbench` keybinding, default `w`)
	 *  — see `$lib/generation/floatingWorkbench.ts`. Deliberately absent from
	 *  PersistedTab, same tier as `formFloating`: a reload never reopens it. */
	workbenchFloating?: boolean;
	/** Width of the floating workbench window — set from the inline pane's
	 *  measured width the first time it opens, then from the window's own
	 *  resize handles. Unlike `workbenchFloating` this DOES persist
	 *  (`PersistedTab`, same tier as `workbenchMaxHeight`): a reload should
	 *  reopen the float at the size the user left it. */
	workbenchFloatingWidth?: string;
	/** Whether the docked workbench pane is folded to its compact rail
	 *  (`toggle_workbench_panel` keybinding). Unlike `workbenchFloating` this
	 *  DOES persist (`PersistedTab`, same tier as `leftPanelCollapsed`): a
	 *  reload should keep the pane folded. Independent of `workbenchFloating`
	 *  — closing the floating overlay never un-collapses the docked pane. */
	workbenchCollapsed?: boolean;
	// Per-tab panel layout (two/three panes) and the three-pane prompt pane width.
	layoutMode: GenerationLayoutMode;
	promptPanelWidth: number;
	/** `promptPanelWidth` from just before the Video Director auto-widened the
	 *  prompts pane to its maximum (`GenerationPanels.svelte`, PLAN.md §C W4)
	 *  — set on activation, restored to and cleared on deactivation. Unset
	 *  means the pane is at its normal, user-chosen width. DOES persist
	 *  (`PersistedTab`, same tier as `promptPanelWidth`) so a reload mid-session
	 *  still knows what to restore to. */
	promptPanelWidthBeforeDirector?: number;
	promptPanelWidthFolded?: number;
	/** Per-tab prompt composer layout, also stored in generation sessions. */
	positiveSegmentsCollapsed?: boolean;
	negativeSegmentsCollapsed?: boolean;
	/** See the matching field on `PersistedTab` above. */
	sectionCollapsed?: Record<string, boolean>;
	compare?: CompareConfig;
	compareGridId?: string | null;
	autoTagIds?: string[];
	autoCollectionIds?: string[];
	/** See the matching field on `PersistedTab` above. */
	soundOnComplete?: boolean;
	soundOnError?: boolean;
	color?: string | null;
}

export interface EmbeddedBaseline {
	values: Record<string, unknown>;
	form: Record<string, unknown>;
	capturedAt: number;
	revision: number;
	print: string;
}

export interface EmbeddedTabRef {
	toolTabId: string;
	nodeId: string;
	persistence: 'local' | 'session';
	returnTo: string | null;
	baseline?: EmbeddedBaseline | null;
}

export type Tab = GenerationTab | ToolTab;

export function isToolTab(tab: Tab | null | undefined): tab is ToolTab {
	return !!tab && tab.kind === 'tool';
}

export function isGenerationTab(tab: Tab | null | undefined): tab is GenerationTab {
	return !!tab && tab.kind !== 'tool';
}

export function generationTabs(tabs: readonly Tab[]): GenerationTab[] {
	return tabs.filter(isGenerationTab);
}

export function isEmbeddedTab(tab: Tab | null | undefined): tab is GenerationTab & { embedded: EmbeddedTabRef } {
	return isGenerationTab(tab) && !!tab.embedded;
}

export function visibleTabs(tabs: readonly Tab[]): Tab[] {
	return tabs.filter((tab) => !isEmbeddedTab(tab));
}

export function userGenerationTabs(tabs: readonly Tab[]): GenerationTab[] {
	return tabs.filter((tab): tab is GenerationTab => isGenerationTab(tab) && !tab.embedded);
}

export function embeddedTabFor(tabs: readonly Tab[], toolTabId: string | null | undefined): (GenerationTab & { embedded: EmbeddedTabRef }) | null {
	if (!toolTabId) return null;
	return tabs.find((tab): tab is GenerationTab & { embedded: EmbeddedTabRef } => isEmbeddedTab(tab) && tab.embedded.toolTabId === toolTabId) ?? null;
}

export function findGenerationTab(tabs: readonly Tab[], id: string | null | undefined): GenerationTab | undefined {
	if (!id) return undefined;
	const tab = tabs.find((candidate) => candidate.id === id);
	return isGenerationTab(tab) ? tab : undefined;
}
