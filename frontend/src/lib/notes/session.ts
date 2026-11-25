import { get, writable, type Readable } from 'svelte/store';
import { api } from '$lib/services/api';
import { getErrorMessage, logger } from '$lib/utils/logger';
import { noteChanges, type NoteChangeEvent } from '$lib/stores/notes';
import type {
	Note,
	NoteCounts,
	NoteDetail,
	NoteHostTarget,
	NoteMediaType,
	NoteOutputGroup,
	NotePin,
	NoteStatus,
	NoteTime
} from '$lib/types/notes';
import { EMPTY_COUNTS } from '$lib/types/notes';
import { countNotes, filterNotes, hasUnread, upsertNote, type NoteFilter } from './model';

export type PinMode = 'point' | 'box' | 'none';

export interface Composer {
	mode: PinMode;
	pin: NotePin | null;
	time: NoteTime | null;
	tags: string[];
	text: string;
	saving: boolean;
	error: string | null;
}

export interface NotesSessionState {
	loading: boolean;
	error: string | null;
	loaded: boolean;
	outputs: NoteOutputGroup[];
	libraryNotes: Note[];
	counts: NoteCounts;
	filter: NoteFilter;
	tagFilter: string[];
	selectedId: string | null;
	threadOpen: boolean;
	detail: NoteDetail | null;
	detailLoading: boolean;
	detailError: string | null;
	composer: Composer | null;
	showPins: boolean;
	loopRange: boolean;
	playheadMs: number;
	currentOutput: number;
	mediaType: NoteMediaType;
	durationMs: number;
	fps: number | null;
	sending: boolean;
	sourceOutputId: string | null;
}

function initial(): NotesSessionState {
	return {
		loading: false,
		error: null,
		loaded: false,
		outputs: [],
		libraryNotes: [],
		counts: EMPTY_COUNTS,
		filter: 'all',
		tagFilter: [],
		selectedId: null,
		threadOpen: false,
		detail: null,
		detailLoading: false,
		detailError: null,
		composer: null,
		showPins: true,
		loopRange: false,
		playheadMs: 0,
		currentOutput: 0,
		mediaType: 'image',
		durationMs: 0,
		fps: null,
		sending: false,
		sourceOutputId: null
	};
}

export function allNotes(state: NotesSessionState): Note[] {
	return state.outputs.length > 0 ? state.outputs.flatMap((group) => group.notes) : state.libraryNotes;
}

export function stageNotes(state: NotesSessionState): Note[] {
	if (state.outputs.length === 0) return state.libraryNotes;
	const group = state.outputs.find((g) => g.output_index === state.currentOutput);
	return group ? group.notes : [];
}

export function currentGroup(state: NotesSessionState): NoteOutputGroup | undefined {
	return state.outputs.find((g) => g.output_index === state.currentOutput);
}

export function visibleStageNotes(state: NotesSessionState): Note[] {
	return filterNotes(stageNotes(state), state.filter, state.tagFilter);
}

export function summaryOf(state: NotesSessionState): { open: number; resolved: number; total: number; unread: boolean } {
	const notes = allNotes(state);
	const counts = state.loaded ? countNotes(notes) : state.counts;
	return { open: counts.open, resolved: counts.resolved, total: counts.total, unread: hasUnread(notes) };
}

const OWN_ECHO_MS = 2500;

export interface NotesHooks {
	seek?: (ms: number) => void;
	viewOutput?: (index: number) => void;
}

export class NotesSession {
	hooks: NotesHooks = {};
	private store = writable<NotesSessionState>(initial());
	private generation = 0;
	private unsubscribeChanges: (() => void) | null = null;
	private lastSeq = 0;
	private debounce: ReturnType<typeof setTimeout> | null = null;
	private writing = 0;
	private lastOwnWrite = 0;

	readonly state: Readable<NotesSessionState> = { subscribe: this.store.subscribe };

	constructor(private host: NoteHostTarget) {}

	get target(): NoteHostTarget {
		return this.host;
	}

	attach(): void {
		this.lastSeq = get(noteChanges)?.seq ?? 0;
		this.unsubscribeChanges = noteChanges.subscribe((event) => this.onChange(event));
	}

	detach(): void {
		this.unsubscribeChanges?.();
		this.unsubscribeChanges = null;
		if (this.debounce) clearTimeout(this.debounce);
		this.debounce = null;
	}

	snapshot(): NotesSessionState {
		return get(this.store);
	}

	private patch(next: Partial<NotesSessionState>): void {
		this.store.update((state) => ({ ...state, ...next }));
	}

	private onChange(event: NoteChangeEvent | null): void {
		if (!event || event.seq <= this.lastSeq) return;
		this.lastSeq = event.seq;
		const m = event.message;
		const state = this.snapshot();
		const relevant =
			this.host.kind === 'library_item'
				? m.library_item_id === this.host.libraryItemId ||
					(!!m.output_id && (m.output_id === state.sourceOutputId || state.libraryNotes.some((n) => n.target.output_id === m.output_id)))
				: m.generation_id === this.host.generationId;
		if (!relevant) return;
		if (m.origin === 'ui' && (this.writing > 0 || Date.now() - this.lastOwnWrite < OWN_ECHO_MS)) return;
		if (this.debounce) clearTimeout(this.debounce);
		this.debounce = setTimeout(() => {
			void this.load(true);
			const selected = this.snapshot().selectedId;
			if (selected && m.note_id === selected && this.snapshot().threadOpen) void this.loadDetail(selected);
		}, 150);
	}

	setMedia(mediaType: NoteMediaType, durationMs: number, fps: number | null): void {
		const state = this.snapshot();
		if (state.mediaType === mediaType && state.durationMs === durationMs && state.fps === fps) return;
		this.patch({ mediaType, durationMs, fps });
	}

	setMediaType(mediaType: NoteMediaType): void {
		if (this.snapshot().mediaType === mediaType) return;
		this.patch({ mediaType, durationMs: 0, playheadMs: 0, fps: null });
	}

	setCurrentOutput(index: number): void {
		const state = this.snapshot();
		if (state.currentOutput === index) return;
		const keep = state.selectedId ? allNotes(state).find((n) => n.id === state.selectedId)?.target.output_index === index : false;
		this.patch(
			keep
				? { currentOutput: index, durationMs: 0, playheadMs: 0 }
				: { currentOutput: index, selectedId: null, threadOpen: false, detail: null, durationMs: 0, playheadMs: 0 }
		);
		if (!keep) this.selectFirst();
		if (state.composer) this.cancelComposer();
	}

	private async write<T>(fn: () => Promise<T>): Promise<T> {
		this.writing += 1;
		try {
			return await fn();
		} finally {
			this.writing -= 1;
			this.lastOwnWrite = Date.now();
		}
	}

	setPlayhead(ms: number): void {
		if (this.snapshot().playheadMs === ms) return;
		this.patch({ playheadMs: ms });
	}

	async load(silent = false): Promise<void> {
		const ticket = ++this.generation;
		if (!silent) this.patch({ loading: true, error: null });
		try {
			if (this.host.kind === 'generation' && this.host.generationId) {
				const response = await api.listGenerationNotes(this.host.generationId);
				if (ticket !== this.generation) return;
				if (!response.success || !response.data) throw new Error(response.message ?? 'Could not load notes');
				const outputs = [...response.data.outputs].sort((a, b) => a.output_index - b.output_index);
				this.patch({ outputs, libraryNotes: [], counts: response.data.counts, loading: false, loaded: true, error: null });
				if (!silent) this.selectFirst();
			} else if (this.host.libraryItemId) {
				const response = await api.listLibraryItemNotes(this.host.libraryItemId);
				if (ticket !== this.generation) return;
				if (!response.success || !response.data) throw new Error(response.message ?? 'Could not load notes');
				this.patch({ outputs: [], libraryNotes: response.data.notes, sourceOutputId: response.data.source?.output_id ?? null, counts: response.data.counts, loading: false, loaded: true, error: null });
				if (!silent) this.selectFirst();
			}
		} catch (error) {
			if (ticket !== this.generation) return;
			logger.error('Failed to load notes:', error);
			this.patch({ loading: false, error: getErrorMessage(error, 'Could not load notes') });
		}
	}

	private selectFirst(): void {
		const state = this.snapshot();
		if (state.selectedId) return;
		const first = stageNotes(state)[0];
		if (first) this.patch({ selectedId: first.id });
	}

	async loadDetail(noteId: string): Promise<void> {
		this.patch({ detailLoading: true, detailError: null });
		try {
			const response = await api.getNote(noteId);
			if (!response.success || !response.data) throw new Error(response.message ?? 'Could not load note');
			if (this.snapshot().selectedId !== noteId) return;
			this.applyDetail(response.data);
			this.patch({ detailLoading: false });
			if (response.data.unread_count > 0) void this.markRead(noteId);
		} catch (error) {
			this.patch({ detailLoading: false, detailError: getErrorMessage(error, 'Could not load note') });
		}
	}

	private applyDetail(detail: NoteDetail): void {
		this.store.update((state) => ({
			...state,
			detail,
			outputs: state.outputs.map((group) => ({ ...group, notes: replaceIn(group.notes, detail) })),
			libraryNotes: replaceIn(state.libraryNotes, detail)
		}));
	}

	async markRead(noteId: string): Promise<void> {
		try {
			await this.write(() => api.markNoteRead(noteId));
			this.store.update((state) => ({
				...state,
				outputs: state.outputs.map((group) => ({
					...group,
					notes: group.notes.map((n) => (n.id === noteId ? { ...n, unread_count: 0, has_unread_reply: false } : n))
				})),
				libraryNotes: state.libraryNotes.map((n) => (n.id === noteId ? { ...n, unread_count: 0, has_unread_reply: false } : n)),
				detail: state.detail && state.detail.id === noteId ? { ...state.detail, unread_count: 0, has_unread_reply: false } : state.detail
			}));
		} catch (error) {
			logger.error('Failed to mark note read:', error);
		}
	}

	setFilter(filter: NoteFilter): void {
		this.patch({ filter });
	}

	toggleTagFilter(key: string): void {
		this.store.update((state) => ({
			...state,
			tagFilter: state.tagFilter.includes(key) ? state.tagFilter.filter((k) => k !== key) : [...state.tagFilter, key]
		}));
	}

	clearTagFilter(): void {
		this.patch({ tagFilter: [] });
	}

	togglePins(): void {
		this.store.update((state) => ({ ...state, showPins: !state.showPins }));
	}

	toggleLoop(): void {
		this.store.update((state) => ({ ...state, loopRange: !state.loopRange }));
	}

	select(noteId: string | null): void {
		this.patch({ selectedId: noteId });
	}

	selectNote(note: Note): void {
		const state = this.snapshot();
		const index = note.target.output_index;
		if (state.outputs.length > 0 && index !== undefined && index !== state.currentOutput) this.hooks.viewOutput?.(index);
		this.patch({ selectedId: note.id });
		if (note.time && state.mediaType === 'video') this.hooks.seek?.(note.time.start_ms);
	}

	dismissError(): void {
		this.patch({ detailError: null });
	}

	openThread(noteId: string): void {
		this.patch({ selectedId: noteId, threadOpen: true, detail: null, composer: null, detailError: null });
		void this.loadDetail(noteId);
	}

	closeThread(): void {
		this.patch({ threadOpen: false, detail: null });
	}

	startComposer(seed?: Partial<Composer>): void {
		const state = this.snapshot();
		const time = seed?.time !== undefined ? seed.time : state.mediaType === 'video' ? { start_ms: state.playheadMs, end_ms: state.playheadMs } : null;
		this.patch({
			threadOpen: false,
			detail: null,
			composer: {
				mode: state.mediaType === 'audio' ? 'none' : 'point',
				pin: null,
				time,
				tags: [],
				text: '',
				saving: false,
				error: null,
				...seed
			}
		});
	}

	updateComposer(next: Partial<Composer>): void {
		this.store.update((state) => (state.composer ? { ...state, composer: { ...state.composer, ...next } } : state));
	}

	cancelComposer(): void {
		this.patch({ composer: null });
	}

	async submitComposer(): Promise<Note | null> {
		const state = this.snapshot();
		const composer = state.composer;
		if (!composer || composer.saving) return null;
		const text = composer.text.trim();
		if (!text) {
			this.updateComposer({ error: 'Write what is wrong' });
			return null;
		}
		this.updateComposer({ saving: true, error: null });
		const draft = {
			text,
			tags: composer.tags,
			pin: composer.mode === 'none' ? null : composer.pin,
			time: state.mediaType === 'video' ? composer.time : null
		};
		try {
			const response = await this.write(() => this.create(draft));
			if (!response.success || !response.data) throw new Error(response.message ?? 'Could not add the note');
			const detail = response.data;
			this.store.update((s) => ({
				...s,
				composer: null,
				selectedId: detail.id,
				outputs: s.outputs.map((group) =>
					group.output_id === detail.target.output_id ? { ...group, notes: upsertNote(group.notes, detail) } : group
				),
				libraryNotes: this.host.kind === 'library_item' ? upsertNote(s.libraryNotes, detail) : s.libraryNotes
			}));
			void this.load(true);
			return detail;
		} catch (error) {
			this.updateComposer({ saving: false, error: getErrorMessage(error, 'Could not add the note') });
			return null;
		}
	}

	private async create(draft: { text: string; tags: string[]; pin: NotePin | null; time: NoteTime | null }) {
		if (this.host.kind === 'library_item' && this.host.libraryItemId) {
			return api.createLibraryItemNote(this.host.libraryItemId, draft);
		}
		const group = currentGroup(this.snapshot());
		if (!group) throw new Error('This output has no notes target yet');
		return api.createOutputNote(group.output_id, draft);
	}

	async setStatus(noteId: string, status: NoteStatus): Promise<void> {
		try {
			const response = await this.write(() => api.updateNote(noteId, { status }));
			if (!response.success || !response.data) throw new Error(response.message ?? 'Could not update the note');
			this.applyDetail(response.data);
			void this.load(true);
		} catch (error) {
			this.patch({ detailError: getErrorMessage(error, 'Could not update the note') });
		}
	}

	async patchNote(noteId: string, patch: { pin?: NotePin | null; time?: NoteTime | null; tags?: string[]; text?: string }): Promise<void> {
		try {
			const response = await this.write(() => api.updateNote(noteId, patch));
			if (!response.success || !response.data) throw new Error(response.message ?? 'Could not update the note');
			this.applyDetail(response.data);
		} catch (error) {
			this.patch({ detailError: getErrorMessage(error, 'Could not update the note') });
			void this.load(true);
		}
	}

	async remove(noteId: string): Promise<void> {
		try {
			await this.write(() => api.deleteNote(noteId));
			this.patch({ selectedId: null, threadOpen: false, detail: null });
			await this.load(true);
		} catch (error) {
			this.patch({ detailError: getErrorMessage(error, 'Could not delete the note') });
		}
	}

	async reply(noteId: string, text: string): Promise<boolean> {
		const body = text.trim();
		if (!body) return false;
		this.patch({ sending: true, detailError: null });
		try {
			const response = await this.write(() => api.addNoteMessage(noteId, { text: body }));
			if (!response.success) throw new Error(response.message ?? 'Could not send the reply');
			await this.loadDetail(noteId);
			void this.load(true);
			this.patch({ sending: false });
			return true;
		} catch (error) {
			this.patch({ sending: false, detailError: getErrorMessage(error, 'Could not send the reply') });
			return false;
		}
	}
}

function replaceIn(notes: Note[], detail: NoteDetail): Note[] {
	if (!notes.some((n) => n.id === detail.id)) return notes;
	const { thread: _thread, output: _output, ...note } = detail;
	return notes.map((n) => (n.id === detail.id ? { ...note, number: n.number } : n));
}
