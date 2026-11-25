import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { get } from 'svelte/store';

const hoisted = vi.hoisted(() => ({
	api: {
		listGenerationNotes: vi.fn(),
		listLibraryItemNotes: vi.fn(),
		createOutputNote: vi.fn(),
		createLibraryItemNote: vi.fn(),
		getNote: vi.fn(),
		updateNote: vi.fn(),
		deleteNote: vi.fn(),
		addNoteMessage: vi.fn(),
		markNoteRead: vi.fn()
	}
}));

vi.mock('$lib/services/api', () => ({ api: hoisted.api }));

const { NotesSession, allNotes, stageNotes, summaryOf, visibleStageNotes } = await import('./session');
const { receiveNoteChanged } = await import('$lib/stores/notes');

function note(id: string, number: number, over: Record<string, unknown> = {}) {
	return {
		id,
		number,
		target: { kind: 'output', output_id: 'o1', generation_id: 'g1', output_index: 0 },
		status: 'open',
		resolved_by: null,
		resolved_by_label: null,
		resolved_at: null,
		text: `note ${id}`,
		tags: [],
		pin: null,
		time: null,
		origin: 'ui',
		origin_label: null,
		message_count: 0,
		unread_count: 0,
		has_unread_reply: false,
		linked_generation_ids: [],
		last_activity_at: '2026-11-20T10:00:00Z',
		created_at: '2026-11-20T10:00:00Z',
		updated_at: '2026-11-20T10:00:00Z',
		...over
	};
}

const counts = (open: number, resolved = 0) => ({ open, resolved, total: open + resolved, unread: 0 });

function generationPayload() {
	return {
		success: true,
		data: {
			generation_id: 'g1',
			counts: counts(2, 1),
			outputs: [
				{ output_id: 'o2', output_index: 1, media_type: 'image', thumbnail_url: null, counts: counts(1), notes: [note('n3', 1, { target: { kind: 'output', output_id: 'o2', generation_id: 'g1', output_index: 1 } })] },
				{ output_id: 'o1', output_index: 0, media_type: 'image', thumbnail_url: null, counts: counts(1, 1), notes: [note('n1', 1), note('n2', 2, { status: 'resolved' })] }
			]
		}
	};
}

describe('NotesSession', () => {
	beforeEach(() => {
		vi.useFakeTimers();
		for (const fn of Object.values(hoisted.api)) fn.mockReset();
		hoisted.api.listGenerationNotes.mockResolvedValue(generationPayload());
	});

	afterEach(() => {
		vi.useRealTimers();
	});

	it('loads a generation and orders outputs by index', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		const state = session.snapshot();
		expect(state.loaded).toBe(true);
		expect(state.outputs.map((g) => g.output_index)).toEqual([0, 1]);
		expect(allNotes(state).map((n) => n.id)).toEqual(['n1', 'n2', 'n3']);
		expect(summaryOf(state)).toMatchObject({ open: 2, resolved: 1, total: 3, unread: false });
	});

	it('shows only the viewed output notes on the stage and applies the filter', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		expect(stageNotes(session.snapshot()).map((n) => n.id)).toEqual(['n1', 'n2']);
		session.setFilter('open');
		expect(visibleStageNotes(session.snapshot()).map((n) => n.id)).toEqual(['n1']);
		session.setCurrentOutput(1);
		expect(stageNotes(session.snapshot()).map((n) => n.id)).toEqual(['n3']);
	});

	it('records a load failure for the retry state', async () => {
		hoisted.api.listGenerationNotes.mockRejectedValue(new Error('boom'));
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		expect(session.snapshot().error).toBe('boom');
		expect(session.snapshot().loading).toBe(false);
	});

	it('creates a note on the viewed output with pin and tags', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		const created = { ...note('n9', 3), tags: ['faces'], pin: { kind: 'point', x: 0.5, y: 0.5 }, thread: [] };
		hoisted.api.createOutputNote.mockResolvedValue({ success: true, data: created });
		session.startComposer();
		session.updateComposer({ text: '  Waxy skin ', tags: ['faces'], pin: { kind: 'point', x: 0.5, y: 0.5 } });
		const result = await session.submitComposer();
		expect(result?.id).toBe('n9');
		expect(hoisted.api.createOutputNote).toHaveBeenCalledWith('o1', {
			text: 'Waxy skin',
			tags: ['faces'],
			pin: { kind: 'point', x: 0.5, y: 0.5 },
			time: null
		});
		expect(session.snapshot().composer).toBeNull();
		expect(session.snapshot().selectedId).toBe('n9');
	});

	it('refuses an empty note and keeps the composer open', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		session.startComposer();
		expect(await session.submitComposer()).toBeNull();
		expect(session.snapshot().composer?.error).toBeTruthy();
		expect(hoisted.api.createOutputNote).not.toHaveBeenCalled();
	});

	it('sends a null pin when the user chose No pin', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		hoisted.api.createOutputNote.mockResolvedValue({ success: true, data: { ...note('n9', 3), thread: [] } });
		session.startComposer();
		session.updateComposer({ text: 'x', mode: 'none', pin: { kind: 'point', x: 0.1, y: 0.1 } });
		await session.submitComposer();
		expect(hoisted.api.createOutputNote.mock.calls[0][1].pin).toBeNull();
	});

	it('seeds the composer with the playhead on video and sends the time', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		session.setMedia('video', 5000, 24);
		session.setPlayhead(2600);
		session.startComposer();
		expect(session.snapshot().composer?.time).toEqual({ start_ms: 2600, end_ms: 2600 });
		hoisted.api.createOutputNote.mockResolvedValue({ success: true, data: { ...note('n9', 3), thread: [] } });
		session.updateComposer({ text: 'blink' });
		await session.submitComposer();
		expect(hoisted.api.createOutputNote.mock.calls[0][1].time).toEqual({ start_ms: 2600, end_ms: 2600 });
	});

	it('creates library notes against the item', async () => {
		hoisted.api.listLibraryItemNotes.mockResolvedValue({ success: true, data: { library_item_id: 'u1', source: null, counts: counts(0), notes: [] } });
		const created = note('n1', 1, { target: { kind: 'library_item', library_item_id: 'u1' } });
		hoisted.api.createLibraryItemNote.mockResolvedValue({ success: true, data: { ...created, thread: [] } });
		const session = new NotesSession({ kind: 'library_item', libraryItemId: 'u1' });
		await session.load();
		session.startComposer();
		session.updateComposer({ text: 'crop it' });
		hoisted.api.listLibraryItemNotes.mockResolvedValue({ success: true, data: { library_item_id: 'u1', source: null, counts: counts(1), notes: [created] } });
		await session.submitComposer();
		await vi.waitFor(() => expect(session.snapshot().libraryNotes).toHaveLength(1));
		expect(hoisted.api.createLibraryItemNote).toHaveBeenCalledWith('u1', expect.objectContaining({ text: 'crop it' }));
		expect(session.snapshot().libraryNotes.map((n) => n.id)).toContain('n1');
	});

	it('opens a thread, loads the detail and marks unread replies read', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		hoisted.api.getNote.mockResolvedValue({ success: true, data: { ...note('n1', 1, { unread_count: 2, has_unread_reply: true }), thread: [] } });
		hoisted.api.markNoteRead.mockResolvedValue({ success: true, data: {} });
		session.openThread('n1');
		await vi.waitFor(() => expect(hoisted.api.markNoteRead).toHaveBeenCalledWith('n1'));
		await vi.waitFor(() => expect(allNotes(session.snapshot()).find((n) => n.id === 'n1')?.unread_count).toBe(0));
		expect(session.snapshot().threadOpen).toBe(true);
		expect(session.snapshot().detail?.id).toBe('n1');
	});

	it('resolves and reopens through a status patch', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		const resolved = note('n1', 1, { status: 'resolved' });
		hoisted.api.updateNote.mockResolvedValue({ success: true, data: { ...resolved, thread: [] } });
		const payload = generationPayload();
		payload.data.outputs[1].notes[0] = resolved as never;
		hoisted.api.listGenerationNotes.mockResolvedValue(payload);
		await session.setStatus('n1', 'resolved');
		expect(hoisted.api.updateNote).toHaveBeenCalledWith('n1', { status: 'resolved' });
		expect(allNotes(session.snapshot()).find((n) => n.id === 'n1')?.status).toBe('resolved');
	});

	it('replies and reloads the thread', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		session.openThread('n1');
		hoisted.api.getNote.mockResolvedValue({ success: true, data: { ...note('n1', 1), thread: [] } });
		hoisted.api.addNoteMessage.mockResolvedValue({ success: true, data: {} });
		expect(await session.reply('n1', ' hello ')).toBe(true);
		expect(hoisted.api.addNoteMessage).toHaveBeenCalledWith('n1', { text: 'hello' });
		expect(await session.reply('n1', '   ')).toBe(false);
	});

	it('refetches when a matching note_changed arrives and ignores others', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		session.attach();
		await session.load();
		hoisted.api.listGenerationNotes.mockClear();
		receiveNoteChanged({ type: 'note_changed', change: 'message', note_id: 'zz', generation_id: 'other', output_id: null, library_item_id: null, origin: 'mcp' });
		await vi.advanceTimersByTimeAsync(400);
		expect(hoisted.api.listGenerationNotes).not.toHaveBeenCalled();
		receiveNoteChanged({ type: 'note_changed', change: 'message', note_id: 'n1', generation_id: 'g1', output_id: 'o1', library_item_id: null, origin: 'mcp' });
		await vi.advanceTimersByTimeAsync(400);
		expect(hoisted.api.listGenerationNotes).toHaveBeenCalledTimes(1);
		session.detach();
		expect(get(session.state).loaded).toBe(true);
	});

	it('keeps the selection and thread when switching to the output the selected note belongs to', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		hoisted.api.getNote.mockResolvedValue({ success: true, data: { ...note('n3', 1), thread: [] } });
		const n3 = allNotes(session.snapshot()).find((n) => n.id === 'n3')!;
		session.hooks.viewOutput = (index) => queueMicrotask(() => session.setCurrentOutput(index));
		session.selectNote(n3);
		session.openThread('n3');
		await Promise.resolve();
		await Promise.resolve();
		const state = session.snapshot();
		expect(state.currentOutput).toBe(1);
		expect(state.selectedId).toBe('n3');
		expect(state.threadOpen).toBe(true);
	});

	it('still resets the selection when switching to an output the note does not belong to', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		session.select('n1');
		session.setCurrentOutput(1);
		expect(session.snapshot().selectedId).toBe('n3');
	});

	it('ignores library changes for other items but follows the source output thread', async () => {
		hoisted.api.listLibraryItemNotes.mockResolvedValue({
			success: true,
			data: { library_item_id: 'u1', source: { generation_id: 'g1', output_id: 'o9' }, counts: counts(0), notes: [] }
		});
		const session = new NotesSession({ kind: 'library_item', libraryItemId: 'u1' });
		session.attach();
		await session.load();
		hoisted.api.listLibraryItemNotes.mockClear();
		receiveNoteChanged({ type: 'note_changed', change: 'message', note_id: 'x', generation_id: null, output_id: null, library_item_id: 'other', origin: 'mcp' });
		await vi.advanceTimersByTimeAsync(400);
		expect(hoisted.api.listLibraryItemNotes).not.toHaveBeenCalled();
		receiveNoteChanged({ type: 'note_changed', change: 'message', note_id: 'y', generation_id: 'g1', output_id: 'o9', library_item_id: null, origin: 'mcp' });
		await vi.advanceTimersByTimeAsync(400);
		expect(hoisted.api.listLibraryItemNotes).toHaveBeenCalledTimes(1);
		receiveNoteChanged({ type: 'note_changed', change: 'updated', note_id: 'z', generation_id: null, output_id: null, library_item_id: 'u1', origin: 'mcp' });
		await vi.advanceTimersByTimeAsync(400);
		expect(hoisted.api.listLibraryItemNotes).toHaveBeenCalledTimes(2);
		session.detach();
	});

	it('does not reload for the echo of its own write but does for a client change', async () => {
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		session.attach();
		await session.load();
		hoisted.api.updateNote.mockResolvedValue({ success: true, data: { ...note('n1', 1, { status: 'resolved' }), thread: [] } });
		await session.setStatus('n1', 'resolved');
		await vi.advanceTimersByTimeAsync(300);
		hoisted.api.listGenerationNotes.mockClear();
		receiveNoteChanged({ type: 'note_changed', change: 'updated', note_id: 'n1', generation_id: 'g1', output_id: 'o1', library_item_id: null, origin: 'ui' });
		await vi.advanceTimersByTimeAsync(400);
		expect(hoisted.api.listGenerationNotes).not.toHaveBeenCalled();
		receiveNoteChanged({ type: 'note_changed', change: 'message', note_id: 'n1', generation_id: 'g1', output_id: 'o1', library_item_id: null, origin: 'mcp' });
		await vi.advanceTimersByTimeAsync(400);
		expect(hoisted.api.listGenerationNotes).toHaveBeenCalledTimes(1);
		await vi.advanceTimersByTimeAsync(3000);
		hoisted.api.listGenerationNotes.mockClear();
		receiveNoteChanged({ type: 'note_changed', change: 'updated', note_id: 'n1', generation_id: 'g1', output_id: 'o1', library_item_id: null, origin: 'ui' });
		await vi.advanceTimersByTimeAsync(400);
		expect(hoisted.api.listGenerationNotes).toHaveBeenCalledTimes(1);
		session.detach();
	});
});
