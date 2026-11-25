import { describe, it, expect, vi, beforeEach } from 'vitest';
import { flushSync } from 'svelte';
import { get } from 'svelte/store';
import { mountComponent } from '../helpers/mount';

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
		markNoteRead: vi.fn(),
		getNoteTags: vi.fn(),
		putNoteTags: vi.fn()
	}
}));

vi.mock('$lib/services/api', () => ({ api: hoisted.api }));

const { NotesSession } = await import('$lib/notes/session');
const { default: NotesPanel } = await import('$lib/components/notes/NotesPanel.svelte');

function note(id: string, number: number, over: Record<string, unknown> = {}) {
	return {
		id,
		number,
		target: { kind: 'output', output_id: 'o1', generation_id: 'g1', output_index: 0 },
		status: 'open',
		resolved_by: null,
		resolved_by_label: null,
		resolved_at: null,
		text: `note text ${id}`,
		tags: ['faces'],
		pin: { kind: 'point', x: 0.5, y: 0.5 },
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

function payload(outputs: unknown[]) {
	return { success: true, data: { generation_id: 'g1', counts: counts(1), outputs } };
}

async function mountPanel(session: InstanceType<typeof NotesSession>) {
	const view = mountComponent(NotesPanel, { session, s: session.snapshot(), onOpenGeneration: vi.fn() });
	return { view, refresh: () => view.rerender({ s: session.snapshot() } as never) };
}

describe('NotesPanel', () => {
	beforeEach(() => {
		for (const fn of Object.values(hoisted.api)) fn.mockReset();
		hoisted.api.getNoteTags.mockResolvedValue({ success: true, data: [] });
	});

	async function loaded(outputs: unknown[], current = 0) {
		hoisted.api.listGenerationNotes.mockResolvedValue(payload(outputs));
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		session.setCurrentOutput(current);
		return session;
	}

	it('shows the empty state with an add action when the output has no notes', async () => {
		const session = await loaded([{ output_id: 'o1', output_index: 0, media_type: 'image', thumbnail_url: null, counts: counts(0), notes: [] }]);
		const { view, refresh } = await mountPanel(session);
		refresh();
		expect(view.target.textContent).toContain('No notes on this output');
	});

	it('lists notes grouped per output, marks the viewed output and the eyebrow counts', async () => {
		const session = await loaded([
			{ output_id: 'o1', output_index: 0, media_type: 'image', thumbnail_url: null, counts: counts(2), notes: [note('n1', 1), note('n2', 2, { status: 'resolved' })] },
			{ output_id: 'o2', output_index: 1, media_type: 'image', thumbnail_url: null, counts: counts(1), notes: [note('n3', 1, { target: { kind: 'output', output_id: 'o2', generation_id: 'g1', output_index: 1 } })] }
		]);
		const { view, refresh } = await mountPanel(session);
		refresh();
		expect(view.target.querySelectorAll('[data-note-row]')).toHaveLength(3);
		expect(view.target.querySelectorAll('[data-note-group]')).toHaveLength(2);
		expect(view.target.querySelector('[data-note-group="0"]')?.textContent).toContain('viewing');
		expect(view.target.querySelector('[data-note-group="1"]')?.textContent).not.toContain('viewing');
		expect(view.target.querySelector('[data-notes-eyebrow]')?.textContent).toBe('2 open · 1 resolved');
	});

	it('filters to open notes', async () => {
		const session = await loaded([
			{ output_id: 'o1', output_index: 0, media_type: 'image', thumbnail_url: null, counts: counts(1, 1), notes: [note('n1', 1), note('n2', 2, { status: 'resolved' })] }
		]);
		const { view, refresh } = await mountPanel(session);
		refresh();
		const openButton = [...view.target.querySelectorAll('button')].find((b) => b.textContent?.trim().startsWith('Open')) as HTMLButtonElement;
		openButton.click();
		flushSync();
		refresh();
		expect(view.target.querySelectorAll('[data-note-row]')).toHaveLength(1);
		expect(view.target.querySelector('[data-note-row]')?.getAttribute('data-note-row')).toBe('n1');
	});

	it('selects a row, marking the marker pressed and reporting new replies', async () => {
		const session = await loaded([
			{ output_id: 'o1', output_index: 0, media_type: 'image', thumbnail_url: null, counts: counts(1), notes: [note('n1', 1, { unread_count: 2, has_unread_reply: true, message_count: 2 })] }
		]);
		const { view, refresh } = await mountPanel(session);
		refresh();
		expect(view.target.querySelector('[data-note-new]')?.textContent).toContain('2 new from Claude');
		(view.target.querySelector('[data-note-row="n1"] button[aria-label="Note 1"]') as HTMLButtonElement).click();
		refresh();
		expect(view.target.querySelector('[data-note-row="n1"]')?.getAttribute('data-selected')).toBe('true');
	});

	it('opens the composer from Add note and shows it above the dimmed list', async () => {
		const session = await loaded([{ output_id: 'o1', output_index: 0, media_type: 'image', thumbnail_url: null, counts: counts(1), notes: [note('n1', 1)] }]);
		const { view, refresh } = await mountPanel(session);
		refresh();
		view.target.querySelector<HTMLButtonElement>('[data-note-add]')!.click();
		refresh();
		expect(view.target.querySelector('[data-note-composer]')).toBeTruthy();
		expect(view.target.querySelector('[data-note-pin-summary]')?.textContent).toContain('Click the image');
		const textarea = view.target.querySelector('[data-note-text]') as HTMLTextAreaElement;
		textarea.value = 'Waxy skin';
		textarea.dispatchEvent(new Event('input', { bubbles: true }));
		refresh();
		expect(session.snapshot().composer?.text).toBe('Waxy skin');
		view.target.querySelector<HTMLButtonElement>('[data-note-tag="faces"]')?.click();
		refresh();
		expect(session.snapshot().composer?.tags).toEqual(['faces']);
	});

	it('shows the retry state when loading failed', async () => {
		hoisted.api.listGenerationNotes.mockRejectedValue(new Error('server down'));
		const session = new NotesSession({ kind: 'generation', generationId: 'g1' });
		await session.load();
		const { view, refresh } = await mountPanel(session);
		refresh();
		expect(view.target.textContent).toContain('server down');
		expect(get(session.state).error).toBe('server down');
	});

	it('groups a library item by source output and its own notes', async () => {
		hoisted.api.listLibraryItemNotes.mockResolvedValue({
			success: true,
			data: {
				library_item_id: 'u1',
				source: { generation_id: 'gen12345678', output_id: 'o9' },
				counts: counts(2),
				notes: [
					note('a', 1, { target: { kind: 'output', output_id: 'o9', generation_id: 'gen12345678', output_index: 1, from_generation_id: 'gen12345678' } }),
					note('b', 2, { target: { kind: 'library_item', library_item_id: 'u1' } })
				]
			}
		});
		const session = new NotesSession({ kind: 'library_item', libraryItemId: 'u1' });
		await session.load();
		const { view, refresh } = await mountPanel(session);
		refresh();
		const groups = [...view.target.querySelectorAll('[data-note-group]')].map((g) => g.textContent);
		expect(groups[0]).toContain('From generation gen12345 · output 2');
		expect(groups[1]).toContain('This library item');
	});
});
