// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { flushSync } from 'svelte';
import { settle } from '../helpers/settle';

vi.mock('$lib/components/workbench/renderers/MeshPreview.svelte', async () => ({
	default: (await import('../fixtures/MeshPreviewStub.svelte')).default
}));

const listLibraryItemNotes = vi.fn();
const getLibraryFacets = vi.fn();
const listLibraryItems = vi.fn();

vi.mock('$lib/services/api/index', () => ({
	api: {
		getOrganizeProvenance: vi.fn(() => Promise.resolve({ success: true, data: [] })),
		getGenerationById: vi.fn().mockResolvedValue({ success: false }),
		getGenerationParams: vi.fn().mockResolvedValue({ success: true, data: { parameters: {}, models: [] } }),
		listLibraryItemNotes: (...args: unknown[]) => listLibraryItemNotes(...args),
		getNoteTags: vi.fn().mockResolvedValue({ success: true, data: [] }),
		getLibraryFacets: (...args: unknown[]) => getLibraryFacets(...args),
		listLibraryItems: (...args: unknown[]) => listLibraryItems(...args),
		listCollections: vi.fn().mockResolvedValue({ success: true, data: [] }),
		getClient: vi.fn(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn() })),
		getBaseURL: vi.fn(() => ''),
		getToken: vi.fn(() => null),
		setOnAuthExpired: vi.fn(),
		setOnTokenRefreshed: vi.fn(),
		listPresets: vi.fn().mockResolvedValue({ success: true, data: [] }),
		getTags: vi.fn().mockResolvedValue({ success: true, data: { tags: [] } })
	}
}));

const { default: LibraryItemModal } = await import('$lib/components/library/LibraryItemModal.svelte');
const { default: LibraryCard } = await import('../../../src/routes/library/components/LibraryCard.svelte');
const { default: LibraryToolbar } = await import('../../../src/routes/library/components/LibraryToolbar.svelte');
const { default: LibraryNotesSummary } = await import('../../../src/routes/library/components/LibraryNotesSummary.svelte');
const { libraryStore } = await import('$lib/stores/library');
const { createClassComponent } = await import('svelte/legacy');
const { mount, unmount } = await import('svelte');

function item(over: Record<string, unknown> = {}) {
	return {
		id: 'u1',
		filename: 'u1.png',
		original_filename: 'flask.png',
		media_type: 'image',
		mime_type: 'image/png',
		url: '/api/media/uploads/u1.png',
		width: 512,
		height: 512,
		size: 2048,
		created_at: '2026-11-12T20:49:00Z',
		tags: [],
		is_favorite: false,
		...over
	};
}

function note(id: string, number: number, target: Record<string, unknown>) {
	return {
		id,
		number,
		target,
		status: 'open',
		resolved_by: null,
		resolved_by_label: null,
		resolved_at: null,
		text: `note ${id}`,
		tags: [],
		pin: { kind: 'point', x: 0.4, y: 0.4 },
		time: null,
		origin: 'ui',
		origin_label: null,
		message_count: 0,
		unread_count: 0,
		has_unread_reply: false,
		linked_generation_ids: [],
		last_activity_at: '',
		created_at: '2026-11-20T10:00:00Z',
		updated_at: ''
	};
}

let destroy: (() => void) | undefined;

afterEach(() => {
	destroy?.();
	destroy = undefined;
	document.body.innerHTML = '';
});

describe('LibraryItemModal notes', () => {
	function open(props: Record<string, unknown> = {}) {
		const target = document.createElement('div');
		document.body.appendChild(target);
		const component = createClassComponent({
			component: LibraryItemModal as never,
			target,
			props: { item: item(), onClose: vi.fn(), onDeleteRequest: vi.fn(), ...props }
		});
		destroy = () => {
			component.$destroy();
			target.remove();
		};
	}

	beforeEach(() => {
		listLibraryItemNotes.mockReset();
	});

	it('groups the source output notes and the item own notes', async () => {
		listLibraryItemNotes.mockResolvedValue({
			success: true,
			data: {
				library_item_id: 'u1',
				source: { generation_id: 'gen12345678', output_id: 'o9' },
				counts: { open: 2, resolved: 0, total: 2, unread: 0 },
				notes: [
					note('a', 1, { kind: 'output', output_id: 'o9', generation_id: 'gen12345678', output_index: 1, from_generation_id: 'gen12345678' }),
					note('b', 2, { kind: 'library_item', library_item_id: 'u1' })
				]
			}
		});
		open();
		await settle(4);
		flushSync();
		expect(listLibraryItemNotes).toHaveBeenCalledWith('u1');
		const groups = [...document.body.querySelectorAll('[data-note-group]')].map((g) => g.textContent?.replace(/\s+/g, ' ').trim());
		expect(groups[0]).toContain('From generation gen12345 · output 2');
		expect(groups[1]).toContain('This library item');
		expect(document.body.querySelector('[data-notes-toggle]')?.textContent?.replace(/\s+/g, ' ').trim()).toBe('Notes 2');
		expect(document.body.querySelector('[data-details-stage] [data-pin-marker="a"]')).not.toBeNull();
		expect(document.body.querySelector('[data-details-info]')?.textContent).not.toContain('Parameters');
	});

	it('hides the File, Tags and Source cards in notes mode and restores them when toggled off', async () => {
		listLibraryItemNotes.mockResolvedValue({
			success: true,
			data: { library_item_id: 'u1', source: null, counts: { open: 1, resolved: 0, total: 1, unread: 0 }, notes: [note('b', 1, { kind: 'library_item', library_item_id: 'u1' })] }
		});
		open();
		await settle(4);
		flushSync();
		const info = document.body.querySelector('[data-details-info]')!;
		expect(document.body.querySelector('[data-notes-panel]')).not.toBeNull();
		expect(info.querySelector('[data-details-section]')).toBeNull();
		document.body.querySelector<HTMLElement>('[data-notes-toggle]')!.click();
		await settle(3);
		flushSync();
		expect(document.body.querySelector('[data-notes-panel]')).toBeNull();
		expect(info.querySelector('[data-details-section="library-file"]')).not.toBeNull();
		expect(info.querySelector('[data-details-section="library-tags"]')).not.toBeNull();
	});

	it('shows the empty state for an uploaded item once Notes is opened', async () => {
		listLibraryItemNotes.mockResolvedValue({
			success: true,
			data: { library_item_id: 'u1', source: null, counts: { open: 0, resolved: 0, total: 0, unread: 0 }, notes: [] }
		});
		open();
		await settle(4);
		flushSync();
		expect(document.body.querySelector('[data-notes-panel]')).toBeNull();
		document.body.querySelector<HTMLElement>('[data-notes-toggle]')!.click();
		await settle(2);
		flushSync();
		expect(document.body.querySelector('[data-notes-panel]')?.textContent).toContain('No notes on this item');
	});

	it('does not offer notes on a mesh', async () => {
		open({ item: item({ media_type: 'mesh', url: '/m.glb' }) });
		await settle(4);
		expect(document.body.querySelector('[data-notes-toggle]')).toBeNull();
		expect(listLibraryItemNotes).not.toHaveBeenCalled();
	});
});

describe('Library tiles and filter', () => {
	it('shows the open count and Reply badge on a tile', async () => {
		const target = document.createElement('div');
		document.body.appendChild(target);
		const component = createClassComponent({
			component: LibraryCard as never,
			target,
			props: { item: item({ notes_open: 2, notes_total: 3, has_unread_reply: true }), tile: { width: 320, height: 160 } }
		});
		destroy = () => {
			component.$destroy();
			target.remove();
		};
		expect(target.querySelector('[data-note-badge]')?.textContent?.trim()).toBe('2');
		expect(target.querySelector('[data-note-reply-badge]')).not.toBeNull();
	});

	it('toggles Has open notes from the toolbar with the facet count and clears from the summary', async () => {
		listLibraryItems.mockResolvedValue({ success: true, data: { items: [], total: 0, limit: 24, offset: 0 } });
		getLibraryFacets.mockResolvedValue({ success: true, data: { media_types: {}, has_open_notes: 5 } });
		libraryStore.clearFilters();
		await libraryStore.loadFacets();
		const target = document.createElement('div');
		document.body.appendChild(target);
		const toolbar = createClassComponent({
			component: LibraryToolbar as never,
			target,
			props: { onOpenAddTag: () => {}, onPickFiles: () => {}, onOpenDeleteByCriteria: () => {} }
		});
		const summaryTarget = document.createElement('div');
		document.body.appendChild(summaryTarget);
		const summary = mount(LibraryNotesSummary, { target: summaryTarget });
		destroy = () => {
			toolbar.$destroy();
			unmount(summary);
			target.remove();
			summaryTarget.remove();
		};
		await settle();
		flushSync();
		const button = target.querySelector<HTMLElement>('[data-library-notes-filter]')!;
		expect(button.textContent?.replace(/\s+/g, ' ').trim()).toBe('Has open notes 5');
		button.click();
		await settle();
		flushSync();
		expect(listLibraryItems.mock.calls.at(-1)?.[0]).toMatchObject({ has_open_notes: true });
		expect(button.getAttribute('aria-pressed')).toBe('true');
		expect(summaryTarget.textContent).toContain('Showing library items with open notes');
		[...summaryTarget.querySelectorAll('button')].find((b) => b.textContent?.includes('Clear filter'))!.click();
		await settle();
		flushSync();
		expect(listLibraryItems.mock.calls.at(-1)?.[0]).not.toHaveProperty('has_open_notes');
		expect(summaryTarget.querySelector('[data-library-notes-summary]')).toBeNull();
	});
});
