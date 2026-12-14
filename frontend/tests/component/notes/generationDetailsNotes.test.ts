// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { A1111_TOOL, BOOMERANG_TOOL, CORE_TOOLS } from '../fixtures/mediaToolCatalog';
import { settle } from '../helpers/settle';

const openMediaTool = vi.fn();
const openToolShortcut = vi.fn();
const listMediaTools = vi.fn();
const toastShow = vi.fn();
const goto = vi.fn();
const listGenerationNotes = vi.fn();

vi.mock('$lib/components/plugins/PluginSlot.svelte', async () => ({
	default: (await import('../fixtures/PluginSlotStub.svelte')).default
}));
vi.mock('$lib/media-tools/open', () => ({
	openMediaTool: (...args: unknown[]) => openMediaTool(...args)
}));
vi.mock('$lib/tool-tabs/openShortcut', () => ({
	openToolShortcut: (...args: unknown[]) => openToolShortcut(...args)
}));
vi.mock('$lib/services/api/mediaTools', () => ({ listMediaTools: (...args: unknown[]) => listMediaTools(...args) }));
vi.mock('$lib/components/workbench/renderers/MeshPreview.svelte', async () => ({
	default: (await import('../fixtures/MeshPreviewStub.svelte')).default
}));
vi.mock('$app/navigation', () => ({ goto: (...args: unknown[]) => goto(...args) }));
vi.mock('$lib/stores/toast', () => ({
	toasts: {
		show: (...args: unknown[]) => toastShow(...args),
		success: vi.fn(),
		error: vi.fn(),
		info: vi.fn(),
		warning: vi.fn()
	}
}));
vi.mock('$lib/services/api/index', () => ({
	api: {
		getOrganizeProvenance: vi.fn(() => Promise.resolve({ success: true, data: [] })),
		getClient: vi.fn(() => ({
			get: vi.fn().mockRejectedValue(new Error('not mocked')),
			post: vi.fn().mockRejectedValue(new Error('not mocked')),
			put: vi.fn().mockRejectedValue(new Error('not mocked'))
		})),
		getGenerationParams: vi.fn().mockResolvedValue({ success: true, data: { parameters: {}, models: [] } }),
		getGenerationById: vi.fn().mockResolvedValue({ success: false, error: 'not mocked' }),
		getTags: vi.fn().mockResolvedValue({ success: true, data: { tags: [] } }),
		listGenerationNotes: (...args: unknown[]) => listGenerationNotes(...args),
		getNoteTags: vi.fn().mockResolvedValue({ success: true, data: [] }),
		getBaseURL: vi.fn(() => ''),
		getFileURL: vi.fn((id: string) => `/api/media/files/${id}`),
		getToken: vi.fn(() => null),
		setOnAuthExpired: vi.fn(),
		setOnTokenRefreshed: vi.fn()
	}
}));

const { default: GenerationDetailsModal } = await import('$lib/components/modals/GenerationDetailsModal.svelte');
const { resetMediaToolCatalog } = await import('$lib/media-tools/catalog');
const { unregisterMediaTools } = await import('$lib/tools/tools');
const { createClassComponent } = await import('svelte/legacy');
const { flushSync } = await import('svelte');

function generation(fileType: string, extra: Record<string, unknown> = {}) {
	const ext = fileType === 'image' ? 'png' : fileType === 'video' ? 'mp4' : fileType === 'audio' ? 'wav' : 'glb';
	return {
		id: 'gen-row',
		preset_id: 'preset-a',
		form_data: {},
		status: 'completed' as const,
		progress: 1,
		created_at: '2026-01-01T00:00:00Z',
		updated_at: '2026-01-01T00:00:00Z',
		segments: [],
		rating: 0,
		is_favorite: false,
		files: [
			{
				id: 42,
				file_path: `/outputs/gen-row/0.${ext}`,
				file_type: fileType,
				is_final: true,
				width: 512,
				height: 512,
				created_at: '2026-01-01T00:00:00Z'
			}
		],
		...extra
	};
}

let destroy: (() => void) | undefined;

function mountModal(gen: Record<string, unknown>, props: Record<string, unknown> = {}) {
	const target = document.createElement('div');
	document.body.appendChild(target);
	const component = createClassComponent({
		component: GenerationDetailsModal as never,
		target,
		props: { generation: gen as never, isOpen: true, ...props }
	});
	destroy = () => {
		component.$destroy();
		target.remove();
	};
	return component;
}

async function open(gen: Record<string, unknown>, props: Record<string, unknown> = {}) {
	const component = mountModal(gen, props);
	await settle();
	flushSync();
	return component;
}


function note(id: string, number: number, over: Record<string, unknown> = {}) {
	return {
		id,
		number,
		target: { kind: 'output', output_id: '42', generation_id: 'gen-row', output_index: 0 },
		status: 'open',
		resolved_by: null,
		resolved_by_label: null,
		resolved_at: null,
		text: `note ${id}`,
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

function notesPayload(notes: unknown[], mediaType = 'image') {
	const open = notes.length;
	return {
		success: true,
		data: {
			generation_id: 'gen-row',
			counts: { open, resolved: 0, total: open, unread: 0 },
			outputs: [{ output_id: '42', output_index: 0, media_type: mediaType, thumbnail_url: null, counts: { open, resolved: 0, total: open, unread: 0 }, notes }]
		}
	};
}

const toggle = () => document.body.querySelector<HTMLElement>('[data-notes-toggle]');
const panel = () => document.body.querySelector<HTMLElement>('[data-notes-panel]');

beforeEach(() => {
	listGenerationNotes.mockReset();
	goto.mockReset();
	listMediaTools.mockReset();
	listMediaTools.mockResolvedValue([...CORE_TOOLS, BOOMERANG_TOOL, A1111_TOOL]);
	resetMediaToolCatalog();
	unregisterMediaTools((tool) => !!tool.catalogToolId);
});

afterEach(() => {
	destroy?.();
	destroy = undefined;
	document.body.innerHTML = '';
});

describe('GenerationDetailsModal notes', () => {
	it('opens the notes panel with a count on the toggle and pins on the stage when notes exist', async () => {
		listGenerationNotes.mockResolvedValue(notesPayload([note('n1', 1), note('n2', 2, { pin: null })]));
		await open(generation('image'));
		await settle(6);
		flushSync();
		expect(toggle()?.textContent?.replace(/\s+/g, ' ').trim()).toBe('Notes 2');
		expect(toggle()?.getAttribute('aria-pressed')).toBe('true');
		expect(panel()).not.toBeNull();
		expect(document.body.querySelectorAll('[data-note-row]')).toHaveLength(2);
		expect(document.body.querySelector('[data-details-stage] [data-pin-marker="n1"]')).not.toBeNull();
		expect(document.body.querySelector('[data-details-stage] [data-pin-marker="n2"]')).toBeNull();
		expect(listGenerationNotes).toHaveBeenCalledWith('gen-row');
	});

	it('hides every other column card in notes mode and brings them back when the toggle is off', async () => {
		listGenerationNotes.mockResolvedValue(notesPayload([note('n1', 1)]));
		await open(generation('image'));
		await settle(6);
		flushSync();
		const info = document.body.querySelector('[data-details-info]')!;
		expect(panel()).not.toBeNull();
		expect(info.querySelector('[data-details-panel]')).toBeNull();
		expect(info.querySelector('[data-details-section]')).toBeNull();
		toggle()!.click();
		await settle(3);
		flushSync();
		expect(panel()).toBeNull();
		expect(info.querySelector('[data-details-panel]')).not.toBeNull();
	});

	it('keeps the panel closed when there are no notes and opens it from the toggle with an empty state', async () => {
		listGenerationNotes.mockResolvedValue(notesPayload([]));
		await open(generation('image'));
		await settle(3);
		flushSync();
		expect(panel()).toBeNull();
		expect(toggle()?.getAttribute('aria-pressed')).toBe('false');
		toggle()!.click();
		await settle(2);
		flushSync();
		expect(panel()?.textContent).toContain('No notes on this output');
	});

	it('shows an unread dot while a reply from Claude is waiting', async () => {
		listGenerationNotes.mockResolvedValue(notesPayload([note('n1', 1, { unread_count: 1, has_unread_reply: true, message_count: 1 })]));
		await open(generation('image'));
		await settle(3);
		flushSync();
		expect(toggle()?.querySelector('[data-notes-unread]')).not.toBeNull();
		expect(document.body.querySelector('[data-note-new]')?.textContent).toContain('1 new from Claude');
	});

	it('arms the stage when Add note is pressed and cancels on Escape without closing the modal', async () => {
		listGenerationNotes.mockResolvedValue(notesPayload([note('n1', 1)]));
		const onClose = vi.fn();
		await open(generation('image'), { onClose });
		await settle(3);
		flushSync();
		document.body.querySelector<HTMLButtonElement>('[data-note-add]')!.click();
		await settle(2);
		flushSync();
		expect(document.body.querySelector('[data-note-composer]')).not.toBeNull();
		expect(document.body.querySelector('[data-pin-capture]')).not.toBeNull();
		window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
		await settle(2);
		flushSync();
		expect(document.body.querySelector('[data-note-composer]')).toBeNull();
		expect(onClose).not.toHaveBeenCalled();
	});

	it('keeps the failure alert above the Notes card for a failed generation that has outputs', async () => {
		listGenerationNotes.mockResolvedValue(notesPayload([note('n1', 1)]));
		await open(generation('image', { status: 'failed', error_message: 'GPU ran out of memory', error_contact_admin: true }));
		await settle(6);
		flushSync();
		const column = document.body.querySelector('[data-notes-column]')!;
		expect(column.querySelector('[data-notes-failure]')).not.toBeNull();
		expect(panel()).not.toBeNull();
		expect(column.querySelector('[data-notes-failure]')!.compareDocumentPosition(panel()!) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
		expect(document.body.querySelector('[data-details-panel]')).toBeNull();
	});

	it('does not offer notes while the generation has not completed', async () => {
		listGenerationNotes.mockResolvedValue(notesPayload([]));
		await open(generation('image', { status: 'failed', files: [] }));
		await settle(3);
		expect(toggle()).toBeNull();
		expect(listGenerationNotes).not.toHaveBeenCalled();
	});

	it('swaps the native video controls for the note timeline once the clip reports its length', async () => {
		listGenerationNotes.mockResolvedValue(notesPayload([note('n1', 1, { time: { start_ms: 2400, end_ms: 3100 }, pin: null })], 'video'));
		await open(generation('video'));
		await settle(3);
		flushSync();
		const video = document.body.querySelector('video') as HTMLVideoElement;
		expect(video.controls).toBe(false);
		Object.defineProperty(video, 'duration', { configurable: true, value: 5 });
		video.dispatchEvent(new Event('loadedmetadata'));
		await settle(2);
		flushSync();
		const timeline = document.body.querySelector('[data-video-timeline]');
		expect(timeline).not.toBeNull();
		expect(timeline!.textContent).toContain('0s');
		expect(timeline!.querySelector('[data-timeline-clock]')?.textContent).toBe('0.0s / 5.0s');
		expect(timeline!.querySelector('[data-timeline-marker="n1"]')).not.toBeNull();
	});
});
