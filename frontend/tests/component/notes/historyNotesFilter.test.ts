// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { settle } from '../helpers/settle';

vi.mock('$lib/services/api/index', () => ({
	api: {
		getModels: vi.fn(),
		getModelTypes: vi.fn(),
		getGenerationHistory: vi.fn(),
		getHistoryFacets: vi.fn(),
		searchPhrasebook: vi.fn(),
		setOnAuthExpired: vi.fn(),
		setOnTokenRefreshed: vi.fn(),
		listPresets: vi.fn().mockResolvedValue({ success: true, data: [] })
	}
}));

const { api } = await import('$lib/services/api/index');
const { historyStore } = await import('$lib/stores/history');
const { default: HistoryToolbar } = await import('../../../src/routes/history/components/HistoryToolbar.svelte');
const { default: HistoryNotesSummary } = await import('../../../src/routes/history/components/HistoryNotesSummary.svelte');
const { createClassComponent } = await import('svelte/legacy');
const { mount, unmount, flushSync } = await import('svelte');

function filters() {
	let state: any;
	historyStore.subscribe((s) => (state = s))();
	return state.filters;
}

describe('History Has open notes filter', () => {
	let destroy: () => void;
	let summary: ReturnType<typeof mount>;
	let summaryTarget: HTMLElement;

	beforeEach(() => {
		vi.mocked(api.getModels).mockResolvedValue({ success: true, data: { models: [], total: 0 } } as never);
		vi.mocked(api.getModelTypes).mockResolvedValue({ success: true, data: { types: [] } } as never);
		vi.mocked(api.getGenerationHistory).mockResolvedValue({ success: true, data: { generations: [], total: 0 } } as never);
		vi.mocked(api.getHistoryFacets).mockResolvedValue({
			success: true,
			data: { modes: [], presets: [], models: [], notes: { open_generations: 8 } }
		} as never);
		historyStore.clearFilters();
		const target = document.createElement('div');
		document.body.appendChild(target);
		const component = createClassComponent({
			component: HistoryToolbar as never,
			target,
			props: { onOpenUpload: () => {}, onOpenAddTag: () => {}, onOpenDeleteByCriteria: () => {} }
		});
		summaryTarget = document.createElement('div');
		document.body.appendChild(summaryTarget);
		summary = mount(HistoryNotesSummary, { target: summaryTarget });
		destroy = () => {
			component.$destroy();
			unmount(summary);
			target.remove();
			summaryTarget.remove();
		};
	});

	afterEach(() => {
		destroy();
		document.body.innerHTML = '';
	});

	function toggle() {
		return document.querySelector<HTMLElement>('[data-history-notes-filter]');
	}

	it('shows the facet count, turns on with a signal state and asks the server', async () => {
		await historyStore.loadFacets();
		await settle();
		flushSync();
		const button = toggle()!;
		expect(button).not.toBeNull();
		expect(button.textContent?.replace(/\s+/g, ' ').trim()).toBe('Has open notes 8');
		expect(button.getAttribute('aria-pressed')).toBe('false');
		button.click();
		await settle();
		flushSync();
		expect(filters().hasOpenNotes).toBe(true);
		expect(vi.mocked(api.getGenerationHistory).mock.calls.at(-1)?.[0]).toMatchObject({ hasOpenNotes: true });
		expect(toggle()!.getAttribute('aria-pressed')).toBe('true');
		expect(summaryTarget.textContent).toContain('Showing generations with open notes');
	});

	it('clears from the summary line', async () => {
		historyStore.setFilter('hasOpenNotes', true);
		await settle();
		flushSync();
		const clear = Array.from(summaryTarget.querySelectorAll('button')).find((b) => b.textContent?.includes('Clear filter'))!;
		clear.click();
		await settle();
		flushSync();
		expect(filters().hasOpenNotes).toBe(false);
		expect(summaryTarget.querySelector('[data-history-notes-summary]')).toBeNull();
	});

	it('is listed as a removable chip among the active filters', async () => {
		historyStore.setFilter('hasOpenNotes', true);
		await settle();
		flushSync();
		const filtersButton = Array.from(document.querySelectorAll('button')).find((b) => b.textContent?.includes('Filters'));
		filtersButton?.click();
		await settle();
		flushSync();
		expect(document.querySelector('[aria-label="Remove Has open notes"]')).not.toBeNull();
	});
});
