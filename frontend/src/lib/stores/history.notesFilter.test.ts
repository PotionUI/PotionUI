import { describe, it, expect, vi, beforeEach } from 'vitest';
import { get } from 'svelte/store';

const mockGetGenerationHistory = vi.fn();

vi.mock('$lib/services/api/index', () => ({
	api: {
		getGenerationHistory: (...args: unknown[]) => mockGetGenerationHistory(...args),
		getHistoryFacets: vi.fn(),
		getTags: vi.fn()
	}
}));

import { buildHistoryRequest, historyQueryKey, historyStore } from './history';

describe('the History open notes filter', () => {
	beforeEach(() => {
		vi.clearAllMocks();
		historyStore.reset();
		mockGetGenerationHistory.mockResolvedValue({ success: true, data: { generations: [], total: 0 } });
	});

	it('sends nothing until the filter is on', () => {
		expect(buildHistoryRequest(get(historyStore)).hasOpenNotes).toBeUndefined();
	});

	it('asks the server for generations with open notes from the first page', async () => {
		historyStore.setPage(4);
		historyStore.setFilter('hasOpenNotes', true);
		const state = get(historyStore);
		expect(state.currentPage).toBe(1);
		expect(buildHistoryRequest(state).hasOpenNotes).toBe(true);
		await historyStore.loadGenerations();
		expect(mockGetGenerationHistory).toHaveBeenLastCalledWith(expect.objectContaining({ hasOpenNotes: true }));
	});

	it('changes the list identity and clears with the other filters', () => {
		const before = historyQueryKey(get(historyStore));
		historyStore.setFilter('hasOpenNotes', true);
		expect(historyQueryKey(get(historyStore))).not.toBe(before);
		historyStore.clearFilters();
		expect(get(historyStore).filters.hasOpenNotes).toBe(false);
		expect(buildHistoryRequest(get(historyStore)).hasOpenNotes).toBeUndefined();
	});
});
