import type { AxiosInstance } from 'axios';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { createGenerationsApi } from './generations';

const client = { get: vi.fn() } as unknown as AxiosInstance;
const generations = createGenerationsApi(client);

describe('getGenerationHistory open notes', () => {
	beforeEach(() => {
		vi.clearAllMocks();
		vi.mocked(client.get).mockResolvedValue({ data: { success: true } });
	});

	it('sends has_open_notes only when the filter is on', async () => {
		await generations.getGenerationHistory({ hasOpenNotes: true, limit: 10 });
		expect(vi.mocked(client.get).mock.calls[0][0]).toContain('has_open_notes=true');
		await generations.getGenerationHistory({ hasOpenNotes: false });
		expect(vi.mocked(client.get).mock.calls[1][0]).not.toContain('has_open_notes');
	});
});
