import { describe, it, expect, vi, beforeEach } from 'vitest';

const { setIdle, toast } = vi.hoisted(() => ({
	setIdle: vi.fn(),
	toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() }
}));

vi.mock('$lib/services/admin-api', () => ({
	setComputeIdleStop: (...a: unknown[]) => setIdle(...a)
}));
vi.mock('$lib/stores/toast', () => ({ toasts: toast }));
vi.mock('$lib/utils/logger', () => ({
	getApiErrorMessage: (_e: unknown, fallback: string) => fallback
}));

import { setIdleStop } from './computeIdleActions';
import type { ProvisionedCompute } from '$lib/services/admin-api';

const row = { id: 'r1', profile_name: 'Pod A', status: 'running' } as ProvisionedCompute;

beforeEach(() => {
	vi.clearAllMocks();
});

describe('setIdleStop', () => {
	it('sends the minutes for the row and returns the updated row', async () => {
		setIdle.mockResolvedValue({ success: true, data: { ...row, idle_stop_minutes: 15 } });

		expect((await setIdleStop(row, 15))?.idle_stop_minutes).toBe(15);
		expect(setIdle).toHaveBeenCalledWith('r1', 15);
	});

	it('sends null to fall back to the global setting', async () => {
		setIdle.mockResolvedValue({ success: true, data: { ...row, idle_stop_minutes: null } });

		await setIdleStop(row, null);

		expect(setIdle).toHaveBeenCalledWith('r1', null);
	});

	it('toasts the server message and returns null on failure', async () => {
		setIdle.mockResolvedValue({ success: false, message: 'nope' });

		expect(await setIdleStop(row, 5)).toBeNull();
		expect(toast.error).toHaveBeenCalledWith('nope');
	});

	it('toasts a fallback when the request throws', async () => {
		setIdle.mockRejectedValue(new Error('boom'));

		expect(await setIdleStop(row, 5)).toBeNull();
		expect(toast.error).toHaveBeenCalledWith('Failed to change stop-when-idle');
	});
});
