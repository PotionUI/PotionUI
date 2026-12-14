import { describe, it, expect, vi, beforeEach } from 'vitest';

const { stop, start, terminate, clone, toast } = vi.hoisted(() => ({
	stop: vi.fn(),
	start: vi.fn(),
	terminate: vi.fn(),
	clone: vi.fn(),
	toast: { success: vi.fn(), error: vi.fn(), info: vi.fn() }
}));

vi.mock('$lib/services/admin-api', () => ({
	stopProvisionedCompute: (...a: unknown[]) => stop(...a),
	startProvisionedCompute: (...a: unknown[]) => start(...a),
	terminateProvisionedCompute: (...a: unknown[]) => terminate(...a),
	cloneProvisionedCompute: (...a: unknown[]) => clone(...a)
}));
vi.mock('$lib/stores/toast', () => ({ toasts: toast }));
vi.mock('$lib/utils/logger', () => ({
	getApiErrorMessage: (_e: unknown, fallback: string) => fallback
}));

import { stopCompute, startCompute, terminateCompute, cloneCompute } from './provisionedComputeActions';
import type { ProvisionedCompute } from '$lib/services/admin-api';

const row = { id: 'r1', profile_name: 'Pod A', status: 'running' } as ProvisionedCompute;

beforeEach(() => {
	vi.clearAllMocks();
});

describe('stopCompute', () => {
	it('returns the updated row and toasts success', async () => {
		stop.mockResolvedValue({ success: true, data: { ...row, status: 'stopped' } });
		expect((await stopCompute(row))?.status).toBe('stopped');
		expect(toast.success).toHaveBeenCalledWith('"Pod A" stopped');
	});

	it('returns null and toasts the server message on failure', async () => {
		stop.mockResolvedValue({ success: false, message: 'nope' });
		expect(await stopCompute(row)).toBeNull();
		expect(toast.error).toHaveBeenCalledWith('nope');
	});

	it('returns null and toasts the fallback when the request throws', async () => {
		stop.mockRejectedValue(new Error('boom'));
		expect(await stopCompute(row)).toBeNull();
		expect(toast.error).toHaveBeenCalledWith('Failed to stop compute');
	});
});

describe('startCompute', () => {
	it('returns the starting row and toasts info', async () => {
		start.mockResolvedValue({ success: true, data: { ...row, status: 'starting' } });
		expect((await startCompute(row))?.status).toBe('starting');
		expect(toast.info).toHaveBeenCalled();
	});

	it('returns null on failure', async () => {
		start.mockResolvedValue({ success: false });
		expect(await startCompute(row)).toBeNull();
		expect(toast.error).toHaveBeenCalledWith('Failed to start compute');
	});
});

describe('terminateCompute', () => {
	it('treats a row the server no longer has as terminated', async () => {
		terminate.mockResolvedValue({ success: false, error: 'not_found', message: 'No provisioned compute' });
		expect(await terminateCompute(row)).toBe(true);
		expect(toast.error).not.toHaveBeenCalled();
	});

	it('is true and toasts on success', async () => {
		terminate.mockResolvedValue({ success: true });
		expect(await terminateCompute(row)).toBe(true);
		expect(toast.success).toHaveBeenCalledWith('"Pod A" terminated');
	});

	it('is false on failure or throw', async () => {
		terminate.mockResolvedValue({ success: false, message: 'busy' });
		expect(await terminateCompute(row)).toBe(false);
		terminate.mockRejectedValue(new Error('x'));
		expect(await terminateCompute(row)).toBe(false);
		expect(toast.error).toHaveBeenCalledWith('Failed to terminate compute');
	});
});

describe('cloneCompute', () => {
	it('returns the new provisioning row and toasts info', async () => {
		clone.mockResolvedValue({
			success: true,
			data: { ...row, id: 'r2', profile_name: 'Pod A 2', status: 'provisioning' }
		});
		expect((await cloneCompute(row))?.id).toBe('r2');
		expect(clone).toHaveBeenCalledWith('r1');
		expect(toast.info).toHaveBeenCalledWith('Bringing up "Pod A 2"…');
	});

	it('returns null and toasts the server message on failure', async () => {
		clone.mockResolvedValue({ success: false, message: 'name taken' });
		expect(await cloneCompute(row)).toBeNull();
		expect(toast.error).toHaveBeenCalledWith('name taken');
	});

	it('returns null and toasts the fallback when the request throws', async () => {
		clone.mockRejectedValue(new Error('boom'));
		expect(await cloneCompute(row)).toBeNull();
		expect(toast.error).toHaveBeenCalledWith('Failed to rent another GPU');
	});
});
