import { describe, it, expect, vi } from 'vitest';
import type { AxiosInstance } from 'axios';
import { createMcpPushApi } from './mcpPush';

describe('createMcpPushApi', () => {
	it('reads the current user state', async () => {
		const get = vi.fn().mockResolvedValue({ data: { enabled: true, allowed: true } });
		const api = createMcpPushApi({ get } as unknown as AxiosInstance);

		const result = await api.getMcpPush();

		expect(get).toHaveBeenCalledWith('/api/mcp/push');
		expect(result).toEqual({ enabled: true, allowed: true });
	});

	it('PATCHes the user switch', async () => {
		const patch = vi.fn().mockResolvedValue({ data: { enabled: false, allowed: true } });
		const api = createMcpPushApi({ patch } as unknown as AxiosInstance);

		const result = await api.setMcpPush(false);

		expect(patch).toHaveBeenCalledWith('/api/mcp/push', { enabled: false });
		expect(result.enabled).toBe(false);
	});

	it('reads and PATCHes the administrator ceiling on the admin route', async () => {
		const get = vi.fn().mockResolvedValue({ data: { allowed: false } });
		const patch = vi.fn().mockResolvedValue({ data: { allowed: true } });
		const api = createMcpPushApi({ get, patch } as unknown as AxiosInstance);

		const read = await api.getMcpPushCeiling();
		const written = await api.setMcpPushCeiling(true);

		expect(get).toHaveBeenCalledWith('/api/admin/mcp/push');
		expect(read.allowed).toBe(false);
		expect(patch).toHaveBeenCalledWith('/api/admin/mcp/push', { allowed: true });
		expect(written.allowed).toBe(true);
	});
});
