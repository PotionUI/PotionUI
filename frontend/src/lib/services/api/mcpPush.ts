import type { AxiosInstance } from 'axios';

export interface McpPushState {
	enabled: boolean;
	allowed: boolean;
}

export interface McpPushCeiling {
	allowed: boolean;
}

export function createMcpPushApi(client: AxiosInstance) {
	return {
		async getMcpPush(): Promise<McpPushState> {
			const response = await client.get('/api/mcp/push');
			return response.data;
		},

		async setMcpPush(enabled: boolean): Promise<McpPushState> {
			const response = await client.patch('/api/mcp/push', { enabled });
			return response.data;
		},

		async getMcpPushCeiling(): Promise<McpPushCeiling> {
			const response = await client.get('/api/admin/mcp/push');
			return response.data;
		},

		async setMcpPushCeiling(allowed: boolean): Promise<McpPushCeiling> {
			const response = await client.patch('/api/admin/mcp/push', { allowed });
			return response.data;
		}
	};
}
