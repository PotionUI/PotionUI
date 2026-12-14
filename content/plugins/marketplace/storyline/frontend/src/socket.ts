import type { HostApi } from './api.ts';
import type { SocketFactory } from './store.svelte.ts';

const PATH = '/ws/plugins/storyline';
const RETRY_MIN_MS = 1500;
const RETRY_MAX_MS = 30000;

export function ticketFrom(body: any): string | null {
	const ticket = body?.data?.ticket ?? body?.ticket;
	return typeof ticket === 'string' && ticket ? ticket : null;
}

export function socketUrl(location: { protocol: string; host: string }, ticket: string): string {
	const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
	return `${scheme}://${location.host}${PATH}?ticket=${encodeURIComponent(ticket)}`;
}

export function nextDelay(attempt: number): number {
	return Math.min(RETRY_MAX_MS, RETRY_MIN_MS * 2 ** Math.max(0, attempt));
}

interface RawHost extends HostApi {
	fetchRawFromApp?: (path: string, init?: Record<string, unknown>) => Promise<Response>;
}

export function createSocketFactory(host: RawHost): SocketFactory | null {
	if (typeof WebSocket === 'undefined' || typeof host.fetchRawFromApp !== 'function') return null;
	return (onMessage, onState) => {
		let socket: WebSocket | null = null;
		let stopped = false;
		let attempt = 0;
		let retry: ReturnType<typeof setTimeout> | null = null;

		const schedule = () => {
			if (stopped) return;
			retry = setTimeout(connect, nextDelay(attempt++));
		};

		const connect = async () => {
			if (stopped) return;
			try {
				const response = await host.fetchRawFromApp!('/api/auth/ws-ticket', { method: 'POST', body: { path: PATH } });
				const ticket = response.ok ? ticketFrom(await response.json()) : null;
				if (!ticket || stopped) return schedule();
				const ws = new WebSocket(socketUrl(window.location, ticket));
				socket = ws;
				ws.onopen = () => {
					attempt = 0;
					onState?.(true);
				};
				ws.onmessage = (event) => {
					if (typeof event.data !== 'string' || event.data === 'pong') return;
					try {
						onMessage(JSON.parse(event.data));
					} catch {
						return;
					}
				};
				ws.onclose = () => {
					if (socket === ws) socket = null;
					onState?.(false);
					schedule();
				};
				ws.onerror = () => ws.close();
			} catch {
				schedule();
			}
		};

		void connect();
		return () => {
			stopped = true;
			if (retry) clearTimeout(retry);
			socket?.close();
			socket = null;
			onState?.(false);
		};
	};
}
