export const IDLE_STOP_KEY = 'provisioning.idle_stop_minutes';

export function normalizeIdleStopMinutes(value: unknown): number {
	const n = typeof value === 'string' ? Number(value) : value;
	if (typeof n !== 'number' || !Number.isFinite(n) || n < 0) return 0;
	return Math.floor(n);
}

export function parseIdleStopInput(raw: string): number | null {
	if (raw.trim() === '') return null;
	const n = Number(raw);
	if (!Number.isFinite(n) || n < 0) return null;
	return Math.round(n);
}
