export const REMOTE_AUTO_FETCH_KEY = 'remote.auto_fetch_models';

export function normalizeRemoteAutoFetch(value: unknown): boolean {
	if (value === undefined || value === null) return true;
	if (typeof value === 'string') return value.trim().toLowerCase() !== 'false';
	return Boolean(value);
}
