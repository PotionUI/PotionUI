export const BACKEND_PIN_USERS_KEY = 'generation.backend_pin_users';

export function normalizeBackendPinUsers(value: unknown): boolean {
	if (typeof value === 'string') return value.trim().toLowerCase() === 'true';
	return Boolean(value);
}
