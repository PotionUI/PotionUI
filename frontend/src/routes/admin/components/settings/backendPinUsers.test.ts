import { describe, it, expect } from 'vitest';
import { BACKEND_PIN_USERS_KEY, normalizeBackendPinUsers } from './backendPinUsers';
import { computeDirtyGroups, SETTINGS_KEY_GROUP } from './settingsGroups';

describe('normalizeBackendPinUsers', () => {
	it('treats a missing setting as off', () => {
		expect(normalizeBackendPinUsers(undefined)).toBe(false);
		expect(normalizeBackendPinUsers(null)).toBe(false);
	});

	it('reads boolean and string true as on', () => {
		expect(normalizeBackendPinUsers(true)).toBe(true);
		expect(normalizeBackendPinUsers('true')).toBe(true);
	});

	it('reads boolean and string false as off', () => {
		expect(normalizeBackendPinUsers(false)).toBe(false);
		expect(normalizeBackendPinUsers('false')).toBe(false);
	});
});

describe('backend pin users setting key', () => {
	it('belongs to the generation group', () => {
		expect(SETTINGS_KEY_GROUP[BACKEND_PIN_USERS_KEY]).toBe('generation');
		expect(computeDirtyGroups([BACKEND_PIN_USERS_KEY])).toEqual(new Set(['generation']));
	});
});
