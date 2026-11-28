import { describe, it, expect } from 'vitest';
import { REMOTE_AUTO_FETCH_KEY, normalizeRemoteAutoFetch } from './remoteAutoFetch';
import { computeDirtyGroups, SETTINGS_KEY_GROUP } from './settingsGroups';

describe('normalizeRemoteAutoFetch', () => {
	it('treats a missing setting as on', () => {
		expect(normalizeRemoteAutoFetch(undefined)).toBe(true);
		expect(normalizeRemoteAutoFetch(null)).toBe(true);
	});

	it('reads boolean and string true as on', () => {
		expect(normalizeRemoteAutoFetch(true)).toBe(true);
		expect(normalizeRemoteAutoFetch('true')).toBe(true);
	});

	it('reads boolean and string false as off', () => {
		expect(normalizeRemoteAutoFetch(false)).toBe(false);
		expect(normalizeRemoteAutoFetch('false')).toBe(false);
	});
});

describe('remote auto fetch setting key', () => {
	it('belongs to the generation group', () => {
		expect(SETTINGS_KEY_GROUP[REMOTE_AUTO_FETCH_KEY]).toBe('generation');
		expect(computeDirtyGroups([REMOTE_AUTO_FETCH_KEY])).toEqual(new Set(['generation']));
	});
});
