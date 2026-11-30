import { describe, it, expect } from 'vitest';
import { backendLabel, backendNamesFrom, loadBackendNames } from './backendLabel';

const names = backendNamesFrom([{ id: 'b1', name: 'Local GPU' }]);

describe('backendLabel', () => {
	it('resolves a known id to its display name', () => {
		expect(backendLabel('b1', names)).toBe('Local GPU');
	});
	it('labels an id missing from the backends list as removed', () => {
		expect(backendLabel('gone', names)).toBe('Removed backend');
	});
	it('shows a dash for a null id and while names are not loaded', () => {
		expect(backendLabel(null, names)).toBe('—');
		expect(backendLabel('b1', null)).toBe('—');
	});
});

describe('loadBackendNames', () => {
	it('maps a successful response and returns null on failure', async () => {
		expect(await loadBackendNames(async () => ({ success: true, data: [{ id: 'b1', name: 'A' }] }))).toEqual({ b1: 'A' });
		expect(await loadBackendNames(async () => ({ success: false }))).toBeNull();
		expect(await loadBackendNames(async () => { throw new Error('x'); })).toBeNull();
	});
});
