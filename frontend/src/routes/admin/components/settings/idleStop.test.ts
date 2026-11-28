import { describe, it, expect } from 'vitest';
import { IDLE_STOP_KEY, normalizeIdleStopMinutes, parseIdleStopInput } from './idleStop';
import { computeDirtyGroups, SETTINGS_KEY_GROUP } from './settingsGroups';

describe('normalizeIdleStopMinutes', () => {
	it('treats a missing setting as off', () => {
		expect(normalizeIdleStopMinutes(undefined)).toBe(0);
		expect(normalizeIdleStopMinutes(null)).toBe(0);
	});

	it('keeps whole non-negative numbers', () => {
		expect(normalizeIdleStopMinutes(0)).toBe(0);
		expect(normalizeIdleStopMinutes(30)).toBe(30);
		expect(normalizeIdleStopMinutes('45')).toBe(45);
	});

	it('floors fractions and rejects negatives and garbage', () => {
		expect(normalizeIdleStopMinutes(7.9)).toBe(7);
		expect(normalizeIdleStopMinutes(-5)).toBe(0);
		expect(normalizeIdleStopMinutes('abc')).toBe(0);
		expect(normalizeIdleStopMinutes(Number.NaN)).toBe(0);
	});
});

describe('parseIdleStopInput', () => {
	it('accepts zero and positive integers', () => {
		expect(parseIdleStopInput('0')).toBe(0);
		expect(parseIdleStopInput('20')).toBe(20);
	});

	it('rounds fractions to whole minutes', () => {
		expect(parseIdleStopInput('2.6')).toBe(3);
	});

	it('rejects empty, negative and non-numeric input', () => {
		expect(parseIdleStopInput('')).toBeNull();
		expect(parseIdleStopInput('-1')).toBeNull();
		expect(parseIdleStopInput('x')).toBeNull();
	});
});

describe('idle stop setting key', () => {
	it('belongs to the generation group', () => {
		expect(SETTINGS_KEY_GROUP[IDLE_STOP_KEY]).toBe('generation');
		expect(computeDirtyGroups([IDLE_STOP_KEY])).toEqual(new Set(['generation']));
	});
});
