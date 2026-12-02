import { describe, expect, it } from 'vitest';
import type { PluginSettingSchema } from '$lib/stores/plugins';
import {
	addChip,
	clampRange,
	connectionTestProvider,
	formatRange,
	groupPluginSettings,
	liveSelectOptions,
	parseChips,
	rangeBounds,
	remainingSuggestions,
	removeChip
} from './pluginSettingGroups';

const entry = (over: Partial<PluginSettingSchema>): PluginSettingSchema => ({
	name: 'a',
	type: 'string',
	label: 'A',
	...over
});

describe('groupPluginSettings', () => {
	it('keeps a manifest without groups as one unlabelled group in order', () => {
		const groups = groupPluginSettings([entry({ name: 'a' }), entry({ name: 'b' })]);

		expect(groups).toHaveLength(1);
		expect(groups[0].label).toBeNull();
		expect(groups[0].entries.map((e) => e.name)).toEqual(['a', 'b']);
	});

	it('groups by first appearance and keeps entries together', () => {
		const groups = groupPluginSettings([
			entry({ name: 'a', group: 'Connection' }),
			entry({ name: 'b', group: 'Placement' }),
			entry({ name: 'c', group: 'Connection' }),
			entry({ name: 'd' })
		]);

		expect(groups.map((g) => g.label)).toEqual(['Connection', 'Placement', null]);
		expect(groups[0].entries.map((e) => e.name)).toEqual(['a', 'c']);
	});

	it('handles a missing schema', () => {
		expect(groupPluginSettings(undefined)).toEqual([]);
	});
});

describe('chips', () => {
	it('parses a comma separated value, trimming and deduplicating', () => {
		expect(parseChips(' 13.0, 12.9 ,13.0,,')).toEqual(['13.0', '12.9']);
		expect(parseChips('')).toEqual([]);
		expect(parseChips(undefined)).toEqual([]);
	});

	it('adds and removes chips keeping the stored comma format', () => {
		expect(addChip('13.0', '12.9')).toBe('13.0,12.9');
		expect(addChip('13.0', '13.0')).toBe('13.0');
		expect(removeChip('13.0,12.9', '13.0')).toBe('12.9');
		expect(removeChip('13.0', '13.0')).toBe('');
	});

	it('offers only suggestions that are not chosen yet', () => {
		expect(remainingSuggestions('13.0', ['13.0', '12.9'])).toEqual(['12.9']);
		expect(remainingSuggestions('', undefined)).toEqual([]);
	});
});

describe('range', () => {
	const schema = entry({ type: 'number', widget: 'range', min: 0, max: 1, step: 0.01, default: 0.98 });

	it('reads bounds with a step fallback', () => {
		expect(rangeBounds(schema)).toEqual({ min: 0, max: 1, step: 0.01 });
		expect(rangeBounds(entry({ min: 0, max: 100 })).step).toBe(1);
	});

	it('clamps and falls back to the default', () => {
		expect(clampRange(2, schema)).toBe(1);
		expect(clampRange(-1, schema)).toBe(0);
		expect(clampRange('', schema)).toBe(0.98);
		expect(clampRange('0.5', schema)).toBe(0.5);
	});

	it('formats to the step precision', () => {
		expect(formatRange(0.98, schema)).toBe('0.98');
		expect(formatRange(1, entry({ min: 0, max: 10, step: 1 }))).toBe('1');
	});
});

describe('liveSelectOptions', () => {
	const options = [{ value: 'a', label: 'A' }];

	it('adds an automatic choice when the setting is optional', () => {
		expect(liveSelectOptions(options, 'a', false).map((o) => o.value)).toEqual(['', 'a']);
		expect(liveSelectOptions(options, 'a', true).map((o) => o.value)).toEqual(['a']);
	});

	it('keeps a stored value that the live list no longer offers', () => {
		const result = liveSelectOptions(options, 'gone', true);

		expect(result[0]).toMatchObject({ value: 'gone', label: 'gone' });
	});
});

describe('connectionTestProvider', () => {
	it('only applies to a secret setting that names a provider', () => {
		expect(connectionTestProvider(entry({ is_secret: true, test_connection: 'runpod' }))).toBe('runpod');
		expect(connectionTestProvider(entry({ test_connection: 'runpod' }))).toBeNull();
		expect(connectionTestProvider(entry({ is_secret: true }))).toBeNull();
	});
});
