import type { PluginSettingSchema } from '$lib/stores/plugins';

export interface PluginSettingGroup {
	id: string;
	label: string | null;
	entries: PluginSettingSchema[];
}

export interface LiveOption {
	value: string;
	label: string;
	detail?: string | null;
}

export function groupPluginSettings(schema: PluginSettingSchema[] | undefined): PluginSettingGroup[] {
	const groups: PluginSettingGroup[] = [];
	for (const entry of schema ?? []) {
		const label = entry.group?.trim() || null;
		let group = groups.find((g) => g.label === label);
		if (!group) {
			group = { id: label ?? 'general', label, entries: [] };
			groups.push(group);
		}
		group.entries.push(entry);
	}
	return groups;
}

export function parseChips(value: unknown): string[] {
	if (Array.isArray(value)) return parseChips(value.join(','));
	if (typeof value !== 'string') return [];
	const seen = new Set<string>();
	for (const part of value.split(',')) {
		const chip = part.trim();
		if (chip) seen.add(chip);
	}
	return [...seen];
}

export function joinChips(chips: string[]): string {
	return parseChips(chips).join(',');
}

export function addChip(value: unknown, chip: string): string {
	return joinChips([...parseChips(value), chip]);
}

export function removeChip(value: unknown, chip: string): string {
	return joinChips(parseChips(value).filter((existing) => existing !== chip));
}

export function remainingSuggestions(value: unknown, suggestions: string[] | undefined): string[] {
	const chosen = new Set(parseChips(value));
	return (suggestions ?? []).filter((suggestion) => !chosen.has(suggestion));
}

export interface RangeBounds {
	min: number;
	max: number;
	step: number;
}

export function rangeBounds(schema: PluginSettingSchema): RangeBounds {
	const min = typeof schema.min === 'number' ? schema.min : 0;
	const max = typeof schema.max === 'number' ? schema.max : 1;
	const step = typeof schema.step === 'number' && schema.step > 0 ? schema.step : (max - min) / 100;
	return { min, max, step };
}

export function clampRange(value: unknown, schema: PluginSettingSchema): number {
	const { min, max } = rangeBounds(schema);
	const fallback = typeof schema.default === 'number' ? schema.default : min;
	const parsed = typeof value === 'number' ? value : Number(value);
	const number = Number.isFinite(parsed) && value !== '' && value !== null ? parsed : fallback;
	return Math.min(max, Math.max(min, number));
}

export function formatRange(value: unknown, schema: PluginSettingSchema): string {
	const { step } = rangeBounds(schema);
	const decimals = Math.min(6, Math.max(0, Math.ceil(-Math.log10(step))));
	return clampRange(value, schema).toFixed(decimals);
}

export function liveSelectOptions(options: LiveOption[], current: unknown, required: boolean | undefined): LiveOption[] {
	const result = [...options];
	const stored = typeof current === 'string' ? current : '';
	if (stored && !result.some((option) => option.value === stored)) {
		result.unshift({ value: stored, label: stored, detail: 'Not in the current list' });
	}
	if (!required) result.unshift({ value: '', label: 'Automatic' });
	return result;
}

export function connectionTestProvider(schema: PluginSettingSchema): string | null {
	return schema.is_secret && schema.test_connection ? schema.test_connection : null;
}
