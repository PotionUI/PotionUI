import type { ModelPackage, ModelPackageInput, ModelPackageItem } from '$lib/services/admin-api';

export interface ModelPackageDraft {
	name: string;
	description: string;
	items: ModelPackageItem[];
}

export interface ItemLabelContext {
	presetNames: Record<string, string>;
	modeLabels: Record<string, Record<string, string>>;
	modelNames: Record<string, string>;
	modelTypes: Record<string, string>;
}

export interface ItemLabel {
	title: string;
	detail: string;
}

export function emptyPackageDraft(): ModelPackageDraft {
	return { name: '', description: '', items: [] };
}

export function draftFromPackage(pkg: ModelPackage): ModelPackageDraft {
	return { name: pkg.name, description: pkg.description ?? '', items: pkg.items.map((item) => ({ ...item })) };
}

export function packageItemKey(item: ModelPackageItem): string {
	return item.kind === 'mode' ? `mode:${item.preset_id}` : `model:${item.model_id}`;
}

export function addPackageItem(items: ModelPackageItem[], item: ModelPackageItem): ModelPackageItem[] {
	const key = packageItemKey(item);
	const existing = items.find((candidate) => packageItemKey(candidate) === key);
	if (!existing) return [...items, item];
	if (existing.kind !== 'mode' || item.kind !== 'mode') return items;
	const modes = [...new Set([...existing.modes, ...item.modes])];
	return items.map((candidate) => (candidate === existing ? { ...existing, modes } : candidate));
}

export function setPresetModes(items: ModelPackageItem[], presetId: string, modes: readonly string[]): ModelPackageItem[] {
	const key = `mode:${presetId}`;
	const unique = [...new Set(modes)];
	if (unique.length === 0) return items.filter((item) => packageItemKey(item) !== key);
	return items.map((item) => (packageItemKey(item) === key ? { kind: 'mode', preset_id: presetId, modes: unique } : item));
}

export function removePackageItem(items: ModelPackageItem[], item: ModelPackageItem): ModelPackageItem[] {
	const key = packageItemKey(item);
	return items.filter((existing) => packageItemKey(existing) !== key);
}

export function describePackageItem(item: ModelPackageItem, context: ItemLabelContext): ItemLabel {
	if (item.kind === 'mode') {
		const labels = context.modeLabels[item.preset_id];
		const known = labels ? Object.keys(labels) : [];
		const everyMode = known.length > 0 && known.every((mode) => item.modes.includes(mode));
		return {
			title: context.presetNames[item.preset_id] || item.preset_id,
			detail: everyMode ? 'all modes' : item.modes.map((mode) => labels?.[mode] || mode).join(', ')
		};
	}
	return { title: context.modelNames[item.model_id] || 'Library model', detail: context.modelTypes[item.model_id] || 'Model' };
}

export function buildPackagePayload(draft: ModelPackageDraft): ModelPackageInput {
	const description = draft.description.trim();
	return {
		name: draft.name.trim(),
		...(description ? { description } : {}),
		items: draft.items
	};
}

export function canSavePackage(draft: ModelPackageDraft): boolean {
	return draft.name.trim() !== '' && draft.items.length > 0;
}

export function packageItemCountLabel(count: number): string {
	return count === 1 ? '1 item' : `${count} items`;
}

export function togglePackageId(ids: readonly string[], id: string): string[] {
	return ids.includes(id) ? ids.filter((existing) => existing !== id) : [...ids, id];
}

export function packageNamesFor(ids: readonly string[] | undefined, packages: readonly ModelPackage[]): string[] {
	if (!ids?.length) return [];
	const byId = new Map(packages.map((pkg) => [pkg.id, pkg.name]));
	return ids.map((id) => byId.get(id)).filter((name): name is string => !!name);
}

export function selectablePackageIds(ids: readonly string[], packages: readonly ModelPackage[]): string[] {
	const known = new Set(packages.map((pkg) => pkg.id));
	return ids.filter((id) => known.has(id));
}
