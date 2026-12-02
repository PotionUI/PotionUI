import type { ModelPackage, ModelPackageInput, ModelPackageItem, PackageSizeTotals } from '$lib/services/admin-api';
import { formatBytesShort } from '$lib/utils/format';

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
	typeLabels?: Record<string, string>;
}

export type ModeItem = Extract<ModelPackageItem, { kind: 'mode' }>;
export type ModelItem = Extract<ModelPackageItem, { kind: 'model' }>;
export type LinkItem = Extract<ModelPackageItem, { kind: 'link' }>;

export interface LinkForm {
	url: string;
	modelType: string;
	filename: string;
	sha256: string;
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
	if (item.kind === 'mode') return `mode:${item.preset_id}`;
	if (item.kind === 'model') return `model:${item.model_id}`;
	return `link:${item.model_type}:${(item.filename || item.url).toLowerCase()}`;
}

export function modeItems(items: readonly ModelPackageItem[]): ModeItem[] {
	return items.filter((item): item is ModeItem => item.kind === 'mode');
}

export function modelItems(items: readonly ModelPackageItem[]): ModelItem[] {
	return items.filter((item): item is ModelItem => item.kind === 'model');
}

export function linkItems(items: readonly ModelPackageItem[]): LinkItem[] {
	return items.filter((item): item is LinkItem => item.kind === 'link');
}

export function packageSummary(items: readonly ModelPackageItem[]): string {
	const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;
	return [
		count(modeItems(items).length, 'preset', 'presets'),
		count(modelItems(items).length, 'model', 'models'),
		count(linkItems(items).length, 'link', 'links')
	].join(' · ');
}

export function linkHost(url: string): string {
	try {
		return new URL(url).hostname;
	} catch {
		return url;
	}
}

export function linkHostAndTail(url: string): string {
	try {
		const parsed = new URL(url);
		const tail = parsed.pathname.split('/').filter(Boolean).pop() ?? '';
		return tail ? `${parsed.hostname}/${tail}` : parsed.hostname;
	} catch {
		return url;
	}
}

export function isHttpUrl(value: string): boolean {
	try {
		const parsed = new URL(value.trim());
		return parsed.protocol === 'http:' || parsed.protocol === 'https:';
	} catch {
		return false;
	}
}

export function emptyLinkForm(): LinkForm {
	return { url: '', modelType: '', filename: '', sha256: '' };
}

export function canAddLink(form: LinkForm): boolean {
	return isHttpUrl(form.url) && form.modelType !== '';
}

export function buildLinkItem(form: LinkForm): LinkItem {
	const filename = form.filename.trim();
	const sha256 = form.sha256.trim().toLowerCase();
	return {
		kind: 'link',
		url: form.url.trim(),
		model_type: form.modelType,
		...(filename ? { filename } : {}),
		...(sha256 ? { sha256 } : {})
	};
}

export function setModelLink(items: ModelPackageItem[], modelId: string, url: string): ModelPackageItem[] {
	const trimmed = url.trim();
	return items.map((item) => {
		if (item.kind !== 'model' || item.model_id !== modelId) return item;
		return trimmed ? { kind: 'model', model_id: modelId, url: trimmed } : { kind: 'model', model_id: modelId };
	});
}

export function isDraftChanged(draft: ModelPackageDraft, baseline: ModelPackageDraft): boolean {
	return JSON.stringify(buildPackagePayload(draft)) !== JSON.stringify(buildPackagePayload(baseline));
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
	if (item.kind === 'link') {
		const typeLabel = context.typeLabels?.[item.model_type] || item.model_type;
		return {
			title: item.filename || linkHostAndTail(item.url),
			detail: item.filename ? `${typeLabel} · ${linkHost(item.url)}` : typeLabel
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
	const linksValid = draft.items.every((item) => item.kind === 'mode' || !item.url || isHttpUrl(item.url));
	return draft.name.trim() !== '' && draft.items.length > 0 && linksValid;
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

export const DOWNLOAD_MBPS_SLOW = 200;
export const DOWNLOAD_MBPS_FAST = 1000;

export function downloadSeconds(bytes: number, megabitsPerSecond: number): number {
	if (!(bytes > 0) || !(megabitsPerSecond > 0)) return 0;
	return (bytes * 8) / (megabitsPerSecond * 1_000_000);
}

export function formatDownloadTime(seconds: number): string {
	if (!(seconds > 0)) return '';
	if (seconds < 60) return '≈ under 1 min';
	const minutes = Math.round(seconds / 60);
	if (minutes < 60) return `≈ ${minutes} min`;
	const hours = Math.floor(minutes / 60);
	const rest = minutes % 60;
	return rest === 0 ? `≈ ${hours} h` : `≈ ${hours} h ${rest} min`;
}

export function formatPackageSize(totals: { size_bytes?: number | null; complete?: boolean } | null | undefined): string {
	if (!totals || totals.size_bytes === null || totals.size_bytes === undefined) return 'Unknown';
	const text = formatBytesShort(totals.size_bytes);
	return totals.complete !== false ? text : `≥ ${text}`;
}

export function packageDownloadTime(totals: { size_bytes?: number | null } | null | undefined, megabitsPerSecond: number): string {
	if (!totals || !totals.size_bytes) return '';
	return formatDownloadTime(downloadSeconds(totals.size_bytes, megabitsPerSecond));
}

export function itemSizesByKey(pkg: Pick<ModelPackage, 'items' | 'item_sizes'> | null | undefined): Record<string, PackageSizeTotals> {
	const sizes = pkg?.item_sizes;
	if (!pkg || !sizes) return {};
	const result: Record<string, PackageSizeTotals> = {};
	pkg.items.forEach((item, index) => {
		const size = sizes[index];
		if (size) result[packageItemKey(item)] = size;
	});
	return result;
}

export function sectionSizeTotals(items: readonly ModelPackageItem[], sizes: Record<string, PackageSizeTotals>): PackageSizeTotals | null {
	const known = items.map((item) => sizes[packageItemKey(item)]).filter((size): size is PackageSizeTotals => !!size);
	if (known.length === 0) return null;
	const withSize = known.filter((size) => size.size_bytes !== null);
	if (withSize.length === 0) return { size_bytes: null, files: 0, complete: false };
	return {
		size_bytes: withSize.reduce((sum, size) => sum + (size.size_bytes ?? 0), 0),
		files: known.reduce((sum, size) => sum + size.files, 0),
		complete: known.length === items.length && known.every((size) => size.complete)
	};
}

export function gpuClassLabel(vramGb: string): string {
	return `On a ${vramGb} GB GPU`;
}

export function rentalBackendHref(pathname: string, backendId: string): string {
	return `${pathname}?${new URLSearchParams({ tab: 'backends', backend: backendId }).toString()}`;
}
