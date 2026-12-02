import { describe, expect, it } from 'vitest';
import type { ModelPackage, ModelPackageItem } from '$lib/services/admin-api';
import {
	addPackageItem,
	buildLinkItem,
	buildPackagePayload,
	canAddLink,
	canSavePackage,
	describePackageItem,
	draftFromPackage,
	emptyLinkForm,
	emptyPackageDraft,
	isDraftChanged,
	linkHostAndTail,
	packageItemKey,
	packageSummary,
	setModelLink,
	packageItemCountLabel,
	packageNamesFor,
	removePackageItem,
	setPresetModes,
	selectablePackageIds,
	togglePackageId,
	downloadSeconds,
	formatDownloadTime,
	formatPackageSize,
	itemSizesByKey,
	packageDownloadTime,
	rentalBackendHref,
	sectionSizeTotals
} from './modelPackages';

const mode: ModelPackageItem = { kind: 'mode', preset_id: 'flux/dev', modes: ['txt2img'] };
const model: ModelPackageItem = { kind: 'model', model_id: 'm1' };

const pkg = (id: string, name: string): ModelPackage => ({
	id,
	name,
	description: '',
	items: [],
	created_at: null,
	updated_at: null
});

describe('describePackageItem', () => {
	const context = {
		presetNames: { 'flux/dev': 'Flux Dev' },
		modeLabels: { 'flux/dev': { txt2img: 'Text to image' } },
		modelNames: { m1: 'Detail LoRA' },
		modelTypes: { m1: 'lora' }
	};

	it('shows preset display name and mode label', () => {
		const partial = { ...context, modeLabels: { 'flux/dev': { txt2img: 'Text to image', img2img: 'Image to image' } } };
		expect(describePackageItem(mode, partial)).toEqual({ title: 'Flux Dev', detail: 'Text to image' });
	});

	it('joins several mode labels and says all modes when every mode is picked', () => {
		const labels = { 'flux/dev': { txt2img: 'Text to image', img2img: 'Image to image' } };
		const two = { ...mode, modes: ['txt2img', 'img2img'] } as ModelPackageItem;
		expect(describePackageItem(two, { ...context, modeLabels: labels }).detail).toBe('all modes');
		expect(describePackageItem(mode, { ...context, modeLabels: labels }).detail).toBe('Text to image');
		const three = { ...mode, modes: ['txt2img', 'img2img', 'x'] } as ModelPackageItem;
		expect(describePackageItem(three, { ...context, modeLabels: { 'flux/dev': { ...labels['flux/dev'], x: 'X', y: 'Y' } } }).detail).toBe(
			'Text to image, Image to image, X'
		);
	});

	it('falls back to the raw ids when names are not loaded', () => {
		expect(describePackageItem(mode, { presetNames: {}, modeLabels: {}, modelNames: {}, modelTypes: {} })).toEqual({
			title: 'flux/dev',
			detail: 'txt2img'
		});
	});

	it('says Model when the type is unknown', () => {
		expect(describePackageItem(model, { ...context, modelTypes: {} }).detail).toBe('Model');
	});

	it('shows the model name and type', () => {
		expect(describePackageItem(model, context)).toEqual({ title: 'Detail LoRA', detail: 'lora' });
	});
});

describe('item list edits', () => {
	it('merges the modes of a preset already in the package into its item', () => {
		const merged = addPackageItem([mode, model], { kind: 'mode', preset_id: 'flux/dev', modes: ['img2img', 'txt2img'] });
		expect(merged).toEqual([{ kind: 'mode', preset_id: 'flux/dev', modes: ['txt2img', 'img2img'] }, model]);
	});

	it('replaces the modes of an item when editing and drops it when none remain', () => {
		const edited = setPresetModes([mode, model], 'flux/dev', ['img2img', 'img2img']);
		expect(edited).toEqual([{ kind: 'mode', preset_id: 'flux/dev', modes: ['img2img'] }, model]);
		expect(setPresetModes([mode, model], 'flux/dev', [])).toEqual([model]);
	});

	it('does not add the same item twice', () => {
		const once = addPackageItem([], mode);
		expect(addPackageItem(once, { ...mode })).toHaveLength(1);
		expect(addPackageItem(once, { ...mode, modes: ['img2img'] })).toHaveLength(1);
	});

	it('removes by identity of the item, not reference', () => {
		expect(removePackageItem([mode, model], { ...mode })).toEqual([model]);
	});
});

describe('buildPackagePayload', () => {
	it('trims and omits an empty description', () => {
		expect(buildPackagePayload({ name: '  Starter ', description: '  ', items: [model] })).toEqual({
			name: 'Starter',
			items: [model]
		});
	});

	it('keeps a description', () => {
		expect(buildPackagePayload({ name: 'A', description: ' x ', items: [mode] }).description).toBe('x');
	});
});

describe('canSavePackage', () => {
	it('needs a name and at least one item', () => {
		expect(canSavePackage(emptyPackageDraft())).toBe(false);
		expect(canSavePackage({ name: 'A', description: '', items: [] })).toBe(false);
		expect(canSavePackage({ name: ' ', description: '', items: [model] })).toBe(false);
		expect(canSavePackage({ name: 'A', description: '', items: [model] })).toBe(true);
	});
});

describe('draftFromPackage', () => {
	it('copies items so edits do not touch the stored package', () => {
		const source = { ...pkg('p1', 'A'), items: [mode] };
		const draft = draftFromPackage(source);
		expect(draft.items[0]).not.toBe(source.items[0]);
		expect(draft.items).toEqual(source.items);
	});
});

describe('package selection helpers', () => {
	it('toggles ids', () => {
		expect(togglePackageId([], 'a')).toEqual(['a']);
		expect(togglePackageId(['a', 'b'], 'a')).toEqual(['b']);
	});

	it('maps ids to names and skips unknown ids', () => {
		const packages = [pkg('p1', 'Starter'), pkg('p2', 'Video')];
		expect(packageNamesFor(['p2', 'gone', 'p1'], packages)).toEqual(['Video', 'Starter']);
		expect(packageNamesFor(undefined, packages)).toEqual([]);
	});

	it('drops selected ids whose package was deleted', () => {
		expect(selectablePackageIds(['p1', 'gone'], [pkg('p1', 'A')])).toEqual(['p1']);
	});

	it('labels counts', () => {
		expect(packageItemCountLabel(1)).toBe('1 item');
		expect(packageItemCountLabel(3)).toBe('3 items');
	});
});

describe('download links', () => {
	const form = { ...emptyLinkForm(), url: ' https://huggingface.co/acme/vae/resolve/main/custom.safetensors ', modelType: 'vae' };

	it('needs an http(s) link and a type before it can be added', () => {
		expect(canAddLink(emptyLinkForm())).toBe(false);
		expect(canAddLink({ ...form, url: 'ftp://x.example/a' })).toBe(false);
		expect(canAddLink({ ...form, url: 'not a url' })).toBe(false);
		expect(canAddLink({ ...form, modelType: '' })).toBe(false);
		expect(canAddLink(form)).toBe(true);
	});

	it('builds the payload item with only the optional fields that were filled', () => {
		expect(buildLinkItem(form)).toEqual({
			kind: 'link',
			url: 'https://huggingface.co/acme/vae/resolve/main/custom.safetensors',
			model_type: 'vae'
		});
		expect(buildLinkItem({ ...form, filename: ' my.safetensors ', sha256: ' ABC ' })).toMatchObject({
			filename: 'my.safetensors',
			sha256: 'abc'
		});
	});

	it('labels a link by its filename, else host and last path segment, with its type', () => {
		const context = { presetNames: {}, modeLabels: {}, modelNames: {}, modelTypes: {}, typeLabels: { vae: 'VAE' } };
		const named = buildLinkItem({ ...form, filename: 'my.safetensors' });
		expect(describePackageItem(named, context)).toEqual({ title: 'my.safetensors', detail: 'VAE · huggingface.co' });
		expect(describePackageItem(buildLinkItem(form), context)).toEqual({
			title: 'huggingface.co/custom.safetensors',
			detail: 'VAE'
		});
		expect(linkHostAndTail('https://civitai.com/api/download/models/123')).toBe('civitai.com/123');
		expect(linkHostAndTail('https://example.com/')).toBe('example.com');
	});

	it('keys links by type and name so the same file twice is one row', () => {
		const a = buildLinkItem({ ...form, filename: 'A.safetensors' });
		const b = buildLinkItem({ ...form, filename: 'a.safetensors', url: 'https://other.example/x' });
		expect(packageItemKey(a)).toBe(packageItemKey(b));
		expect(addPackageItem([a], b)).toEqual([a]);
	});
});

describe('model download link', () => {
	it('sets and clears the link on one library model only', () => {
		const items: ModelPackageItem[] = [model, { kind: 'model', model_id: 'm2' }];
		const set = setModelLink(items, 'm1', ' https://x.example/f ');
		expect(set[0]).toEqual({ kind: 'model', model_id: 'm1', url: 'https://x.example/f' });
		expect(set[1]).toEqual({ kind: 'model', model_id: 'm2' });
		expect(setModelLink(set, 'm1', '  ')[0]).toEqual({ kind: 'model', model_id: 'm1' });
	});
});

describe('package summary and dirtiness', () => {
	it('counts presets, models and links', () => {
		const link = buildLinkItem({ ...emptyLinkForm(), url: 'https://x.example/a', modelType: 'lora' });
		expect(packageSummary([])).toBe('0 presets · 0 models · 0 links');
		expect(packageSummary([mode, model, link])).toBe('1 preset · 1 model · 1 link');
		expect(packageSummary([mode, { ...mode, preset_id: 'b' }, link, link])).toBe('2 presets · 0 models · 2 links');
	});

	it('is changed only when the saved fields differ', () => {
		const base = { name: 'A', description: '', items: [mode] };
		expect(isDraftChanged({ ...base, name: ' A ' }, base)).toBe(false);
		expect(isDraftChanged({ ...base, items: [...base.items, model] }, base)).toBe(true);
		expect(isDraftChanged({ ...base, description: 'x' }, base)).toBe(true);
	});
});

describe('canSavePackage with links', () => {
	it('refuses a model link that is not http(s)', () => {
		const draft = { name: 'A', description: '', items: [{ kind: 'model', model_id: 'm1', url: 'ftp://x' } as ModelPackageItem] };
		expect(canSavePackage(draft)).toBe(false);
		expect(canSavePackage({ ...draft, items: [{ kind: 'model', model_id: 'm1', url: 'https://x.example/f' }] })).toBe(true);
	});
});

describe('package sizes', () => {
	const GB = 1024 ** 3;

	it('turns bytes and a line speed into seconds', () => {
		expect(downloadSeconds(25_000_000_000, 1000)).toBe(200);
		expect(downloadSeconds(0, 200)).toBe(0);
		expect(downloadSeconds(100, 0)).toBe(0);
	});

	it('words an estimated time', () => {
		expect(formatDownloadTime(20)).toBe('≈ under 1 min');
		expect(formatDownloadTime(26 * 60)).toBe('≈ 26 min');
		expect(formatDownloadTime(3600)).toBe('≈ 1 h');
		expect(formatDownloadTime(3600 + 15 * 60)).toBe('≈ 1 h 15 min');
		expect(formatDownloadTime(0)).toBe('');
	});

	it('shows unknown, partial and complete sizes honestly', () => {
		expect(formatPackageSize(null)).toBe('Unknown');
		expect(formatPackageSize({ size_bytes: null, complete: false })).toBe('Unknown');
		expect(formatPackageSize({ size_bytes: 2 * GB, complete: true })).toBe('2.0 GB');
		expect(formatPackageSize({ size_bytes: 2 * GB, complete: false })).toBe('≥ 2.0 GB');
	});

	it('leaves the time blank when the size is unknown', () => {
		expect(packageDownloadTime({ size_bytes: null }, 200)).toBe('');
		expect(packageDownloadTime({ size_bytes: 25_000_000_000 }, 200)).toBe('≈ 17 min');
	});

	it('matches saved item sizes to items by key', () => {
		const items: ModelPackageItem[] = [mode, model];
		const sizes = {
			items,
			item_sizes: [
				{ size_bytes: 5, files: 1, complete: true, by_gpu: {} },
				{ size_bytes: null, files: 1, complete: false, by_gpu: {} }
			]
		};
		const byKey = itemSizesByKey(sizes);
		expect(byKey['mode:flux/dev'].size_bytes).toBe(5);
		expect(byKey['model:m1'].size_bytes).toBeNull();
		expect(itemSizesByKey(null)).toEqual({});
	});

	it('totals a section and marks it partial when any item is unsized or missing', () => {
		const sizes = {
			'model:a': { size_bytes: 10, files: 1, complete: true },
			'model:b': { size_bytes: null, files: 1, complete: false }
		};
		const a: ModelPackageItem = { kind: 'model', model_id: 'a' };
		const b: ModelPackageItem = { kind: 'model', model_id: 'b' };
		const c: ModelPackageItem = { kind: 'model', model_id: 'c' };
		expect(sectionSizeTotals([a], sizes)).toEqual({ size_bytes: 10, files: 1, complete: true });
		expect(sectionSizeTotals([a, b], sizes)?.complete).toBe(false);
		expect(sectionSizeTotals([a, c], sizes)).toEqual({ size_bytes: 10, files: 1, complete: false });
		expect(sectionSizeTotals([b], sizes)?.size_bytes).toBeNull();
		expect(sectionSizeTotals([c], sizes)).toBeNull();
	});

	it('links a rental to its backend page', () => {
		expect(rentalBackendHref('/admin', 'runpod 1')).toBe('/admin?tab=backends&backend=runpod+1');
	});
});
