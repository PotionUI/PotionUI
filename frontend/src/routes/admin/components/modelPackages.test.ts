import { describe, expect, it } from 'vitest';
import type { ModelPackage, ModelPackageItem } from '$lib/services/admin-api';
import {
	addPackageItem,
	buildPackagePayload,
	canSavePackage,
	describePackageItem,
	draftFromPackage,
	emptyPackageDraft,
	packageItemCountLabel,
	packageNamesFor,
	removePackageItem,
	setPresetModes,
	selectablePackageIds,
	togglePackageId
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
