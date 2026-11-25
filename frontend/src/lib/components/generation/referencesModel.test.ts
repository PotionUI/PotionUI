import { describe, expect, it } from 'vitest';
import type { GenerationReference } from '$lib/types/generation';
import { groupReferences, referenceCaption, referenceThumbUrl } from './referencesModel';

const ref = (over: Partial<GenerationReference>): GenerationReference => ({
	field: 'portrait',
	label: 'Portrait',
	kind: 'image',
	url: '/api/media/uploads/a.png',
	name: 'a.png',
	available: true,
	...over
});

describe('groupReferences', () => {
	it('groups by field in first-seen order and keeps the label', () => {
		const groups = groupReferences([ref({}), ref({ field: 'voice', label: 'Voice', kind: 'audio' }), ref({ name: 'b.png' })]);

		expect(groups.map((g) => [g.field, g.label, g.items.length])).toEqual([
			['portrait', 'Portrait', 2],
			['voice', 'Voice', 1]
		]);
	});

	it('is empty for no references', () => {
		expect(groupReferences(undefined)).toEqual([]);
		expect(groupReferences([])).toEqual([]);
	});
});

describe('referenceThumbUrl', () => {
	it('asks the server for a medium thumbnail of local images only', () => {
		expect(referenceThumbUrl(ref({}))).toBe('/api/media/uploads/a.png?size=medium');
		expect(referenceThumbUrl(ref({ url: 'https://example.test/a.png' }))).toBe('https://example.test/a.png');
		expect(referenceThumbUrl(ref({ kind: 'video', url: '/api/media/uploads/a.mp4' }))).toBe('/api/media/uploads/a.mp4');
	});
});

describe('referenceCaption', () => {
	it('prefers the caption the user gave over the file name', () => {
		expect(referenceCaption(ref({ caption: 'first frame' }))).toBe('first frame');
		expect(referenceCaption(ref({}))).toBe('a.png');
	});
});
