import { describe, expect, it } from 'vitest';
import type { GenerationHistoryItem } from '$lib/types/history';
import { historyEntries } from './pickerEntries';

function generation(files: Array<Record<string, unknown>>): GenerationHistoryItem {
	return { id: 'G', form_data: {}, files } as unknown as GenerationHistoryItem;
}

const IMAGE = { id: 1, file_type: 'IMAGE', file_path: 'generations/x/G/0000.png', is_final: true };
const VECTOR = { id: 2, file_type: 'VECTOR', file_path: 'generations/x/G/0001_a.svg', is_final: true, width: 64, height: 32 };

describe('vector files in the media picker', () => {
	it('never offers a vector file to an image-only field', () => {
		const entries = historyEntries([generation([IMAGE, VECTOR])], ['image']);
		expect(entries.map((entry) => entry.kind)).toEqual(['image']);
	});

	it('leaves vectors out of a mixed request that does not ask for them', () => {
		const entries = historyEntries([generation([IMAGE, VECTOR])], ['image', 'video', 'audio', 'mesh']);
		expect(entries.map((entry) => entry.kind)).toEqual(['image']);
	});
});
