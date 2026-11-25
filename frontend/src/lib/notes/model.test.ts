import { describe, it, expect } from 'vitest';
import type { Note } from '$lib/types/notes';
import {
	countNotes,
	eyebrow,
	filterNotes,
	groupLibraryNotes,
	markerLabel,
	newFromClaude,
	sourceLabel,
	tagLabel,
	tagsFor,
	upsertNote
} from './model';

function note(over: Partial<Note> & { id: string; number: number }): Note {
	return {
		target: { kind: 'output', output_id: 'o1', generation_id: 'g1', output_index: 0 },
		status: 'open',
		resolved_by: null,
		resolved_by_label: null,
		resolved_at: null,
		text: 'text',
		tags: [],
		pin: null,
		time: null,
		origin: 'ui',
		origin_label: null,
		message_count: 0,
		unread_count: 0,
		has_unread_reply: false,
		linked_generation_ids: [],
		last_activity_at: '2026-11-20T10:00:00Z',
		created_at: '2026-11-20T10:00:00Z',
		updated_at: '2026-11-20T10:00:00Z',
		...over
	};
}

describe('counting and filtering', () => {
	const notes = [
		note({ id: 'a', number: 1, tags: ['faces'] }),
		note({ id: 'b', number: 2, status: 'resolved', tags: ['hands'] }),
		note({ id: 'c', number: 3, unread_count: 2 })
	];

	it('counts open, resolved and unread threads', () => {
		expect(countNotes(notes)).toEqual({ open: 2, resolved: 1, total: 3, unread: 1 });
	});

	it('filters by status and tag', () => {
		expect(filterNotes(notes, 'open').map((n) => n.id)).toEqual(['a', 'c']);
		expect(filterNotes(notes, 'all', ['hands']).map((n) => n.id)).toEqual(['b']);
		expect(filterNotes(notes, 'resolved', ['faces'])).toEqual([]);
	});

	it('writes the eyebrow', () => {
		expect(eyebrow({ open: 4, resolved: 1, total: 5, unread: 0 })).toBe('4 open · 1 resolved');
	});
});

describe('tags', () => {
	const tags = [
		{ key: 'faces', label: 'Faces', scope: 'all' as const },
		{ key: 'motion', label: 'Motion / temporal', scope: 'video' as const }
	];

	it('offers motion tags only on video', () => {
		expect(tagsFor(false, tags).map((t) => t.key)).toEqual(['faces']);
		expect(tagsFor(true, tags).map((t) => t.key)).toEqual(['faces', 'motion']);
	});

	it('falls back to the key for deleted tags', () => {
		expect(tagLabel('faces', tags)).toBe('Faces');
		expect(tagLabel('gone', tags)).toBe('gone');
	});
});

describe('library grouping', () => {
	it('groups source output notes and the item own notes', () => {
		const notes = [
			note({ id: 'a', number: 1, target: { kind: 'output', output_id: 'o2', generation_id: 'gen12345678', output_index: 1, from_generation_id: 'gen12345678' } }),
			note({ id: 'b', number: 2, target: { kind: 'library_item', library_item_id: 'u1' } })
		];
		const groups = groupLibraryNotes(notes);
		expect(groups.map((g) => g.label)).toEqual(['From generation gen12345 · output 2', 'This library item']);
		expect(groups[0].notes).toHaveLength(1);
		expect(groups[1].kind).toBe('own');
	});

	it('always offers the item group when nothing is noted', () => {
		expect(groupLibraryNotes([]).map((g) => g.kind)).toEqual(['own']);
	});
});

describe('labels', () => {
	it('labels markers with number and time', () => {
		expect(markerLabel(note({ id: 'a', number: 2, time: { start_ms: 2400, end_ms: 3100 } }))).toBe('Note 2, 2.4s–3.1s');
		expect(markerLabel(note({ id: 'a', number: 3 }))).toBe('Note 3');
	});

	it('reports new replies', () => {
		expect(newFromClaude(note({ id: 'a', number: 1, unread_count: 2 }))).toBe('2 new from Claude');
		expect(newFromClaude(note({ id: 'a', number: 1 }))).toBeNull();
	});

	it('labels the author', () => {
		expect(sourceLabel(note({ id: 'a', number: 1 }))).toBe('You');
		expect(sourceLabel(note({ id: 'a', number: 1, origin: 'mcp', origin_label: 'Claude Desktop' }))).toBe('Claude · via MCP · Claude Desktop');
	});

	it('upserts by id and keeps number order', () => {
		const list = [note({ id: 'a', number: 1 }), note({ id: 'c', number: 3 })];
		const added = upsertNote(list, note({ id: 'b', number: 2 }));
		expect(added.map((n) => n.id)).toEqual(['a', 'b', 'c']);
		const replaced = upsertNote(added, note({ id: 'b', number: 2, text: 'new' }));
		expect(replaced[1].text).toBe('new');
	});
});
