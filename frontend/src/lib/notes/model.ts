import type { Note, NoteCounts, NoteStatus, NoteTag } from '$lib/types/notes';
import { formatRange } from './time';

export type NoteFilter = 'all' | NoteStatus;

export interface NoteGroup {
	key: string;
	label: string;
	kind: 'output' | 'source' | 'own';
	generationId?: string;
	outputIndex?: number;
	notes: Note[];
}

export function countNotes(notes: Note[]): NoteCounts {
	let open = 0;
	let resolved = 0;
	let unread = 0;
	for (const note of notes) {
		if (note.status === 'open') open++;
		else resolved++;
		unread += note.unread_count > 0 ? 1 : 0;
	}
	return { open, resolved, total: notes.length, unread };
}

export function matchesFilter(note: Note, filter: NoteFilter, tags: string[]): boolean {
	if (filter !== 'all' && note.status !== filter) return false;
	if (tags.length > 0 && !tags.some((key) => note.tags.includes(key))) return false;
	return true;
}

export function filterNotes(notes: Note[], filter: NoteFilter, tags: string[] = []): Note[] {
	return notes.filter((note) => matchesFilter(note, filter, tags));
}

export function eyebrow(counts: NoteCounts): string {
	return `${counts.open} open · ${counts.resolved} resolved`;
}

export function tagLabel(key: string, tags: NoteTag[]): string {
	return tags.find((tag) => tag.key === key)?.label ?? key;
}

export function tagsFor(isVideo: boolean, tags: NoteTag[]): NoteTag[] {
	return tags.filter((tag) => tag.scope === 'all' || (tag.scope === 'video' && isVideo));
}

export function groupLibraryNotes(notes: Note[]): NoteGroup[] {
	const groups: NoteGroup[] = [];
	const own: Note[] = [];
	const bySource = new Map<string, NoteGroup>();
	for (const note of notes) {
		if (note.target.kind === 'output') {
			const generationId = note.target.from_generation_id ?? note.target.generation_id ?? '';
			const index = note.target.output_index ?? 0;
			const key = `${generationId}:${note.target.output_id ?? index}`;
			let group = bySource.get(key);
			if (!group) {
				group = {
					key,
					label: `From generation ${generationId.slice(0, 8)} · output ${index + 1}`,
					kind: 'source',
					generationId,
					outputIndex: index,
					notes: []
				};
				bySource.set(key, group);
				groups.push(group);
			}
			group.notes.push(note);
		} else {
			own.push(note);
		}
	}
	if (own.length > 0 || groups.length === 0) {
		groups.push({ key: 'own', label: 'This library item', kind: 'own', notes: own });
	}
	return groups;
}

export function markerLabel(note: Note): string {
	const when = formatRange(note.time);
	return when ? `Note ${note.number}, ${when}` : `Note ${note.number}`;
}

export function newFromClaude(note: Note): string | null {
	if (note.unread_count <= 0) return null;
	return `${note.unread_count} new from Claude`;
}

export function hasUnread(notes: Note[]): boolean {
	return notes.some((note) => note.unread_count > 0 || note.has_unread_reply);
}

export function shortId(id: string | null | undefined): string {
	return id ? id.slice(0, 6) : '';
}

export function sourceLabel(note: Note): string {
	if (note.origin !== 'mcp') return 'You';
	return note.origin_label ? `Claude · via MCP · ${note.origin_label}` : 'Claude · via MCP';
}

export function upsertNote(notes: Note[], next: Note): Note[] {
	const index = notes.findIndex((note) => note.id === next.id);
	if (index === -1) return [...notes, next].sort((a, b) => a.number - b.number);
	const copy = notes.slice();
	copy[index] = next;
	return copy;
}
