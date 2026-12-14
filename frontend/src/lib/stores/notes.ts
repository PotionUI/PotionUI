import { get, writable } from 'svelte/store';
import { api } from '$lib/services/api';
import { logger } from '$lib/utils/logger';
import type { NoteChangedMessage, NoteTag } from '$lib/types/notes';

export interface NoteChangeEvent {
	seq: number;
	message: NoteChangedMessage;
}

export const noteChanges = writable<NoteChangeEvent | null>(null);

let sequence = 0;

export function receiveNoteChanged(message: NoteChangedMessage): void {
	sequence += 1;
	noteChanges.set({ seq: sequence, message });
}

export const DEFAULT_NOTE_TAGS: NoteTag[] = [
	{ key: 'faces', label: 'Faces', scope: 'all' },
	{ key: 'hands', label: 'Hands', scope: 'all' },
	{ key: 'artifacts', label: 'Artifacts', scope: 'all' },
	{ key: 'prompt_ignored', label: 'Prompt ignored', scope: 'all' },
	{ key: 'composition', label: 'Composition', scope: 'all' },
	{ key: 'colour', label: 'Colour', scope: 'all' },
	{ key: 'motion', label: 'Motion / temporal', scope: 'video' }
];

export const noteTags = writable<NoteTag[]>(DEFAULT_NOTE_TAGS);
export const noteTagsLoaded = writable(false);

let tagsInflight: Promise<void> | null = null;

export async function loadNoteTags(force = false): Promise<void> {
	if (!force && get(noteTagsLoaded)) return;
	if (tagsInflight) return tagsInflight;
	tagsInflight = (async () => {
		try {
			const response = await api.getNoteTags();
			if (response.success && Array.isArray(response.data)) {
				noteTags.set(response.data);
				noteTagsLoaded.set(true);
			}
		} catch (error) {
			logger.error('Failed to load note tags:', error);
		} finally {
			tagsInflight = null;
		}
	})();
	return tagsInflight;
}

export async function saveNoteTags(tags: { key?: string; label: string; scope?: 'all' | 'video' }[]): Promise<void> {
	const response = await api.putNoteTags(tags);
	if (response.success && Array.isArray(response.data)) {
		noteTags.set(response.data);
		noteTagsLoaded.set(true);
	}
}
