import type { AxiosInstance } from 'axios';
import type { APIResponse } from '$lib/types/api';
import type {
	GenerationNotes,
	LibraryItemNotes,
	NoteDetail,
	NoteDraft,
	NoteInbox,
	NoteInboxQuery,
	NoteListQuery,
	NoteMessage,
	NotePatch,
	NoteTag,
	NoteTagInput,
	OutputNotes
} from '$lib/types/notes';

function listParams(query?: NoteListQuery): Record<string, string> {
	const params: Record<string, string> = {};
	if (query?.status) params.status = query.status;
	if (query?.tag) params.tag = query.tag;
	return params;
}

export function createNotesApi(client: AxiosInstance) {
	const id = encodeURIComponent;

	return {
		async listGenerationNotes(generationId: string, query?: NoteListQuery): Promise<APIResponse<GenerationNotes>> {
			const response = await client.get(`/api/generations/${id(generationId)}/notes`, { params: listParams(query) });
			return response.data;
		},

		async listOutputNotes(outputId: string, query?: NoteListQuery): Promise<APIResponse<OutputNotes>> {
			const response = await client.get(`/api/outputs/${id(outputId)}/notes`, { params: listParams(query) });
			return response.data;
		},

		async createOutputNote(outputId: string, draft: NoteDraft): Promise<APIResponse<NoteDetail>> {
			const response = await client.post(`/api/outputs/${id(outputId)}/notes`, draft);
			return response.data;
		},

		async listLibraryItemNotes(itemId: string, query?: NoteListQuery): Promise<APIResponse<LibraryItemNotes>> {
			const response = await client.get(`/api/library/items/${id(itemId)}/notes`, { params: listParams(query) });
			return response.data;
		},

		async createLibraryItemNote(itemId: string, draft: NoteDraft): Promise<APIResponse<NoteDetail>> {
			const response = await client.post(`/api/library/items/${id(itemId)}/notes`, draft);
			return response.data;
		},

		async getNote(noteId: string): Promise<APIResponse<NoteDetail>> {
			const response = await client.get(`/api/notes/${id(noteId)}`);
			return response.data;
		},

		async updateNote(noteId: string, patch: NotePatch): Promise<APIResponse<NoteDetail>> {
			const response = await client.patch(`/api/notes/${id(noteId)}`, patch);
			return response.data;
		},

		async deleteNote(noteId: string): Promise<APIResponse<{ deleted: boolean }>> {
			const response = await client.delete(`/api/notes/${id(noteId)}`);
			return response.data;
		},

		async addNoteMessage(
			noteId: string,
			body: { text: string; follow_up_generation_id?: string }
		): Promise<APIResponse<NoteMessage>> {
			const response = await client.post(`/api/notes/${id(noteId)}/messages`, body);
			return response.data;
		},

		async markNoteRead(noteId: string): Promise<APIResponse<{ note_id: string; unread_count: number }>> {
			const response = await client.post(`/api/notes/${id(noteId)}/read`);
			return response.data;
		},

		async markNotesRead(noteIds: string[]): Promise<APIResponse<{ updated: number }>> {
			const response = await client.post('/api/notes/read', { note_ids: noteIds });
			return response.data;
		},

		async listNotesInbox(query?: NoteInboxQuery): Promise<APIResponse<NoteInbox>> {
			const params: Record<string, string> = listParams(query);
			if (query?.source) params.source = query.source;
			if (query?.preset) params.preset = query.preset;
			if (query?.mode) params.mode = query.mode;
			if (query?.generation_id) params.generation_id = query.generation_id;
			if (query?.has_unread) params.has_unread = 'true';
			if (query?.limit) params.limit = String(query.limit);
			if (query?.cursor) params.cursor = query.cursor;
			const response = await client.get('/api/notes', { params });
			return response.data;
		},

		async getNoteTags(): Promise<APIResponse<NoteTag[]>> {
			const response = await client.get('/api/notes/tags');
			return response.data;
		},

		async putNoteTags(tags: NoteTagInput[]): Promise<APIResponse<NoteTag[]>> {
			const response = await client.put('/api/notes/tags', tags);
			return response.data;
		}
	};
}

export type NotesApi = ReturnType<typeof createNotesApi>;
