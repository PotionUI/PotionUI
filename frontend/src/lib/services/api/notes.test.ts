import { describe, it, expect, vi } from 'vitest';
import { createNotesApi } from './notes';

function client() {
	const reply = { data: { success: true, data: {} } };
	return {
		get: vi.fn().mockResolvedValue(reply),
		post: vi.fn().mockResolvedValue(reply),
		patch: vi.fn().mockResolvedValue(reply),
		put: vi.fn().mockResolvedValue(reply),
		delete: vi.fn().mockResolvedValue(reply)
	};
}

describe('notes api', () => {
	it('lists a generation with filters', async () => {
		const http = client();
		await createNotesApi(http as never).listGenerationNotes('g/1', { status: 'open', tag: 'faces' });
		expect(http.get).toHaveBeenCalledWith('/api/generations/g%2F1/notes', { params: { status: 'open', tag: 'faces' } });
	});

	it('posts a note to an output and to a library item', async () => {
		const http = client();
		const api = createNotesApi(http as never);
		const draft = { text: 'x', pin: { kind: 'point' as const, x: 0.1, y: 0.2 } };
		await api.createOutputNote('o1', draft);
		await api.createLibraryItemNote('u1', draft);
		expect(http.post).toHaveBeenNthCalledWith(1, '/api/outputs/o1/notes', draft);
		expect(http.post).toHaveBeenNthCalledWith(2, '/api/library/items/u1/notes', draft);
	});

	it('patches, deletes and replies', async () => {
		const http = client();
		const api = createNotesApi(http as never);
		await api.updateNote('n1', { status: 'resolved' });
		await api.deleteNote('n1');
		await api.addNoteMessage('n1', { text: 'hi', follow_up_generation_id: 'g2' });
		expect(http.patch).toHaveBeenCalledWith('/api/notes/n1', { status: 'resolved' });
		expect(http.delete).toHaveBeenCalledWith('/api/notes/n1');
		expect(http.post).toHaveBeenCalledWith('/api/notes/n1/messages', { text: 'hi', follow_up_generation_id: 'g2' });
	});

	it('marks one and many read', async () => {
		const http = client();
		const api = createNotesApi(http as never);
		await api.markNoteRead('n1');
		await api.markNotesRead(['n1', 'n2']);
		expect(http.post).toHaveBeenNthCalledWith(1, '/api/notes/n1/read');
		expect(http.post).toHaveBeenNthCalledWith(2, '/api/notes/read', { note_ids: ['n1', 'n2'] });
	});

	it('builds inbox params without empty values', async () => {
		const http = client();
		await createNotesApi(http as never).listNotesInbox({ source: 'library', has_unread: true, limit: 10 });
		expect(http.get).toHaveBeenCalledWith('/api/notes', { params: { source: 'library', has_unread: 'true', limit: '10' } });
	});

	it('replaces the tag list', async () => {
		const http = client();
		await createNotesApi(http as never).putNoteTags([{ label: 'Hands' }]);
		expect(http.put).toHaveBeenCalledWith('/api/notes/tags', [{ label: 'Hands' }]);
	});
});
