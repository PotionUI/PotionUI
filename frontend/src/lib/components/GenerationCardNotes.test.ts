import { describe, it, expect } from 'vitest';
import { render } from 'svelte/server';
import GenerationCard from './GenerationCard.svelte';

function card(over: Record<string, unknown>) {
	const generation = {
		id: 'g1',
		form_data: {},
		status: 'completed',
		progress: 1,
		created_at: '2026-11-20T10:00:00Z',
		updated_at: '2026-11-20T10:00:00Z',
		files: [{ id: 'f1', file_path: '/o/a.png', file_type: 'image', is_final: true, width: 512, height: 512, created_at: '2026-11-20T10:00:00Z' }],
		rating: 0,
		is_favorite: false,
		...over
	};
	return render(GenerationCard, { props: { generation } as any }).body;
}

describe('GenerationCard note badges', () => {
	it('shows the open note count', () => {
		const out = card({ notes_open: 3, notes_total: 4 });
		expect(out).toContain('data-note-badge');
		expect(out).toContain('3 open notes');
		expect(out).not.toContain('data-note-reply-badge');
	});

	it('adds a Reply badge when a client reply is unread', () => {
		const out = card({ notes_open: 1, has_unread_reply: true });
		expect(out).toContain('data-note-badge');
		expect(out).toContain('data-note-reply-badge');
	});

	it('shows only the Reply badge when the notes are resolved but a reply is unread', () => {
		const out = card({ notes_open: 0, has_unread_reply: true });
		expect(out).not.toContain('data-note-badge=');
		expect(out).toContain('data-note-reply-badge');
	});

	it('shows nothing for a generation without notes', () => {
		const out = card({ notes_open: 0, notes_total: 0, has_unread_reply: false });
		expect(out).not.toContain('data-note-badge');
		expect(out).not.toContain('data-note-reply-badge');
	});

	it('leaves older payloads without the note fields alone', () => {
		expect(card({})).not.toContain('data-note-badges');
	});
});
