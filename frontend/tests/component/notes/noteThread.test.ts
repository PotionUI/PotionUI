import { describe, it, expect, vi } from 'vitest';
import { flushSync } from 'svelte';
import { mountComponent } from '../helpers/mount';
import NoteThread from '$lib/components/notes/NoteThread.svelte';

const detail = {
	id: 'n1',
	number: 1,
	target: { kind: 'output', output_id: 'o1', generation_id: 'g1', output_index: 0 },
	status: 'open',
	resolved_by: null,
	resolved_by_label: null,
	resolved_at: null,
	text: 'Hand merges into the chin.',
	tags: ['hands'],
	pin: { kind: 'box', x: 0.33, y: 0.4, w: 0.28, h: 0.13 },
	time: null,
	origin: 'ui',
	origin_label: null,
	message_count: 3,
	unread_count: 0,
	has_unread_reply: false,
	linked_generation_ids: ['9c21e0aaaa'],
	last_activity_at: '',
	created_at: '2026-11-20T10:00:00Z',
	updated_at: '',
	thread: [
		{
			id: 'm1',
			note_id: 'n1',
			author: 'mcp',
			kind: 'message',
			text: 'Confirmed. Reran with a stronger negative prompt.',
			origin_label: 'Claude Desktop',
			follow_up_generation_id: '9c21e0aaaa',
			follow_up: { generation_id: '9c21e0aaaa', status: 'completed', available: true, thumbnail_url: null },
			read: true,
			created_at: '2026-11-20T11:00:00Z'
		},
		{ id: 'm2', note_id: 'n1', author: 'mcp', kind: 'resolve', text: '', origin_label: 'Claude Desktop', follow_up_generation_id: null, follow_up: null, read: true, created_at: '2026-11-20T11:01:00Z' }
	]
};

function props(over: Record<string, unknown> = {}) {
	return {
		detail,
		position: 1,
		total: 5,
		tags: [{ key: 'hands', label: 'Hands', scope: 'all' }],
		onBack: vi.fn(),
		onReply: vi.fn().mockResolvedValue(true),
		onStatus: vi.fn(),
		onDelete: vi.fn(),
		onOpenGeneration: vi.fn(),
		onRetry: vi.fn(),
		...over
	};
}

describe('NoteThread', () => {
	it('shows position, tag, pin coordinates and the original note', () => {
		const { target } = mountComponent(NoteThread, props());
		expect(target.textContent).toContain('1 of 5');
		expect(target.textContent).toContain('Hands');
		expect(target.textContent).toContain('Box · x 0.33 y 0.40 · 0.28 × 0.13');
		expect(target.querySelector('[data-thread-message="origin"]')?.textContent).toContain('Hand merges into the chin.');
	});

	it('labels MCP replies with the client and shows the rerun card', () => {
		const p = props();
		const { target } = mountComponent(NoteThread, p);
		expect(target.querySelector('[data-thread-origin]')?.textContent).toContain('via MCP · Claude Desktop');
		const card = target.querySelector('[data-note-rerun="9c21e0aaaa"]')!;
		expect(card.textContent).toContain('gen 9c21e0');
		expect(card.textContent).toContain('completed');
		(card.querySelector('button') as HTMLButtonElement).click();
		expect(p.onOpenGeneration).toHaveBeenCalledWith('9c21e0aaaa');
	});

	it('records a client resolve as a thread event', () => {
		const { target } = mountComponent(NoteThread, props());
		expect(target.querySelector('[data-thread-event="resolve"]')?.textContent).toContain('Resolved by Claude · via MCP');
	});

	it('lists linked generations', () => {
		const { target } = mountComponent(NoteThread, props());
		expect(target.querySelector('[data-note-linked]')?.textContent).toContain('gen 9c21e0');
	});

	it('resolves an open note and reopens a resolved one', () => {
		const p = props();
		const open = mountComponent(NoteThread, p);
		(open.target.querySelector('[data-note-resolve]') as HTMLButtonElement).click();
		expect(p.onStatus).toHaveBeenCalledWith('resolved');
		open.destroy();
		const q = props({ detail: { ...detail, status: 'resolved' } });
		const resolved = mountComponent(NoteThread, q);
		(resolved.target.querySelector('[data-note-reopen]') as HTMLButtonElement).click();
		expect(q.onStatus).toHaveBeenCalledWith('open');
	});

	it('sends a reply and clears the field', async () => {
		const p = props();
		const { target } = mountComponent(NoteThread, p);
		const field = target.querySelector('[data-note-reply]') as HTMLTextAreaElement;
		const send = target.querySelector('[data-note-send]') as HTMLButtonElement;
		expect(send.disabled).toBe(true);
		field.value = 'Looks right now, thanks.';
		field.dispatchEvent(new Event('input', { bubbles: true }));
		flushSync();
		send.click();
		await Promise.resolve();
		await Promise.resolve();
		flushSync();
		expect(p.onReply).toHaveBeenCalledWith('Looks right now, thanks.');
		expect(field.value).toBe('');
	});

	it('goes back to the list', () => {
		const p = props();
		const { target } = mountComponent(NoteThread, p);
		(target.querySelector('[data-note-back]') as HTMLButtonElement).click();
		expect(p.onBack).toHaveBeenCalled();
	});

	it('shows the load error with retry when there is no detail', () => {
		const p = props({ detail: null, error: 'not found' });
		const { target } = mountComponent(NoteThread, p);
		expect(target.textContent).toContain('not found');
	});
});
