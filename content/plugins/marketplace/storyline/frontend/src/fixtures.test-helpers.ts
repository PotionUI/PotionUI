import type { Block, Clip, Frame, Revision } from './types.ts';

export function rev(over: Partial<Revision> = {}): Revision {
	return {
		id: 'r1',
		number: 1,
		state: 'ready',
		media_type: 'image',
		output_id: 'o1',
		library_item_id: null,
		generation_id: null,
		url: '/img/1.png',
		thumbnail_url: '/img/1-t.png',
		width: 720,
		height: 1280,
		duration_ms: null,
		seed: null,
		candidate_group: null,
		candidate_state: null,
		message: null,
		addresses: [],
		created_by: { kind: 'agent', label: 'Agent' },
		created_at: '2026-12-02T10:00:00Z',
		...over
	};
}

export function frame(over: Partial<Frame> = {}): Frame {
	const revisions = over.revisions ?? [rev()];
	return {
		id: 'f1',
		position: 0,
		role: 'main',
		label: '',
		current_revision_id: revisions[0]?.id ?? null,
		revisions,
		open_comments: 0,
		...over
	};
}

export function block(over: Partial<Block> = {}): Block {
	return {
		id: 'b1',
		position: 0,
		title: 'Block',
		intent: '',
		duration_ms: 3000,
		status: 'draft',
		approved_at: null,
		frames: [frame()],
		open_comments: 0,
		addressed_comments: 0,
		clip_id: null,
		...over
	};
}

export function clip(over: Partial<Clip> = {}): Clip {
	return {
		id: 'c1',
		title: 'Clip',
		block_ids: [],
		status: 'queued',
		current_revision_id: null,
		revisions: [],
		duration_ms: 0,
		approved_at: null,
		open_comments: 0,
		...over
	};
}
