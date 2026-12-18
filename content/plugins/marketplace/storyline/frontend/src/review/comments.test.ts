import { describe, it } from 'node:test';
import { expect } from './expect.test-helpers.ts';
import type { Block, Comment, Frame, Revision, Storyline } from '../types.ts';
import {
	activeSet,
	addressedNumbers,
	candidateAspect,
	canMakeCurrent,
	stepIndex,
	commentCounts,
	defaultFilter,
	filterComments,
	frameTitle,
	groupAll,
	groupComments,
	joinNumbers,
	neighbour,
	pendingCandidateGroup,
	pendingCandidateSets,
	shownRevision,
	scopeComments,
	shownPins,
	splitResolved,
	viewedRevision,
	visibleRevisions
} from './comments.ts';

const actor = { kind: 'user' as const, label: 'You' };

function revision(id: string, number: number, extra: Partial<Revision> = {}): Revision {
	return {
		id, number, state: 'ready', media_type: 'image', output_id: null, library_item_id: null, generation_id: null,
		url: null, thumbnail_url: null, width: 720, height: 1280, duration_ms: null, seed: null, candidate_group: null,
		candidate_state: null, message: null, addresses: [], created_by: actor, created_at: '2026-01-01T00:00:00Z', ...extra
	};
}

function comment(id: string, number: number, extra: Partial<Comment> = {}): Comment {
	return {
		id, subject_kind: 'frame', subject_id: 'fA', revision_id: 'r2', revision_number: 2, parent_id: null,
		pin: { kind: 'point', x: 0.5, y: 0.5 }, time_start_ms: null, time_end_ms: null, text: id, status: 'open',
		addressed_revision_id: null, addressed_revision_number: null, author: actor, created_at: '2026-01-01T00:00:00Z',
		resolved_at: null, replies: [], number, ...extra
	};
}

function frame(id: string, revisions: Revision[], current: string | null, label = ''): Frame {
	return { id, position: 0, role: 'main', label, current_revision_id: current, revisions, open_comments: 0 };
}

const frameA = frame('fA', [revision('r1', 1), revision('r2', 2), revision('r3', 3)], 'r3', 'Wide');
const frameB = frame('fB', [revision('b1', 1)], 'b1', 'Face');
const block: Block = {
	id: 'b', position: 4, title: 'Bench', intent: '', duration_ms: 4500, status: 'changes_requested', approved_at: null,
	frames: [frameA, frameB], open_comments: 4, addressed_comments: 2, clip_id: null
};

const comments: Comment[] = [
	comment('c1', 1, { status: 'addressed', addressed_revision_id: 'r3', addressed_revision_number: 3 }),
	comment('c2', 2, { status: 'addressed', addressed_revision_id: 'r3', addressed_revision_number: 3 }),
	comment('c3', 3, { subject_kind: 'block', subject_id: 'b', revision_id: null, revision_number: null, pin: null }),
	comment('c4', 4, { subject_id: 'fB', revision_id: 'b1', revision_number: 1 }),
	comment('c5', 5, { status: 'resolved', resolved_at: '2026-01-02T00:00:00Z', revision_id: 'r1', revision_number: 1 }),
	comment('c6', 6, { status: 'resolved', subject_kind: 'clip', subject_id: 'clipX' })
];

const storyline = { blocks: [block], clips: [], comments } as unknown as Storyline;
const scoped = scopeComments(storyline, { kind: 'block', id: 'b' });

describe('comment filters', () => {
	it('scopes a block to its own comments and its frames comments', () => {
		expect(scoped.map((c) => c.id)).toEqual(['c1', 'c2', 'c3', 'c4', 'c5']);
		expect(scopeComments(storyline, { kind: 'clip', id: 'clipX' }).map((c) => c.id)).toEqual(['c6']);
		expect(scopeComments(storyline, { kind: 'block', id: 'nope' })).toEqual([]);
	});

	it('counts open as everything unresolved and to-check as addressed only', () => {
		expect(commentCounts(scoped)).toEqual({ all: 5, open: 4, to_check: 2, resolved: 1 });
	});

	it('filters each tab', () => {
		expect(filterComments(scoped, 'all')).toHaveLength(5);
		expect(filterComments(scoped, 'to_check').map((c) => c.id)).toEqual(['c1', 'c2']);
		expect(filterComments(scoped, 'open').map((c) => c.id)).toEqual(['c1', 'c2', 'c3', 'c4']);
		expect(filterComments(scoped, 'resolved').map((c) => c.id)).toEqual(['c5']);
	});

	it('opens on To check when something needs checking', () => {
		expect(defaultFilter(commentCounts(scoped))).toBe('to_check');
		expect(defaultFilter(commentCounts([comment('x', 1)]))).toBe('all');
	});

	it('separates resolved comments for collapsing', () => {
		const { active, resolved } = splitResolved(scoped);
		expect(active).toHaveLength(4);
		expect(resolved.map((c) => c.id)).toEqual(['c5']);
	});
});

describe('comment grouping', () => {
	it('groups by frame and whole block in order of first number', () => {
		const groups = groupComments(scoped, block);
		expect(groups.map((g) => g.key)).toEqual(['frame:fA', 'block', 'frame:fB']);
		expect(groups[0].comments.map((c) => c.id)).toEqual(['c1', 'c2', 'c5']);
		expect(groups[0].frame?.id).toBe('fA');
		expect(groups[1].frame).toBeNull();
	});

	it('titles frames with a letter and label or role', () => {
		expect(frameTitle(frameA, 0)).toBe('A · Wide');
		expect(frameTitle(frame('x', [], null), 2)).toBe('C · Main');
	});
});

describe('ghost pins by revision', () => {
	it('shows older unresolved pins as ghosts on a newer revision', () => {
		const shown = shownPins(scoped, 'fA', frameA.revisions[2]);
		expect(shown.real).toHaveLength(0);
		expect(shown.ghosts.map((c) => c.id)).toEqual(['c1', 'c2']);
		expect(shown.ghostLabel).toBe('v2 pins');
	});

	it('keeps resolved pins real on their own revision and never ghosts them', () => {
		const onV1 = shownPins(scoped, 'fA', frameA.revisions[0]);
		expect(onV1.real.map((c) => c.id)).toEqual(['c5']);
		expect(onV1.ghosts).toHaveLength(0);
		const onV3 = shownPins(scoped, 'fA', frameA.revisions[2]);
		expect(onV3.ghosts.some((c) => c.id === 'c5')).toBe(false);
	});

	it('does not ghost newer pins onto older revisions and ignores other frames', () => {
		const onV1 = shownPins(scoped, 'fA', frameA.revisions[0]);
		expect(onV1.ghosts).toHaveLength(0);
		expect(shownPins(scoped, 'fB', frameB.revisions[0]).real.map((c) => c.id)).toEqual(['c4']);
	});

	it('labels mixed ghost sources generically', () => {
		const mixed = [comment('m1', 1, { revision_number: 1, revision_id: 'r1' }), comment('m2', 2, { revision_number: 2 })];
		expect(shownPins(mixed, 'fA', frameA.revisions[2]).ghostLabel).toBe('Earlier pins');
	});

	it('returns nothing without a viewed revision', () => {
		expect(shownPins(scoped, 'fA', null)).toEqual({ real: [], ghosts: [], ghostLabel: '' });
	});
});

describe('revisions and candidates', () => {
	it('resolves the viewed revision with fallback to current', () => {
		expect(viewedRevision(frameA, 'r1')?.number).toBe(1);
		expect(viewedRevision(frameA, 'missing')?.number).toBe(3);
		expect(viewedRevision(frameA, null)?.number).toBe(3);
	});

	it('hides unpicked candidates from the revision strip', () => {
		const f = frame('fC', [
			revision('c1', 1),
			revision('c2', 2, { candidate_group: 'g', candidate_state: 'pending' }),
			revision('c3', 3, { candidate_group: 'g', candidate_state: 'dismissed' }),
			revision('c4', 4, { candidate_group: 'g', candidate_state: 'picked' })
		], 'c4');
		expect(visibleRevisions(f).map((r) => r.id)).toEqual(['c1', 'c4']);
	});

	it('returns the latest pending candidate group in order', () => {
		const f = frame('fC', [
			revision('a1', 1, { candidate_group: 'g1', candidate_state: 'pending' }),
			revision('b1', 2, { candidate_group: 'g2', candidate_state: 'pending' }),
			revision('b2', 3, { candidate_group: 'g2', candidate_state: 'pending' }),
			revision('b3', 4, { candidate_group: 'g2', candidate_state: 'dismissed' })
		], null);
		expect(pendingCandidateGroup(f).map((r) => r.id)).toEqual(['b1', 'b2']);
		expect(pendingCandidateGroup(frameA)).toEqual([]);
	});

	it('lists the comment numbers a revision addresses', () => {
		const r = revision('r3', 3, { addresses: ['c2', 'c1'] });
		expect(addressedNumbers(r, comments)).toEqual([1, 2]);
		expect(joinNumbers([1, 2])).toBe('1 and 2');
		expect(joinNumbers([1, 2, 5])).toBe('1, 2 and 5');
		expect(joinNumbers([4])).toBe('4');
	});

	it('steps between neighbouring ids', () => {
		expect(neighbour(['a', 'b', 'c'], 'b', 1)).toBe('c');
		expect(neighbour(['a', 'b', 'c'], 'c', 1)).toBeNull();
		expect(neighbour(['a', 'b', 'c'], 'a', -1)).toBeNull();
		expect(neighbour(['a'], 'z', 1)).toBeNull();
	});
});

describe('all-comments grouping', () => {
	it('groups every comment under its block or clip with blocks first', () => {
		const withClip = { ...storyline, clips: [{ id: 'clipX', title: 'Lab' }] } as unknown as Storyline;
		const groups = groupAll(withClip, comments);
		expect(groups.map((g) => g.key)).toEqual(['block:b', 'clip:clipX']);
		expect(groups[0].comments).toHaveLength(5);
		expect(groups[0].label).toBe('01 · Bench');
		expect(groups[1].label).toBe('C1 · Lab');
	});
});

describe('candidate sets on one frame', () => {
	const at = (n: number) => `2026-01-01T00:0${n}:00Z`;
	const f = frame('fC', [
		revision('v1', 1),
		revision('v2', 2),
		revision('v3', 3, { candidate_group: 'X', candidate_state: 'pending', created_at: at(3) }),
		revision('v4', 4, { candidate_group: 'X', candidate_state: 'pending', created_at: at(3) }),
		revision('v5', 5, { candidate_group: 'Y', candidate_state: 'picked', created_at: at(1) }),
		revision('v6', 6, { candidate_group: 'Y', candidate_state: 'dismissed', created_at: at(1) })
	], 'v5');

	it('shows the current revision and only the pending set as candidates', () => {
		expect(shownRevision(f)?.id).toBe('v5');
		expect(pendingCandidateSets(f).map((set) => set.map((r) => r.id))).toEqual([['v3', 'v4']]);
		expect(shownRevision(frame('e', [], null))).toBeNull();
	});

	it('keeps pending groups separate and puts the newest first', () => {
		const two = frame('fD', [
			revision('a', 1, { candidate_group: 'A', candidate_state: 'pending', created_at: at(1) }),
			revision('b', 2, { candidate_group: 'A', candidate_state: 'pending', created_at: at(1) }),
			revision('c', 3, { candidate_group: 'B', candidate_state: 'pending', created_at: at(5) }),
			revision('d', 4, { candidate_group: 'B', candidate_state: 'pending', created_at: at(5) })
		], null);
		expect(pendingCandidateSets(two).map((set) => set.map((r) => r.id))).toEqual([['c', 'd'], ['a', 'b']]);
		expect(pendingCandidateGroup(two).map((r) => r.id)).toEqual(['c', 'd']);
	});
});

describe('rejected candidates', () => {
	it('excludes rejected candidates from pending sets and keeps them visible in the strip', () => {
		const f = frame('fE', [
			revision('v1', 1),
			revision('v2', 2, { candidate_group: 'X', candidate_state: 'rejected' }),
			revision('v3', 3, { candidate_group: 'X', candidate_state: 'rejected' }),
			revision('v4', 4, { candidate_group: 'Y', candidate_state: 'dismissed' })
		], 'v1');
		expect(pendingCandidateSets(f)).toEqual([]);
		expect(visibleRevisions(f).map((r) => r.id)).toEqual(['v1', 'v2', 'v3']);
	});
});

describe('candidate viewer helpers', () => {
	const at = (n: number) => `2026-01-01T00:0${n}:00Z`;
	const sets = [
		[
			revision('c', 3, { candidate_group: 'B', candidate_state: 'pending', created_at: at(5) }),
			revision('d', 4, { candidate_group: 'B', candidate_state: 'pending', created_at: at(5) })
		],
		[
			revision('a', 1, { candidate_group: 'A', candidate_state: 'pending', created_at: at(1) }),
			revision('b', 2, { candidate_group: 'A', candidate_state: 'pending', created_at: at(1) })
		]
	];

	it('keeps the set being looked at when a newer set arrives', () => {
		expect(activeSet(sets, 'A')[0].id).toBe('a');
		expect(activeSet(sets, null)[0].id).toBe('c');
		expect(activeSet(sets, 'gone')[0].id).toBe('c');
		expect(activeSet([], 'A')).toEqual([]);
	});

	it('steps through candidates without wrapping', () => {
		expect(stepIndex(3, 0, 1)).toBe(1);
		expect(stepIndex(3, 2, 1)).toBe(2);
		expect(stepIndex(3, 0, -1)).toBe(0);
		expect(stepIndex(3, -1, 1)).toBe(-1);
		expect(stepIndex(0, 0, 1)).toBe(-1);
	});

	it('gives pending candidates the same aspect as the finished ones', () => {
		const mixed = [revision('p', 1, { width: null, height: null, state: 'pending' }), revision('r', 2, { width: 1024, height: 576 })];
		expect(candidateAspect(mixed)).toBe('1024/576');
		expect(candidateAspect([revision('p', 1, { width: null, height: null })])).toBe('9/16');
	});

	it('only offers Make current for finished revisions that are not candidates or rejected', () => {
		expect(canMakeCurrent(revision('a', 1))).toBe(true);
		expect(canMakeCurrent(revision('b', 2, { candidate_group: 'X', candidate_state: 'picked' }))).toBe(true);
		expect(canMakeCurrent(revision('c', 3, { candidate_group: 'X', candidate_state: 'rejected' }))).toBe(false);
		expect(canMakeCurrent(revision('d', 4, { candidate_group: 'X', candidate_state: 'pending' }))).toBe(false);
		expect(canMakeCurrent(revision('e', 5, { state: 'pending' }))).toBe(false);
	});
});
