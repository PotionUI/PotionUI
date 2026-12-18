import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	checkGroup,
	clipSpans,
	filterBlocks,
	frameTag,
	isContiguous,
	rangeSelection,
	rolesForAdd,
	selectionRange,
	statusCounts,
	stepDuration,
	toggleSelection,
	blockCover,
	pendingGeneration,
	pendingRevision
} from './board.ts';
import { block, clip, frame, rev } from './fixtures.test-helpers.ts';
import type { Storyline } from './types.ts';

const blocks = [
	block({ id: 'a', position: 0, status: 'approved', approved_at: 'x', duration_ms: 3000 }),
	block({ id: 'b', position: 1, status: 'approved', approved_at: 'x', duration_ms: 4000 }),
	block({ id: 'c', position: 2, status: 'changes_requested', duration_ms: 3500 }),
	block({ id: 'd', position: 3, status: 'draft', duration_ms: 4000 })
];

test('statusCounts and filterBlocks', () => {
	assert.deepEqual(statusCounts(blocks), { draft: 1, changes_requested: 1, approved: 2, in_clip: 0, clip_ready: 0 });
	assert.deepEqual(filterBlocks(blocks, 'approved').map((b) => b.id), ['a', 'b']);
	assert.equal(filterBlocks(blocks, 'all').length, 4);
});

test('isContiguous respects play order not selection order', () => {
	assert.equal(isContiguous(blocks, ['b', 'a']), true);
	assert.equal(isContiguous(blocks, ['a', 'c']), false);
	assert.equal(isContiguous(blocks, []), false);
	assert.equal(isContiguous(blocks, ['a', 'ghost']), false);
});

test('checkGroup summarises a valid selection', () => {
	const out = checkGroup(blocks, [], ['a', 'b']);
	assert.equal(out.ok, true);
	assert.equal(out.allApproved, true);
	assert.equal(out.durationMs, 7000);
	assert.equal(out.range, '01–02');
});

test('checkGroup rejects gaps, empties and blocks already in a clip', () => {
	assert.equal(checkGroup(blocks, [], ['a', 'c']).ok, false);
	assert.equal(checkGroup(blocks, [], []).ok, false);
	const taken = [clip({ id: 'k', block_ids: ['a'] })];
	assert.equal(checkGroup(blocks, taken, ['a', 'b']).ok, false);
	assert.equal(checkGroup(blocks, [], ['b', 'c']).allApproved, false);
});

test('toggleSelection and rangeSelection', () => {
	assert.deepEqual(toggleSelection(['a'], 'b'), ['a', 'b']);
	assert.deepEqual(toggleSelection(['a', 'b'], 'a'), ['b']);
	assert.deepEqual(rangeSelection(blocks, 'd', 'b'), ['b', 'c', 'd']);
	assert.equal(selectionRange(blocks, ['c']), '03');
});

test('clipSpans orders clips by first block and numbers them', () => {
	const spans = clipSpans(blocks, [clip({ id: 'k2', block_ids: ['c', 'd'] }), clip({ id: 'k1', block_ids: ['a', 'b'] })]);
	assert.deepEqual(spans.map((s) => [s.clip.id, s.first, s.last, s.number]), [
		['k1', 0, 1, 1],
		['k2', 2, 3, 2]
	]);
});

test('frameTag uses label, role, then letter', () => {
	const frames = [frame({ id: 'x', role: 'first' }), frame({ id: 'y', role: 'angle' }), frame({ id: 'z', role: 'angle', label: 'hero' })];
	assert.equal(frameTag(frames[0], 0, frames), 'FIRST');
	assert.equal(frameTag(frames[1], 1, frames), 'B');
	assert.equal(frameTag(frames[2], 2, frames), 'HERO');
});

test('stepDuration clamps', () => {
	assert.equal(stepDuration(4000, 1), 4500);
	assert.equal(stepDuration(500, -1), 500);
	assert.equal(stepDuration(60000, 1), 60000);
});

test('rolesForAdd', () => {
	assert.deepEqual(rolesForAdd('angles', 2), ['angle', 'angle']);
	assert.deepEqual(rolesForAdd('first_last', 2), ['first', 'last']);
	assert.deepEqual(rolesForAdd('reference', 1), ['reference']);
});

test('blockCover prefers main then first and skips pending frames', () => {
	const pending = frame({ id: 'p', role: 'main', revisions: [rev({ id: 'r9', state: 'pending', url: null, thumbnail_url: null })], current_revision_id: 'r9' });
	const first = frame({ id: 'q', role: 'first', revisions: [rev({ id: 'r2', thumbnail_url: '/q.png' })], current_revision_id: 'r2' });
	assert.equal(blockCover(block({ frames: [pending, first] }))?.id, 'r2');
	assert.equal(blockCover(block({ frames: [pending] })), null);
});

test('pendingGeneration finds a running frame generation and labels it', () => {
	const running = frame({ role: 'angle', revisions: [rev({ id: 'r7', state: 'pending', generation_id: 'gen-1' })], current_revision_id: null });
	const story = { blocks: [block({ id: 'a', position: 0 }), block({ id: 'b', position: 1, frames: [running] })], clips: [] } as unknown as Storyline;
	assert.deepEqual(pendingGeneration(story), { generationId: 'gen-1', label: '02·A' });
});

import { aspectRatioOf, dayBucket, moveBlock, shiftBlock, sourceOf } from './board.ts';

test('sourceOf maps picker origins to API sources', () => {
	assert.deepEqual(sourceOf({ origin: { kind: 'history', generationId: 'g', fileId: 'f' } }), { output_id: 'f' });
	assert.deepEqual(sourceOf({ origin: { kind: 'library', itemId: 'i' } }), { library_item_id: 'i' });
	assert.equal(sourceOf({ origin: { kind: 'kit' } }), null);
	assert.equal(sourceOf({}), null);
});

test('aspectRatioOf prefers pixels then the aspect label', () => {
	assert.equal(aspectRatioOf({ aspect: '9:16', width: 720, height: 1280 }), 0.5625);
	assert.equal(aspectRatioOf({ aspect: '16:9', width: null, height: null }), 16 / 9);
	assert.equal(aspectRatioOf({ aspect: 'x', width: null, height: null }), 9 / 16);
});

test('moveBlock and shiftBlock reorder ids', () => {
	assert.deepEqual(moveBlock(['a', 'b', 'c', 'd'], 'a', 'c', 'after'), ['b', 'c', 'a', 'd']);
	assert.deepEqual(moveBlock(['a', 'b', 'c', 'd'], 'd', 'a', 'before'), ['d', 'a', 'b', 'c']);
	assert.deepEqual(moveBlock(['a', 'b'], 'a', 'a', 'after'), ['a', 'b']);
	assert.deepEqual(shiftBlock(['a', 'b', 'c'], 'b', -1), ['b', 'a', 'c']);
	assert.deepEqual(shiftBlock(['a', 'b', 'c'], 'a', -1), ['a', 'b', 'c']);
});

test('dayBucket', () => {
	const now = new Date(2026, 11, 2, 12).getTime();
	assert.equal(dayBucket(new Date(2026, 11, 2, 1).toISOString(), now), 'Today');
	assert.equal(dayBucket(new Date(2026, 11, 1, 23).toISOString(), now), 'Yesterday');
	assert.equal(dayBucket('nope', now), '');
});

import { minimapSegments, normalizeProgress, thumbOf } from './board.ts';

test('minimapSegments splits around the viewport', () => {
	assert.deepEqual(minimapSegments(6, 2, 3), { before: [0, 1], inside: [2, 3], after: [4, 5] });
	assert.deepEqual(minimapSegments(0, 0, 0), { before: [], inside: [], after: [] });
});

test('normalizeProgress accepts fractions and percents', () => {
	assert.equal(normalizeProgress(0.62), 0.62);
	assert.equal(normalizeProgress(62), 0.62);
	assert.equal(normalizeProgress(null), null);
	assert.equal(normalizeProgress(-1), null);
});

test('thumbOf builds history thumbnails and falls back for library items', () => {
	assert.equal(thumbOf({ origin: { kind: 'history', fileId: 'f1' } }), '/api/media/files/f1?size=medium');
	assert.equal(thumbOf({ origin: { kind: 'library' }, item: { thumbnail_url: '/t.png' } }), '/t.png');
	assert.equal(thumbOf({}), null);
});

test('pendingRevision ignores generating candidates that were dismissed or rejected', () => {
	const f = (state: 'dismissed' | 'rejected' | 'pending') =>
		frame({ revisions: [rev({ id: 'c1', state: 'pending', candidate_group: 'g', candidate_state: state })], current_revision_id: null });
	assert.equal(pendingRevision(f('dismissed')), null);
	assert.equal(pendingRevision(f('rejected')), null);
	assert.equal(pendingRevision(f('pending'))?.id, 'c1');
});
