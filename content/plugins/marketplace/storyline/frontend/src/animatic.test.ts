import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildTimeline, clampDuration, dragDuration, locate, playheadPercent, stepSegment, totalDuration } from './animatic.ts';
import { block, clip, rev } from './fixtures.test-helpers.ts';

const blocks = [
	block({ id: 'a', position: 0, duration_ms: 3000, clip_id: 'k' }),
	block({ id: 'b', position: 1, duration_ms: 4000, clip_id: 'k' }),
	block({ id: 'c', position: 2, duration_ms: 3500 })
];
const video = rev({ id: 'v1', media_type: 'video', url: '/v.mp4', state: 'ready' });
const readyClip = clip({ id: 'k', block_ids: ['a', 'b'], current_revision_id: 'v1', revisions: [video], status: 'done' });

test('clips mode merges clip blocks into one video segment', () => {
	const segs = buildTimeline({ blocks, clips: [readyClip] }, 'clips');
	assert.equal(segs.length, 2);
	assert.deepEqual([segs[0].kind, segs[0].start, segs[0].duration, segs[0].videoUrl], ['clip', 0, 7000, '/v.mp4']);
	assert.deepEqual([segs[1].kind, segs[1].start, segs[1].duration], ['still', 7000, 3500]);
	assert.equal(totalDuration(segs), 10500);
});

test('stills mode ignores clips', () => {
	const segs = buildTimeline({ blocks, clips: [readyClip] }, 'stills');
	assert.equal(segs.length, 3);
	assert.ok(segs.every((s) => s.kind === 'still' && s.videoUrl === null));
});

test('a clip without a ready revision stays stills and flags pending when generating', () => {
	const generating = clip({ id: 'k', block_ids: ['a', 'b'], status: 'generating' });
	const segs = buildTimeline({ blocks, clips: [generating] }, 'clips');
	assert.equal(segs.length, 3);
	assert.equal(segs[0].pending, true);
	assert.equal(segs[2].pending, false);
});

test('locate maps time to segment and offset, clamping the ends', () => {
	const segs = buildTimeline({ blocks, clips: [readyClip] }, 'clips');
	assert.deepEqual(locate(segs, 2000), { index: 0, offset: 2000 });
	assert.deepEqual(locate(segs, 7000), { index: 1, offset: 0 });
	assert.equal(locate(segs, 999999).index, 1);
	assert.equal(locate(segs, -5).index, 0);
	assert.equal(locate([], 5).index, -1);
});

test('stepSegment goes to next start, restarts current, then previous', () => {
	const segs = buildTimeline({ blocks, clips: [readyClip] }, 'clips');
	assert.equal(stepSegment(segs, 1000, 1), 7000);
	assert.equal(stepSegment(segs, 8500, -1), 7000);
	assert.equal(stepSegment(segs, 7500, -1), 0);
	assert.equal(stepSegment(segs, 9000, 1), 10500);
});

test('duration math', () => {
	assert.equal(clampDuration(120), 500);
	assert.equal(clampDuration(4049), 4000);
	assert.equal(dragDuration(4000, 50, 0.1), 4500);
	assert.equal(dragDuration(4000, -1000, 0.1), 500);
	assert.equal(dragDuration(4000, 50, 0), 4000);
	assert.equal(playheadPercent(buildTimeline({ blocks, clips: [] }, 'stills'), 5250), 50);
});
