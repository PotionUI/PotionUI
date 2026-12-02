import { describe, it } from 'node:test';
import { expect } from './expect.test-helpers.ts';
import type { Block, Clip } from '../types.ts';
import { activeAt, assignLanes, clipSegments, isRange, msFromPointer, ratioOf, rulerTicks, segmentAt, snapMs, spanFromDrag, spanOf } from './timeline.ts';

describe('timeline mapping', () => {
	it('maps pointer position to snapped milliseconds', () => {
		expect(msFromPointer(150, 100, 1000, 12000)).toBe(600);
		expect(msFromPointer(50, 100, 1000, 12000)).toBe(0);
		expect(msFromPointer(5000, 100, 1000, 12000)).toBe(12000);
		expect(msFromPointer(150, 100, 0, 12000)).toBe(0);
		expect(snapMs(1234)).toBe(1200);
	});

	it('turns a drag into a range or a point', () => {
		expect(spanFromDrag(5000, 3200)).toEqual({ start: 3200, end: 5000 });
		expect(spanFromDrag(4100, 4200)).toEqual({ start: 4100, end: null });
	});

	it('reads comment time spans', () => {
		const range = { time_start_ms: 3200, time_end_ms: 5000 };
		const point = { time_start_ms: 9400, time_end_ms: null };
		expect(isRange(range)).toBe(true);
		expect(isRange(point)).toBe(false);
		expect(spanOf(point)).toEqual({ start: 9400, end: null });
		expect(spanOf({ time_start_ms: null, time_end_ms: null })).toBeNull();
		expect(activeAt(range, 4000)).toBe(true);
		expect(activeAt(range, 6000)).toBe(false);
		expect(activeAt(point, 9700)).toBe(true);
		expect(activeAt(point, 11000)).toBe(false);
	});

	it('clamps ratios', () => {
		expect(ratioOf(6000, 12000)).toBe(0.5);
		expect(ratioOf(99000, 12000)).toBe(1);
		expect(ratioOf(1, 0)).toBe(0);
	});

	it('stacks overlapping range markers into lanes', () => {
		const lanes = assignLanes(
			[
				{ id: 'a', start: 3200, end: 5000 },
				{ id: 'b', start: 4000, end: null },
				{ id: 'c', start: 9400, end: null }
			],
			600
		);
		expect(lanes.find((l) => l.id === 'a')?.lane).toBe(0);
		expect(lanes.find((l) => l.id === 'b')?.lane).toBe(1);
		expect(lanes.find((l) => l.id === 'c')?.lane).toBe(0);
	});

	it('lays blocks out back to back and finds the block at the playhead', () => {
		const blocks = [
			{ id: 'x', title: 'Lab', position: 3, duration_ms: 3500 },
			{ id: 'y', title: 'Bench', position: 4, duration_ms: 4500 },
			{ id: 'z', title: 'Swirl', position: 5, duration_ms: 4000 }
		] as Block[];
		const clip = { block_ids: ['x', 'y', 'z'] } as Clip;
		const segments = clipSegments(clip, blocks);
		expect(segments.map((s) => [s.startMs, s.endMs])).toEqual([[0, 3500], [3500, 8000], [8000, 12000]]);
		expect(segments.map((s) => s.number)).toEqual([1, 2, 3]);
		expect(segmentAt(segments, 4100)?.blockId).toBe('y');
		expect(segmentAt(segments, 3500)?.blockId).toBe('y');
		expect(segmentAt(segments, 99999)?.blockId).toBe('z');
		expect(segmentAt([], 0)).toBeNull();
	});

	it('picks ruler ticks that fit', () => {
		expect(rulerTicks(12000, 8)).toEqual([0, 2000, 4000, 6000, 8000, 10000, 12000]);
		expect(rulerTicks(0)).toEqual([]);
	});
});
