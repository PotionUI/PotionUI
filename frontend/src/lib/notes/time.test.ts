import { describe, it, expect } from 'vitest';
import {
	containsPlayhead,
	formatClock,
	formatRange,
	formatSeconds,
	fpsLabel,
	makeTime,
	msFromPointer,
	pointTime,
	ratioOf,
	rulerTicks,
	snapMs,
	stepMs
} from './time';

describe('snapping', () => {
	it('snaps to 0.1s', () => {
		expect(snapMs(2449)).toBe(2400);
		expect(snapMs(2451)).toBe(2500);
		expect(snapMs(-30)).toBe(0);
	});

	it('steps the playhead by 0.1s and clamps to the clip', () => {
		expect(stepMs(2600, 1, 5000)).toBe(2700);
		expect(stepMs(0, -1, 5000)).toBe(0);
		expect(stepMs(5000, 1, 5000)).toBe(5000);
	});

	it('maps pointer position to snapped time', () => {
		expect(msFromPointer(150, 50, 200, 5000)).toBe(2500);
		expect(msFromPointer(0, 50, 200, 5000)).toBe(0);
		expect(msFromPointer(900, 50, 200, 5000)).toBe(5000);
	});
});

describe('formatting', () => {
	it('shows seconds with one decimal, never frames', () => {
		expect(formatSeconds(2400)).toBe('2.4s');
		expect(formatSeconds(900)).toBe('0.9s');
	});

	it('formats a point and a range', () => {
		expect(formatRange({ start_ms: 2400, end_ms: 2400 })).toBe('2.4s');
		expect(formatRange({ start_ms: 2400, end_ms: 3100 })).toBe('2.4s–3.1s');
		expect(formatRange(null)).toBe('');
	});

	it('formats the transport clock', () => {
		expect(formatClock(2600, 5000)).toBe('2.6s / 5.0s');
	});

	it('states the snap precision with the clip fps', () => {
		expect(fpsLabel(24)).toBe('snaps to 24 fps · 0.1s');
		expect(fpsLabel(null)).toBe('snaps to 24 fps · 0.1s');
	});
});

describe('time ranges', () => {
	it('orders and clamps range ends', () => {
		expect(makeTime(3100, 2400, 5000)).toEqual({ start_ms: 2400, end_ms: 3100 });
		expect(makeTime(4000, 9000, 5000)).toEqual({ start_ms: 4000, end_ms: 5000 });
	});

	it('creates a point time', () => {
		expect(pointTime(2640, 5000)).toEqual({ start_ms: 2600, end_ms: 2600 });
	});

	it('shows a range pin only while the playhead is inside it', () => {
		const time = { start_ms: 2400, end_ms: 3100 };
		expect(containsPlayhead(time, 2400)).toBe(true);
		expect(containsPlayhead(time, 3200)).toBe(false);
	});

	it('shows a point pin within about 0.3s', () => {
		const time = { start_ms: 900, end_ms: 900 };
		expect(containsPlayhead(time, 1200)).toBe(true);
		expect(containsPlayhead(time, 1300)).toBe(false);
	});

	it('treats a note without time as always visible', () => {
		expect(containsPlayhead(null, 4000)).toBe(true);
	});

	it('computes ratios', () => {
		expect(ratioOf(2500, 5000)).toBe(0.5);
		expect(ratioOf(1, 0)).toBe(0);
	});

	it('builds a ruler with whole second labels', () => {
		const ticks = rulerTicks(5000);
		expect(ticks.map((t) => t.label)).toEqual(['0s', '1s', '2s', '3s', '4s', '5s']);
		expect(rulerTicks(60000).length).toBeLessThanOrEqual(9);
	});
});
