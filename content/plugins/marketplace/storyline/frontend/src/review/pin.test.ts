import { describe, it } from 'node:test';
import { expect } from './expect.test-helpers.ts';
import { boxFromPoints, clamp01, cropStyle, fitRect, isValidPin, moveBox, normalizeBox, pinRect, pointFromClient, pointPin, resizeBox, MIN_BOX } from './pin.ts';

describe('pin geometry', () => {
	it('clamps to the unit range and rejects non-finite values', () => {
		expect(clamp01(-1)).toBe(0);
		expect(clamp01(2)).toBe(1);
		expect(clamp01(Number.NaN)).toBe(0);
	});

	it('fits media letterboxed inside the container', () => {
		const fit = fitRect({ w: 1000, h: 500 }, { w: 720, h: 1280 });
		expect(fit.h).toBeCloseTo(500);
		expect(fit.w).toBeCloseTo(281.25);
		expect(fit.x).toBeCloseTo((1000 - 281.25) / 2);
	});

	it('maps client coordinates into fractions of the media and clamps outside clicks', () => {
		const fit = { x: 100, y: 0, w: 200, h: 400 };
		expect(pointFromClient(200, 200, fit, { x: 0, y: 0 })).toEqual({ x: 0.5, y: 0.5 });
		expect(pointFromClient(10, 900, fit, { x: 0, y: 0 })).toEqual({ x: 0, y: 1 });
		expect(pointFromClient(10, 10, { x: 0, y: 0, w: 0, h: 0 }, { x: 0, y: 0 })).toEqual({ x: 0, y: 0 });
	});

	it('builds a point pin rounded to three decimals', () => {
		expect(pointPin({ x: 0.123456, y: 1.4 })).toEqual({ kind: 'point', x: 0.123, y: 1 });
	});

	it('normalises a dragged box regardless of drag direction', () => {
		const a = boxFromPoints({ x: 0.6, y: 0.7 }, { x: 0.2, y: 0.3 });
		expect(a).toEqual({ kind: 'box', x: 0.2, y: 0.3, w: 0.4, h: 0.4 });
	});

	it('enforces a minimum box size and keeps the box inside the frame', () => {
		const tiny = boxFromPoints({ x: 0.5, y: 0.5 }, { x: 0.5, y: 0.5 });
		expect(tiny.w).toBe(MIN_BOX);
		const edge = normalizeBox({ kind: 'box', x: 0.99, y: 0.99, w: 0.3, h: 0.3 });
		expect(edge.x + (edge.w ?? 0)).toBeLessThanOrEqual(1);
		expect(edge.y + (edge.h ?? 0)).toBeLessThanOrEqual(1);
	});

	it('resizes from a corner handle without inverting', () => {
		const box = { kind: 'box' as const, x: 0.2, y: 0.2, w: 0.4, h: 0.4 };
		const out = resizeBox(box, 'se', { x: 0.9, y: 0.8 });
		expect(out).toEqual({ kind: 'box', x: 0.2, y: 0.2, w: 0.7, h: 0.6 });
		const squeezed = resizeBox(box, 'nw', { x: 0.9, y: 0.9 });
		expect(squeezed.w).toBe(MIN_BOX);
	});

	it('moves a box and clamps at the edges', () => {
		const box = { kind: 'box' as const, x: 0.5, y: 0.5, w: 0.4, h: 0.4 };
		const out = moveBox(box, 0.5, -1);
		expect(out.x).toBeCloseTo(0.6);
		expect(out.y).toBe(0);
	});

	it('converts pins to pixel rects on the fitted media', () => {
		const fit = { x: 10, y: 20, w: 200, h: 100 };
		expect(pinRect({ kind: 'point', x: 0.5, y: 0.5 }, fit)).toEqual({ x: 110, y: 70, w: 0, h: 0 });
		expect(pinRect({ kind: 'box', x: 0.1, y: 0.2, w: 0.5, h: 0.5 }, fit)).toEqual({ x: 30, y: 40, w: 100, h: 50 });
	});

	it('validates pins', () => {
		expect(isValidPin(null)).toBe(false);
		expect(isValidPin({ kind: 'point', x: 0.5, y: 1.2 })).toBe(false);
		expect(isValidPin({ kind: 'box', x: 0.5, y: 0.5, w: 0.6, h: 0.1 })).toBe(false);
		expect(isValidPin({ kind: 'box', x: 0.5, y: 0.5, w: 0.5, h: 0.1 })).toBe(true);
	});

	it('centres a crop on the pin', () => {
		const crop = cropStyle({ kind: 'point', x: 0.5, y: 0.5 }, 56, 1);
		expect(crop.left + crop.width / 2).toBeCloseTo(28);
		expect(crop.top + crop.height / 2).toBeCloseTo(28);
	});
});
