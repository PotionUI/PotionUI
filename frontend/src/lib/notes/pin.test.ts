import { describe, it, expect } from 'vitest';
import {
	boxFromPoints,
	clamp01,
	cropStyle,
	describePin,
	fitRect,
	isValidPin,
	MIN_BOX,
	moveBox,
	pinRect,
	pointFromClient,
	pointPin,
	resizeBox
} from './pin';

describe('fitRect', () => {
	it('letterboxes a tall image inside a wide container', () => {
		const fit = fitRect({ w: 800, h: 600 }, { w: 1024, h: 1792 }, 0);
		expect(fit.h).toBeCloseTo(600);
		expect(fit.w).toBeCloseTo(600 * (1024 / 1792));
		expect(fit.x).toBeCloseTo((800 - fit.w) / 2);
		expect(fit.y).toBeCloseTo(0);
	});

	it('respects stage padding', () => {
		const fit = fitRect({ w: 500, h: 500 }, { w: 100, h: 100 }, 24);
		expect(fit.w).toBeCloseTo(452);
		expect(fit.x).toBeCloseTo(24);
	});

	it('falls back to the padded box when dimensions are unknown', () => {
		expect(fitRect({ w: 300, h: 200 }, null, 10)).toEqual({ x: 10, y: 10, w: 280, h: 180 });
	});
});

describe('pointFromClient', () => {
	const fit = { x: 100, y: 50, w: 200, h: 400 };

	it('maps client coordinates to fractions of the rendered media', () => {
		expect(pointFromClient(200, 250, fit, { x: 0, y: 0 })).toEqual({ x: 0.5, y: 0.5 });
	});

	it('accounts for the container origin', () => {
		expect(pointFromClient(250, 300, fit, { x: 50, y: 50 })).toEqual({ x: 0.5, y: 0.5 });
	});

	it('clamps outside the media to 0..1', () => {
		expect(pointFromClient(0, 9999, fit, { x: 0, y: 0 })).toEqual({ x: 0, y: 1 });
	});
});

describe('boxes', () => {
	it('builds a normalised box from two corners in any order', () => {
		expect(boxFromPoints({ x: 0.6, y: 0.7 }, { x: 0.2, y: 0.1 })).toEqual({ kind: 'box', x: 0.2, y: 0.1, w: 0.4, h: 0.6 });
	});

	it('enforces the minimum size and keeps the box inside the image', () => {
		const pin = boxFromPoints({ x: 0.99, y: 0.99 }, { x: 0.99, y: 0.99 });
		expect(pin.w).toBe(MIN_BOX);
		expect((pin.x ?? 0) + (pin.w ?? 0)).toBeLessThanOrEqual(1);
		expect(isValidPin(pin)).toBe(true);
	});

	it('resizes from the south-east corner', () => {
		const pin = resizeBox({ kind: 'box', x: 0.2, y: 0.2, w: 0.2, h: 0.2 }, 'se', { x: 0.7, y: 0.9 });
		expect(pin).toEqual({ kind: 'box', x: 0.2, y: 0.2, w: 0.5, h: 0.7 });
	});

	it('resizes from the north-west corner without inverting', () => {
		const pin = resizeBox({ kind: 'box', x: 0.2, y: 0.2, w: 0.2, h: 0.2 }, 'nw', { x: 0.9, y: 0.9 });
		expect(pin.w).toBeGreaterThanOrEqual(MIN_BOX);
		expect(isValidPin(pin)).toBe(true);
	});

	it('moves a box and clamps to the edge', () => {
		const pin = moveBox({ kind: 'box', x: 0.7, y: 0.1, w: 0.2, h: 0.2 }, 0.5, 0);
		expect(pin.x).toBeCloseTo(0.8);
	});
});

describe('pin helpers', () => {
	it('rounds a point to three decimals', () => {
		expect(pointPin({ x: 0.123456, y: 0.9999 })).toEqual({ kind: 'point', x: 0.123, y: 1 });
	});

	it('projects a box onto the fitted media rect', () => {
		const rect = pinRect({ kind: 'box', x: 0.5, y: 0.25, w: 0.25, h: 0.5 }, { x: 10, y: 20, w: 400, h: 200 });
		expect(rect).toEqual({ x: 210, y: 70, w: 100, h: 100 });
	});

	it('validates ranges', () => {
		expect(isValidPin({ kind: 'point', x: 1.2, y: 0 })).toBe(false);
		expect(isValidPin({ kind: 'box', x: 0.5, y: 0.5, w: 0.6, h: 0.1 })).toBe(false);
		expect(isValidPin({ kind: 'box', x: 0.5, y: 0.5, w: 0, h: 0.1 })).toBe(false);
		expect(isValidPin(null)).toBe(false);
	});

	it('describes pins with mono friendly coordinates', () => {
		expect(describePin(null)).toBe('No pin');
		expect(describePin({ kind: 'point', x: 0.5, y: 0.25 })).toBe('Point · x 0.50 y 0.25');
		expect(describePin({ kind: 'box', x: 0.62, y: 0.18, w: 0.16, h: 0.17 })).toBe('Box · x 0.62 y 0.18 · 0.16 × 0.17');
	});

	it('scales a crop so the pinned region fills the thumbnail and keeps the image aspect', () => {
		const square = cropStyle({ kind: 'box', x: 0.5, y: 0.5, w: 0.25, h: 0.25 }, 56);
		expect(square.width).toBeCloseTo(224);
		expect(square.height).toBeCloseTo(224);
		expect(square.left).toBeCloseTo(28 - 0.625 * 224);
		const portrait = cropStyle({ kind: 'box', x: 0.2, y: 0.2, w: 0.2, h: 0.2 }, 56, 1024 / 1792);
		expect(portrait.width / portrait.height).toBeCloseTo(1024 / 1792);
		expect(portrait.height).toBeCloseTo(56 / 0.2);
	});

	it('centres a landscape region by its longer pixel side', () => {
		const crop = cropStyle({ kind: 'box', x: 0, y: 0, w: 0.5, h: 0.2 }, 56, 2);
		expect(crop.width).toBeCloseTo(56 * 2 / 1);
		expect(crop.top).toBeCloseTo(28 - 0.1 * crop.height);
	});

	it('clamps non finite values', () => {
		expect(clamp01(Number.NaN)).toBe(0);
		expect(clamp01(5)).toBe(1);
	});
});
