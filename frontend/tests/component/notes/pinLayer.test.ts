import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest';
import { flushSync } from 'svelte';
import { mountComponent } from '../helpers/mount';
import PinLayer from '$lib/components/notes/PinLayer.svelte';

const NOTE = {
	id: 'n1',
	number: 1,
	target: { kind: 'output', output_id: 'o1', generation_id: 'g1', output_index: 0 },
	status: 'open',
	resolved_by: null,
	resolved_by_label: null,
	resolved_at: null,
	text: 'Hand morphs',
	tags: [],
	pin: { kind: 'box', x: 0.2, y: 0.3, w: 0.2, h: 0.2 },
	time: null,
	origin: 'ui',
	origin_label: null,
	message_count: 0,
	unread_count: 0,
	has_unread_reply: false,
	linked_generation_ids: [],
	last_activity_at: '',
	created_at: '',
	updated_at: ''
};

const composer = { mode: 'box', pin: null, time: null, tags: [], text: '', saving: false, error: null };

function stubSize(width: number, height: number) {
	const w = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientWidth');
	const h = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientHeight');
	Object.defineProperty(HTMLElement.prototype, 'clientWidth', { configurable: true, get: () => width });
	Object.defineProperty(HTMLElement.prototype, 'clientHeight', { configurable: true, get: () => height });
	const rect = HTMLElement.prototype.getBoundingClientRect;
	HTMLElement.prototype.getBoundingClientRect = function () {
		return { left: 0, top: 0, right: width, bottom: height, width, height, x: 0, y: 0, toJSON() {} } as DOMRect;
	};
	return () => {
		if (w) Object.defineProperty(HTMLElement.prototype, 'clientWidth', w);
		if (h) Object.defineProperty(HTMLElement.prototype, 'clientHeight', h);
		HTMLElement.prototype.getBoundingClientRect = rect;
	};
}

function props(over: Record<string, unknown> = {}) {
	return {
		notes: [NOTE],
		selectedId: null,
		composer: null,
		nextNumber: 2,
		media: { w: 100, h: 100 },
		showPins: true,
		isVideo: false,
		playheadMs: 0,
		onSelect: vi.fn(),
		onPin: vi.fn(),
		onMode: vi.fn(),
		onTogglePins: vi.fn(),
		...over
	};
}

describe('PinLayer', () => {
	let restore: () => void;
	beforeEach(() => {
		restore = stubSize(448, 448);
	});
	afterEach(() => restore());

	it('draws a numbered marker and a box for a pinned note and selects on click', () => {
		const p = props();
		const { target } = mountComponent(PinLayer, p);
		const marker = target.querySelector('[data-pin-marker="n1"]') as HTMLButtonElement;
		expect(marker.textContent?.trim()).toBe('1');
		expect(marker.getAttribute('aria-label')).toBe('Note 1');
		expect(target.querySelector('[data-pin-box="n1"]')).toBeTruthy();
		marker.click();
		expect(p.onSelect).toHaveBeenCalledWith(NOTE);
	});

	it('hides pins with the eye toggle off', () => {
		const { target } = mountComponent(PinLayer, props({ showPins: false }));
		expect(target.querySelector('[data-pin-marker]')).toBeNull();
		expect(target.querySelector('[aria-label="Show pins"]')).toBeTruthy();
	});

	it('shows a resolved pin as a check', () => {
		const { target } = mountComponent(PinLayer, props({ notes: [{ ...NOTE, status: 'resolved' }] }));
		expect(target.querySelector('[data-pin-marker="n1"] svg')).toBeTruthy();
	});

	it('shows video pins only while the playhead is inside the note time', () => {
		const timed = { ...NOTE, time: { start_ms: 2400, end_ms: 3100 } };
		const inside = mountComponent(PinLayer, props({ notes: [timed], isVideo: true, playheadMs: 2600 }));
		expect(inside.target.querySelector('[data-pin-marker="n1"]')).toBeTruthy();
		inside.destroy();
		const outside = mountComponent(PinLayer, props({ notes: [timed], isVideo: true, playheadMs: 4000 }));
		expect(outside.target.querySelector('[data-pin-marker="n1"]')).toBeNull();
	});

	it('labels the selected video pin with its time and text', () => {
		const timed = { ...NOTE, time: { start_ms: 2400, end_ms: 3100 } };
		const { target } = mountComponent(PinLayer, props({ notes: [timed], selectedId: 'n1', isVideo: true, playheadMs: 2600 }));
		expect(target.querySelector('[data-pin-label]')?.textContent).toContain('2.4s–3.1s');
		expect(target.querySelector('[data-pin-label]')?.textContent).toContain('Hand morphs');
	});

	it('offers point, box and no pin while a note is being composed', () => {
		const p = props({ composer });
		const { target } = mountComponent(PinLayer, p);
		const group = target.querySelector('[aria-label="Pin type"]')!;
		expect(group.querySelectorAll('button')).toHaveLength(3);
		(group.querySelector('[aria-label="No pin"]') as HTMLButtonElement).click();
		expect(p.onMode).toHaveBeenCalledWith('none');
		expect(target.querySelector('[data-pin-hint]')?.textContent).toContain('Drag to draw');
	});

	it('drops a point where the user clicks, as a fraction of the image', () => {
		const p = props({ composer: { ...composer, mode: 'point' } });
		const { target } = mountComponent(PinLayer, p);
		const capture = target.querySelector('[data-pin-capture]') as HTMLElement;
		capture.setPointerCapture = vi.fn();
		const down = new MouseEvent('pointerdown', { bubbles: true, clientX: 24 + 202, clientY: 24 + 101, button: 0 });
		const up = new MouseEvent('pointerup', { bubbles: true, clientX: 24 + 202, clientY: 24 + 101, button: 0 });
		capture.dispatchEvent(down);
		capture.dispatchEvent(up);
		expect(p.onPin).toHaveBeenCalledTimes(1);
		const pin = p.onPin.mock.calls[0][0];
		expect(pin.kind).toBe('point');
		expect(pin.x).toBeCloseTo(0.5, 1);
		expect(pin.y).toBeCloseTo(0.25, 1);
	});

	it('draws a box by dragging', () => {
		const p = props({ composer });
		const { target } = mountComponent(PinLayer, p);
		const capture = target.querySelector('[data-pin-capture]') as HTMLElement;
		capture.setPointerCapture = vi.fn();
		capture.dispatchEvent(new MouseEvent('pointerdown', { bubbles: true, clientX: 24 + 42, clientY: 24 + 42, button: 0 }));
		capture.dispatchEvent(new MouseEvent('pointermove', { bubbles: true, clientX: 24 + 202, clientY: 24 + 202, button: 0 }));
		const pin = p.onPin.mock.calls.at(-1)![0];
		expect(pin.kind).toBe('box');
		expect(pin.w).toBeGreaterThan(0.3);
		expect(pin.h).toBeGreaterThan(0.3);
	});

	it('renders resize handles and the size label for a drawn box', () => {
		const { target } = mountComponent(PinLayer, props({ notes: [], composer: { ...composer, pin: { kind: 'box', x: 0.2, y: 0.1, w: 0.34, h: 0.2 } } }));
		expect(target.querySelectorAll('[data-pin-handle]')).toHaveLength(8);
		expect(target.querySelector('[data-pin-size]')?.textContent?.trim()).toBe('34 × 20 %');
	});

	it('does not capture the stage when pinning is off', () => {
		const { target } = mountComponent(PinLayer, props({ composer: { ...composer, mode: 'none' } }));
		expect(target.querySelector('[data-pin-capture]')).toBeNull();
		flushSync();
	});

	it('a cancelled pointer only clears the drag and never drops a pin', () => {
		const p = props({ composer: { ...composer, mode: 'point' } });
		const { target } = mountComponent(PinLayer, p);
		const capture = target.querySelector('[data-pin-capture]') as HTMLElement;
		capture.setPointerCapture = vi.fn();
		capture.dispatchEvent(new MouseEvent('pointerdown', { bubbles: true, clientX: 100, clientY: 100, button: 0 }));
		capture.dispatchEvent(new MouseEvent('pointercancel', { bubbles: true, clientX: 100, clientY: 100 }));
		capture.dispatchEvent(new MouseEvent('pointerup', { bubbles: true, clientX: 100, clientY: 100 }));
		expect(p.onPin).not.toHaveBeenCalled();
	});

	it('drops a point at the centre with Enter and nudges it with the arrows', () => {
		const p = props({ composer: { ...composer, mode: 'point' } });
		const { target } = mountComponent(PinLayer, p);
		const capture = target.querySelector('[data-pin-capture]') as HTMLElement;
		capture.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
		expect(p.onPin).toHaveBeenLastCalledWith({ kind: 'point', x: 0.5, y: 0.5 });
		const q = props({ composer: { ...composer, mode: 'point', pin: { kind: 'point', x: 0.5, y: 0.5 } } });
		const second = mountComponent(PinLayer, q);
		const field = second.target.querySelector('[data-pin-capture]') as HTMLElement;
		field.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
		expect(q.onPin.mock.calls.at(-1)![0].x).toBeCloseTo(0.51);
		field.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', shiftKey: true, bubbles: true }));
		expect(q.onPin.mock.calls.at(-1)![0].y).toBeCloseTo(0.55);
	});

	it('draws a default box with Enter and resizes it with the arrows', () => {
		const p = props({ composer });
		const { target } = mountComponent(PinLayer, p);
		(target.querySelector('[data-pin-capture]') as HTMLElement).dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
		expect(p.onPin.mock.calls.at(-1)![0].kind).toBe('box');
		const q = props({ composer: { ...composer, pin: { kind: 'box', x: 0.2, y: 0.2, w: 0.2, h: 0.2 } } });
		const second = mountComponent(PinLayer, q);
		(second.target.querySelector('[data-pin-capture]') as HTMLElement).dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
		expect(q.onPin.mock.calls.at(-1)![0].w).toBeCloseTo(0.21);
	});
});
