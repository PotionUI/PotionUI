import type { NotePin } from '$lib/types/notes';

export interface Size {
	w: number;
	h: number;
}

export interface Rect {
	x: number;
	y: number;
	w: number;
	h: number;
}

export interface Point {
	x: number;
	y: number;
}

export type BoxHandle = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w';

export const MIN_BOX = 0.02;
export const POINT_MARKER_PX = 24;
export const DRAG_THRESHOLD_PX = 6;

export function clamp01(value: number): number {
	if (!Number.isFinite(value)) return 0;
	return Math.min(1, Math.max(0, value));
}

export function round3(value: number): number {
	return Math.round(value * 1000) / 1000;
}

export function fitRect(container: Size, media: Size | null, padding = 0): Rect {
	const availW = Math.max(0, container.w - padding * 2);
	const availH = Math.max(0, container.h - padding * 2);
	if (!media || media.w <= 0 || media.h <= 0) {
		return { x: padding, y: padding, w: availW, h: availH };
	}
	const scale = Math.min(availW / media.w, availH / media.h);
	const w = media.w * scale;
	const h = media.h * scale;
	return { x: (container.w - w) / 2, y: (container.h - h) / 2, w, h };
}

export function pointFromClient(clientX: number, clientY: number, fit: Rect, origin: Point): Point {
	if (fit.w <= 0 || fit.h <= 0) return { x: 0, y: 0 };
	return {
		x: round3(clamp01((clientX - origin.x - fit.x) / fit.w)),
		y: round3(clamp01((clientY - origin.y - fit.y) / fit.h))
	};
}

export function pointPin(p: Point): NotePin {
	return { kind: 'point', x: round3(clamp01(p.x)), y: round3(clamp01(p.y)) };
}

export function boxFromPoints(a: Point, b: Point): NotePin {
	const x1 = clamp01(Math.min(a.x, b.x));
	const y1 = clamp01(Math.min(a.y, b.y));
	const x2 = clamp01(Math.max(a.x, b.x));
	const y2 = clamp01(Math.max(a.y, b.y));
	return normalizeBox({ kind: 'box', x: x1, y: y1, w: x2 - x1, h: y2 - y1 });
}

export function normalizeBox(pin: NotePin): NotePin {
	const w = Math.min(1, Math.max(MIN_BOX, pin.w ?? MIN_BOX));
	const h = Math.min(1, Math.max(MIN_BOX, pin.h ?? MIN_BOX));
	const x = Math.min(1 - w, clamp01(pin.x));
	const y = Math.min(1 - h, clamp01(pin.y));
	return { kind: 'box', x: round3(x), y: round3(y), w: round3(w), h: round3(h) };
}

export function resizeBox(pin: NotePin, handle: BoxHandle, to: Point): NotePin {
	const w = pin.w ?? MIN_BOX;
	const h = pin.h ?? MIN_BOX;
	let left = pin.x;
	let top = pin.y;
	let right = pin.x + w;
	let bottom = pin.y + h;
	const tx = clamp01(to.x);
	const ty = clamp01(to.y);
	if (handle.includes('w')) left = Math.min(tx, right - MIN_BOX);
	if (handle.includes('e')) right = Math.max(tx, left + MIN_BOX);
	if (handle.includes('n')) top = Math.min(ty, bottom - MIN_BOX);
	if (handle.includes('s')) bottom = Math.max(ty, top + MIN_BOX);
	return normalizeBox({ kind: 'box', x: left, y: top, w: right - left, h: bottom - top });
}

export function moveBox(pin: NotePin, dx: number, dy: number): NotePin {
	return normalizeBox({ ...pin, x: pin.x + dx, y: pin.y + dy });
}

export function pinRect(pin: NotePin, fit: Rect): Rect {
	if (pin.kind === 'box') {
		return { x: fit.x + pin.x * fit.w, y: fit.y + pin.y * fit.h, w: (pin.w ?? 0) * fit.w, h: (pin.h ?? 0) * fit.h };
	}
	return { x: fit.x + pin.x * fit.w, y: fit.y + pin.y * fit.h, w: 0, h: 0 };
}

export function markerAnchor(pin: NotePin, fit: Rect): Point {
	const r = pinRect(pin, fit);
	return { x: r.x, y: r.y };
}

export function isValidPin(pin: NotePin | null | undefined): pin is NotePin {
	if (!pin) return false;
	const inRange = (v: number) => Number.isFinite(v) && v >= 0 && v <= 1;
	if (!inRange(pin.x) || !inRange(pin.y)) return false;
	if (pin.kind === 'point') return true;
	if (!pin.w || !pin.h || pin.w <= 0 || pin.h <= 0) return false;
	return pin.x + pin.w <= 1.0001 && pin.y + pin.h <= 1.0001;
}

function f2(value: number): string {
	return value.toFixed(2);
}

export function describePin(pin: NotePin | null | undefined): string {
	if (!pin) return 'No pin';
	if (pin.kind === 'point') return `Point · x ${f2(pin.x)} y ${f2(pin.y)}`;
	return `Box · x ${f2(pin.x)} y ${f2(pin.y)} · ${f2(pin.w ?? 0)} × ${f2(pin.h ?? 0)}`;
}

export interface CropStyle {
	width: number;
	height: number;
	left: number;
	top: number;
}

export function cropStyle(pin: NotePin, size = 56, aspect = 1): CropStyle {
	const ratio = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
	const w = pin.kind === 'box' ? Math.max(pin.w ?? 0, MIN_BOX) : 0.2;
	const h = pin.kind === 'box' ? Math.max(pin.h ?? 0, MIN_BOX) : 0.2;
	const cx = pin.kind === 'box' ? pin.x + w / 2 : pin.x;
	const cy = pin.kind === 'box' ? pin.y + h / 2 : pin.y;
	const unit = size / Math.max(w * ratio, h);
	const width = ratio * unit;
	const height = unit;
	return { width, height, left: size / 2 - cx * width, top: size / 2 - cy * height };
}
