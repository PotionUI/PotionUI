import type { NoteTime } from '$lib/types/notes';

export const STEP_MS = 100;
export const POINT_WINDOW_MS = 300;
export const DEFAULT_FPS = 24;

export function snapMs(ms: number): number {
	if (!Number.isFinite(ms)) return 0;
	return Math.max(0, Math.round(ms / STEP_MS) * STEP_MS);
}

export function clampMs(ms: number, durationMs: number): number {
	const snapped = snapMs(ms);
	if (!Number.isFinite(durationMs) || durationMs <= 0) return snapped;
	return Math.min(snapMs(durationMs), snapped);
}

export function secondsToMs(seconds: number): number {
	return snapMs(seconds * 1000);
}

export function msToSeconds(ms: number): number {
	return Math.round(ms / STEP_MS) / 10;
}

export function formatSeconds(ms: number): string {
	return `${msToSeconds(ms).toFixed(1)}s`;
}

export function formatRange(time: NoteTime | null | undefined): string {
	if (!time) return '';
	if (time.end_ms <= time.start_ms) return formatSeconds(time.start_ms);
	return `${formatSeconds(time.start_ms)}–${formatSeconds(time.end_ms)}`;
}

export function formatClock(ms: number, durationMs?: number): string {
	const base = formatSeconds(ms);
	return durationMs && durationMs > 0 ? `${base} / ${formatSeconds(durationMs)}` : base;
}

export function makeTime(startMs: number, endMs: number, durationMs?: number): NoteTime {
	const a = clampMs(startMs, durationMs ?? 0);
	const b = clampMs(endMs, durationMs ?? 0);
	return { start_ms: Math.min(a, b), end_ms: Math.max(a, b) };
}

export function pointTime(ms: number, durationMs?: number): NoteTime {
	const at = clampMs(ms, durationMs ?? 0);
	return { start_ms: at, end_ms: at };
}

export function isRange(time: NoteTime | null | undefined): boolean {
	return !!time && time.end_ms > time.start_ms;
}

export function containsPlayhead(time: NoteTime | null | undefined, playheadMs: number): boolean {
	if (!time) return true;
	if (isRange(time)) return playheadMs >= time.start_ms && playheadMs <= time.end_ms;
	return Math.abs(playheadMs - time.start_ms) <= POINT_WINDOW_MS;
}

export function msFromPointer(clientX: number, trackLeft: number, trackWidth: number, durationMs: number): number {
	if (trackWidth <= 0 || durationMs <= 0) return 0;
	const ratio = Math.min(1, Math.max(0, (clientX - trackLeft) / trackWidth));
	return snapMs(ratio * durationMs);
}

export function ratioOf(ms: number, durationMs: number): number {
	if (durationMs <= 0) return 0;
	return Math.min(1, Math.max(0, ms / durationMs));
}

export function stepMs(ms: number, direction: -1 | 1, durationMs: number): number {
	return clampMs(ms + direction * STEP_MS, durationMs);
}

export function rulerTicks(durationMs: number, maxTicks = 8): { ms: number; label: string }[] {
	const seconds = Math.max(0, durationMs / 1000);
	if (seconds <= 0) return [];
	const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300];
	const step = steps.find((s) => seconds / s <= maxTicks) ?? steps[steps.length - 1];
	const ticks: { ms: number; label: string }[] = [];
	for (let s = 0; s <= seconds + 1e-6; s += step) ticks.push({ ms: s * 1000, label: `${s}s` });
	return ticks;
}

export function fpsLabel(fps: number | null | undefined): string {
	const value = fps && fps > 0 ? Math.round(fps * 100) / 100 : DEFAULT_FPS;
	return `snaps to ${value} fps · 0.1s`;
}
