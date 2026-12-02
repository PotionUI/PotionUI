import type { Block, Clip, Comment } from '../types.ts';

export const SNAP_MS = 100;
export const RANGE_MIN_MS = 300;

export function snapMs(ms: number): number {
	return Math.round(ms / SNAP_MS) * SNAP_MS;
}

export function clampMs(ms: number, durationMs: number): number {
	if (!Number.isFinite(ms)) return 0;
	return Math.min(Math.max(0, durationMs), Math.max(0, ms));
}

export function msFromPointer(clientX: number, trackLeft: number, trackWidth: number, durationMs: number): number {
	if (trackWidth <= 0 || durationMs <= 0) return 0;
	const ratio = Math.min(1, Math.max(0, (clientX - trackLeft) / trackWidth));
	return clampMs(snapMs(ratio * durationMs), durationMs);
}

export function ratioOf(ms: number, durationMs: number): number {
	if (durationMs <= 0) return 0;
	return Math.min(1, Math.max(0, ms / durationMs));
}

export interface TimeSpan {
	start: number;
	end: number | null;
}

export function spanFromDrag(a: number, b: number): TimeSpan {
	const start = Math.min(a, b);
	const end = Math.max(a, b);
	if (end - start < RANGE_MIN_MS) return { start, end: null };
	return { start, end };
}

export function isRange(comment: Pick<Comment, 'time_start_ms' | 'time_end_ms'>): boolean {
	return comment.time_start_ms !== null && comment.time_end_ms !== null && comment.time_end_ms > comment.time_start_ms;
}

export function spanOf(comment: Pick<Comment, 'time_start_ms' | 'time_end_ms'>): TimeSpan | null {
	if (comment.time_start_ms === null) return null;
	return { start: comment.time_start_ms, end: isRange(comment) ? comment.time_end_ms : null };
}

export function activeAt(comment: Pick<Comment, 'time_start_ms' | 'time_end_ms'>, ms: number, windowMs = 500): boolean {
	const span = spanOf(comment);
	if (!span) return false;
	if (span.end !== null) return ms >= span.start && ms <= span.end;
	return Math.abs(ms - span.start) <= windowMs;
}

export interface LaneItem {
	id: string;
	start: number;
	end: number;
	lane: number;
}

export function assignLanes(items: { id: string; start: number; end: number | null }[], minWidthMs: number): LaneItem[] {
	const sorted = [...items].sort((a, b) => a.start - b.start);
	const laneEnds: number[] = [];
	const out: LaneItem[] = [];
	for (const item of sorted) {
		const end = Math.max(item.end ?? item.start, item.start + minWidthMs);
		let lane = laneEnds.findIndex((laneEnd) => laneEnd <= item.start);
		if (lane < 0) {
			lane = laneEnds.length;
			laneEnds.push(end);
		} else {
			laneEnds[lane] = end;
		}
		out.push({ id: item.id, start: item.start, end, lane });
	}
	return out;
}

export interface BlockSegment {
	blockId: string;
	title: string;
	number: number;
	startMs: number;
	endMs: number;
}

export function clipSegments(clip: Clip, blocks: Block[]): BlockSegment[] {
	const byId = new Map(blocks.map((b, index) => [b.id, { block: b, number: index + 1 }]));
	const segments: BlockSegment[] = [];
	let cursor = 0;
	for (const id of clip.block_ids) {
		const entry = byId.get(id);
		if (!entry) continue;
		const { block, number } = entry;
		segments.push({ blockId: id, title: block.title, number, startMs: cursor, endMs: cursor + block.duration_ms });
		cursor += block.duration_ms;
	}
	return segments;
}

export function segmentAt(segments: BlockSegment[], ms: number): BlockSegment | null {
	if (segments.length === 0) return null;
	const hit = segments.find((s) => ms >= s.startMs && ms < s.endMs);
	return hit ?? segments[segments.length - 1];
}

export function rulerTicks(durationMs: number, maxTicks = 8): number[] {
	const seconds = durationMs / 1000;
	if (seconds <= 0) return [];
	const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300];
	const step = steps.find((s) => seconds / s <= maxTicks) ?? steps[steps.length - 1];
	const out: number[] = [];
	for (let s = 0; s <= seconds + 1e-6; s += step) out.push(s * 1000);
	return out;
}
