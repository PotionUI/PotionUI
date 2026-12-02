import type { Block, BlockStatus, Clip, Frame, Revision, Storyline } from './types.ts';
import { formatDuration, frameLetter } from './format.ts';

export const STATUS_ORDER: BlockStatus[] = ['draft', 'changes_requested', 'approved', 'in_clip', 'clip_ready'];

export const STATUS_LABEL: Record<BlockStatus, string> = {
	draft: 'Draft',
	changes_requested: 'Changes requested',
	approved: 'Approved',
	in_clip: 'In clip',
	clip_ready: 'Clip ready'
};

export const STATUS_SHORT: Record<BlockStatus, string> = {
	draft: 'Draft',
	changes_requested: 'Changes',
	approved: 'Approved',
	in_clip: 'In clip',
	clip_ready: 'Clip ready'
};

export type BlockFilter = 'all' | BlockStatus;

export function sortedBlocks(blocks: Block[]): Block[] {
	return [...blocks].sort((a, b) => a.position - b.position);
}

export function statusCounts(blocks: Block[]): Record<BlockStatus, number> {
	const out: Record<BlockStatus, number> = { draft: 0, changes_requested: 0, approved: 0, in_clip: 0, clip_ready: 0 };
	for (const block of blocks) out[block.status] += 1;
	return out;
}

export function filterBlocks(blocks: Block[], filter: BlockFilter): Block[] {
	if (filter === 'all') return blocks;
	return blocks.filter((block) => block.status === filter);
}

export function blockNumber(block: Block, blocks: Block[]): string {
	const index = sortedBlocks(blocks).findIndex((b) => b.id === block.id);
	return String(index + 1).padStart(2, '0');
}

export function frameTag(frame: Frame, index: number, frames: Frame[]): string {
	if (frame.label) return frame.label.toUpperCase();
	if (frame.role === 'first') return 'FIRST';
	if (frame.role === 'last') return 'LAST';
	if (frame.role === 'reference') return 'REF';
	return frameLetter(index);
}

export function frameRevision(frame: Frame): Revision | null {
	if (!frame.current_revision_id) return null;
	return frame.revisions.find((r) => r.id === frame.current_revision_id) ?? null;
}

export function frameVersion(frame: Frame): number {
	return frameRevision(frame)?.number ?? 0;
}

export function pendingRevision(frame: Frame): Revision | null {
	return frame.revisions.find((r) => r.state === 'pending' && r.candidate_state !== 'dismissed') ?? null;
}

export function pendingCandidates(frame: Frame): Revision[] {
	return frame.revisions.filter((r) => r.candidate_group && r.candidate_state === 'pending');
}

export function blockPendingCandidates(block: Block): number {
	return block.frames.reduce((n, f) => n + (pendingCandidates(f).length ? 1 : 0), 0);
}

export function blockCover(block: Block): Revision | null {
	const order: Frame[] = [
		...block.frames.filter((f) => f.role === 'main'),
		...block.frames.filter((f) => f.role === 'first'),
		...block.frames.filter((f) => f.role !== 'main' && f.role !== 'first')
	];
	for (const frame of order) {
		const rev = frameRevision(frame);
		if (rev && rev.state === 'ready' && (rev.thumbnail_url || rev.url)) return rev;
	}
	return null;
}

export interface GroupCheck {
	ok: boolean;
	reason: string | null;
	allApproved: boolean;
	count: number;
	durationMs: number;
	range: string;
}

export function selectionRange(blocks: Block[], ids: string[]): string {
	const ordered = sortedBlocks(blocks);
	const idx = ordered.map((b, i) => (ids.includes(b.id) ? i + 1 : 0)).filter(Boolean);
	if (!idx.length) return '';
	const pad = (n: number) => String(n).padStart(2, '0');
	return idx.length === 1 || idx[0] === idx[idx.length - 1] ? pad(idx[0]) : `${pad(idx[0])}–${pad(idx[idx.length - 1])}`;
}

export function isContiguous(blocks: Block[], ids: string[]): boolean {
	if (!ids.length) return false;
	const ordered = sortedBlocks(blocks);
	const positions = ordered.map((b, i) => (ids.includes(b.id) ? i : -1)).filter((i) => i >= 0);
	if (positions.length !== new Set(ids).size) return false;
	return positions.every((p, i) => i === 0 || p === positions[i - 1] + 1);
}

export function checkGroup(blocks: Block[], clips: Clip[], ids: string[]): GroupCheck {
	const chosen = blocks.filter((b) => ids.includes(b.id));
	const durationMs = chosen.reduce((sum, b) => sum + b.duration_ms, 0);
	const base = {
		allApproved: chosen.length > 0 && chosen.every((b) => b.approved_at !== null),
		count: chosen.length,
		durationMs,
		range: selectionRange(blocks, ids)
	};
	if (!chosen.length) return { ...base, ok: false, reason: 'Select blocks to group' };
	if (chosen.some((b) => b.clip_id)) return { ...base, ok: false, reason: 'A selected block is already in a clip' };
	const taken = new Set(clips.flatMap((c) => c.block_ids));
	if (chosen.some((b) => taken.has(b.id))) return { ...base, ok: false, reason: 'A selected block is already in a clip' };
	if (!isContiguous(blocks, ids)) return { ...base, ok: false, reason: 'Blocks in a clip must be next to each other' };
	return { ...base, ok: true, reason: null };
}

export function toggleSelection(selected: string[], id: string): string[] {
	return selected.includes(id) ? selected.filter((s) => s !== id) : [...selected, id];
}

export function rangeSelection(blocks: Block[], anchorId: string, targetId: string): string[] {
	const ordered = sortedBlocks(blocks);
	const a = ordered.findIndex((b) => b.id === anchorId);
	const b = ordered.findIndex((x) => x.id === targetId);
	if (a < 0 || b < 0) return [targetId];
	const [from, to] = a <= b ? [a, b] : [b, a];
	return ordered.slice(from, to + 1).map((x) => x.id);
}

export interface ClipSpan {
	clip: Clip;
	first: number;
	last: number;
	number: number;
	blockCount: number;
}

export function clipSpans(blocks: Block[], clips: Clip[]): ClipSpan[] {
	const ordered = sortedBlocks(blocks);
	const spans: ClipSpan[] = [];
	for (const clip of clips) {
		const idx = ordered.map((b, i) => (clip.block_ids.includes(b.id) ? i : -1)).filter((i) => i >= 0);
		if (!idx.length) continue;
		spans.push({ clip, first: idx[0], last: idx[idx.length - 1], number: 0, blockCount: idx.length });
	}
	spans.sort((a, b) => a.first - b.first);
	spans.forEach((s, i) => (s.number = i + 1));
	return spans;
}

export function clipRangeLabel(span: ClipSpan): string {
	const pad = (n: number) => String(n + 1).padStart(2, '0');
	return span.first === span.last ? pad(span.first) : `${pad(span.first)}–${pad(span.last)}`;
}

export function storylineDuration(blocks: Block[]): number {
	return blocks.reduce((sum, b) => sum + b.duration_ms, 0);
}

export function headerLine(storyline: Storyline): string {
	return `${storyline.blocks.length} blocks · ${formatDuration(storylineDuration(storyline.blocks))}`;
}

export function pendingGeneration(storyline: Storyline): { generationId: string; label: string } | null {
	for (const block of sortedBlocks(storyline.blocks)) {
		for (let i = 0; i < block.frames.length; i++) {
			const frame = block.frames[i];
			const rev = frame.revisions.find((r) => r.state === 'pending' && r.generation_id);
			if (rev?.generation_id) {
				return {
					generationId: rev.generation_id,
					label: `${blockNumber(block, storyline.blocks)}·${frameTag(frame, i, block.frames)}`
				};
			}
		}
	}
	for (const clip of storyline.clips) {
		const rev = clip.revisions.find((r) => r.state === 'pending' && r.generation_id);
		if (rev?.generation_id) return { generationId: rev.generation_id, label: clip.title };
	}
	return null;
}

export function pendingRevisionIds(storyline: Storyline): string[] {
	const out: string[] = [];
	for (const block of storyline.blocks)
		for (const frame of block.frames)
			for (const rev of frame.revisions) if (rev.state === 'pending' && rev.generation_id) out.push(rev.generation_id);
	for (const clip of storyline.clips)
		for (const rev of clip.revisions) if (rev.state === 'pending' && rev.generation_id) out.push(rev.generation_id);
	return Array.from(new Set(out));
}

export function blockDurationBounds(): { min: number; max: number; step: number } {
	return { min: 500, max: 60000, step: 500 };
}

export function stepDuration(current: number, direction: 1 | -1): number {
	const { min, max, step } = blockDurationBounds();
	return Math.min(max, Math.max(min, current + direction * step));
}

export const frameRoleOrder = ['main', 'angle', 'first', 'last', 'reference'] as const;

export function rolesForAdd(mode: 'angles' | 'first_last' | 'reference', count: number): ('angle' | 'first' | 'last' | 'reference')[] {
	if (mode === 'reference') return Array.from({ length: count }, () => 'reference' as const);
	if (mode === 'first_last') return Array.from({ length: count }, (_, i) => (i === 0 ? 'first' : i === 1 ? 'last' : 'angle')) as ('first' | 'last' | 'angle')[];
	return Array.from({ length: count }, () => 'angle' as const);
}

export function nextFrameLetters(existingCount: number, count: number): string[] {
	return Array.from({ length: count }, (_, i) => frameLetter(existingCount + i));
}

export interface PickedItem {
	key?: string;
	origin?: { kind: string; generationId?: string; fileId?: string; itemId?: string } | null;
}

export function sourceOf(item: PickedItem): { output_id: string } | { library_item_id: string } | null {
	const origin = item?.origin;
	if (!origin) return null;
	if (origin.kind === 'library' && origin.itemId) return { library_item_id: String(origin.itemId) };
	if (origin.kind === 'history' && origin.fileId) return { output_id: String(origin.fileId) };
	return null;
}

export function aspectRatioOf(storyline: { aspect: string; width: number | null; height: number | null }): number {
	if (storyline.width && storyline.height) return storyline.width / storyline.height;
	const [w, h] = storyline.aspect.split(':').map(Number);
	return w > 0 && h > 0 ? w / h : 9 / 16;
}

export function defaultClipTitle(clips: Clip[]): string {
	return `Clip ${clips.length + 1}`;
}

export function moveBlock(ids: string[], id: string, targetId: string, side: 'before' | 'after'): string[] {
	if (id === targetId) return ids;
	const without = ids.filter((x) => x !== id);
	const at = without.indexOf(targetId);
	if (at < 0) return ids;
	without.splice(side === 'before' ? at : at + 1, 0, id);
	return without;
}

export function shiftBlock(ids: string[], id: string, direction: -1 | 1): string[] {
	const at = ids.indexOf(id);
	const to = at + direction;
	if (at < 0 || to < 0 || to >= ids.length) return ids;
	const next = [...ids];
	[next[at], next[to]] = [next[to], next[at]];
	return next;
}

export function dayBucket(iso: string, now: number = Date.now()): string {
	const then = new Date(iso);
	if (Number.isNaN(then.getTime())) return '';
	const start = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
	const days = Math.round((start(new Date(now)) - start(then)) / 86400000);
	if (days <= 0) return 'Today';
	if (days === 1) return 'Yesterday';
	return then.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

export function thumbOf(item: { origin?: { kind: string; fileId?: string } | null; item?: any; file?: any }): string | null {
	const origin = item?.origin;
	if (origin?.kind === 'history' && origin.fileId) return `/api/media/files/${origin.fileId}?size=medium`;
	return item?.item?.thumbnail_url ?? item?.item?.url ?? null;
}

export function minimapSegments(count: number, from: number, to: number): { before: number[]; inside: number[]; after: number[] } {
	const all = Array.from({ length: count }, (_, i) => i);
	return {
		before: all.filter((i) => i < from),
		inside: all.filter((i) => i >= from && i <= to),
		after: all.filter((i) => i > to)
	};
}

export function normalizeProgress(value: unknown): number | null {
	if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return null;
	return Math.min(1, value > 1 ? value / 100 : value);
}

export const FILTER_CHIPS: { id: BlockFilter; label: string }[] = [
	{ id: 'all', label: 'All' },
	{ id: 'draft', label: 'Draft' },
	{ id: 'changes_requested', label: 'Changes requested' },
	{ id: 'approved', label: 'Approved' },
	{ id: 'in_clip', label: 'In clip' },
	{ id: 'clip_ready', label: 'Clip ready' }
];
