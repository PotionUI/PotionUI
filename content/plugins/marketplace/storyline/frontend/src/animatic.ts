import type { Block, Clip, Storyline } from './types.ts';
import { blockCover, frameRevision, sortedBlocks } from './board.ts';

export type AnimaticMode = 'clips' | 'stills';

export interface Segment {
	id: string;
	kind: 'clip' | 'still';
	blockIds: string[];
	clipId: string | null;
	title: string;
	start: number;
	duration: number;
	videoUrl: string | null;
	imageUrl: string | null;
	pending: boolean;
}

function stillOf(block: Block): string | null {
	const cover = blockCover(block);
	return cover ? (cover.url ?? cover.thumbnail_url) : null;
}

export function readyVideoUrl(clip: Clip): string | null {
	if (!clip.current_revision_id) return null;
	const rev = clip.revisions.find((r) => r.id === clip.current_revision_id);
	return rev && rev.state === 'ready' && rev.media_type === 'video' ? rev.url : null;
}

export function clipPending(clip: Clip): boolean {
	return clip.status === 'generating' || clip.revisions.some((r) => r.state === 'pending');
}

export function buildTimeline(storyline: Pick<Storyline, 'blocks' | 'clips'>, mode: AnimaticMode): Segment[] {
	const blocks = sortedBlocks(storyline.blocks);
	const clipByBlock = new Map<string, Clip>();
	for (const clip of storyline.clips) for (const id of clip.block_ids) clipByBlock.set(id, clip);
	const segments: Segment[] = [];
	let cursor = 0;
	let i = 0;
	while (i < blocks.length) {
		const block = blocks[i];
		const clip = clipByBlock.get(block.id);
		const video = clip && mode === 'clips' ? readyVideoUrl(clip) : null;
		if (clip && video) {
			const members: Block[] = [];
			while (i < blocks.length && clipByBlock.get(blocks[i].id)?.id === clip.id) {
				members.push(blocks[i]);
				i++;
			}
			const duration = members.reduce((sum, b) => sum + b.duration_ms, 0);
			segments.push({
				id: `clip:${clip.id}`,
				kind: 'clip',
				blockIds: members.map((m) => m.id),
				clipId: clip.id,
				title: clip.title,
				start: cursor,
				duration,
				videoUrl: video,
				imageUrl: stillOf(members[0]),
				pending: false
			});
			cursor += duration;
			continue;
		}
		segments.push({
			id: `block:${block.id}`,
			kind: 'still',
			blockIds: [block.id],
			clipId: clip?.id ?? null,
			title: block.title,
			start: cursor,
			duration: block.duration_ms,
			videoUrl: null,
			imageUrl: stillOf(block),
			pending: clip ? clipPending(clip) : false
		});
		cursor += block.duration_ms;
		i++;
	}
	return segments;
}

export function totalDuration(segments: Segment[]): number {
	const last = segments[segments.length - 1];
	return last ? last.start + last.duration : 0;
}

export function locate(segments: Segment[], time: number): { index: number; offset: number } {
	if (!segments.length) return { index: -1, offset: 0 };
	const total = totalDuration(segments);
	const t = Math.min(Math.max(time, 0), Math.max(total - 1, 0));
	for (let i = 0; i < segments.length; i++) {
		const seg = segments[i];
		if (t < seg.start + seg.duration) return { index: i, offset: t - seg.start };
	}
	const last = segments.length - 1;
	return { index: last, offset: segments[last].duration };
}

export function stepSegment(segments: Segment[], time: number, direction: 1 | -1): number {
	const { index, offset } = locate(segments, time);
	if (index < 0) return 0;
	if (direction === 1) return index + 1 < segments.length ? segments[index + 1].start : totalDuration(segments);
	if (offset > 1000) return segments[index].start;
	return index > 0 ? segments[index - 1].start : 0;
}

export function blockIndexAt(blocks: Block[], segment: Segment, offset: number): number {
	const ordered = sortedBlocks(blocks);
	let acc = 0;
	for (const id of segment.blockIds) {
		const block = ordered.find((b) => b.id === id);
		if (!block) continue;
		if (offset < acc + block.duration_ms) return ordered.indexOf(block);
		acc += block.duration_ms;
	}
	const lastId = segment.blockIds[segment.blockIds.length - 1];
	return ordered.findIndex((b) => b.id === lastId);
}

export function clampDuration(ms: number, min = 500, max = 60000): number {
	return Math.min(max, Math.max(min, Math.round(ms / 100) * 100));
}

export function dragDuration(startDuration: number, deltaPx: number, pxPerMs: number): number {
	if (pxPerMs <= 0) return startDuration;
	return clampDuration(startDuration + deltaPx / pxPerMs);
}

export function playheadPercent(segments: Segment[], time: number): number {
	const total = totalDuration(segments);
	return total > 0 ? Math.min(100, Math.max(0, (time / total) * 100)) : 0;
}

export function firstFrameUrl(block: Block): string | null {
	for (const frame of block.frames) {
		const rev = frameRevision(frame);
		if (rev?.url) return rev.url;
	}
	return null;
}
