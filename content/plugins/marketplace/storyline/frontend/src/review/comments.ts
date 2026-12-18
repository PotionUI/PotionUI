import type { Block, Clip, Comment, Frame, Revision, Storyline } from '../types.ts';
import { frameLetter } from '../format.ts';

export type CompareMode = 'side' | 'swipe';
export type CommentFilter = 'all' | 'to_check' | 'open' | 'resolved';
export interface PanelTime {
	start: number;
	end: number | null;
}
export type Scope = { kind: 'block' | 'clip'; id: string };

export interface CommentCounts {
	all: number;
	open: number;
	to_check: number;
	resolved: number;
}

export interface CommentGroup {
	key: string;
	kind: 'frame' | 'block' | 'clip';
	frame: Frame | null;
	comments: Comment[];
	label?: string;
	blockId?: string;
	clipId?: string;
}

export function allComments(storyline: Storyline): Comment[] {
	return [...storyline.comments];
}

export function groupAll(storyline: Storyline, comments: Comment[]): CommentGroup[] {
	const groups = new Map<string, CommentGroup>();
	const add = (key: string, init: Omit<CommentGroup, 'key' | 'comments'>, comment: Comment) => {
		let group = groups.get(key);
		if (!group) {
			group = { key, comments: [], ...init };
			groups.set(key, group);
		}
		group.comments.push(comment);
	};
	for (const comment of comments) {
		if (comment.subject_kind === 'clip') {
			const index = storyline.clips.findIndex((c) => c.id === comment.subject_id);
			const clip = storyline.clips[index];
			add(`clip:${comment.subject_id}`, { kind: 'clip', frame: null, clipId: comment.subject_id, label: `C${index + 1} · ${clip?.title ?? 'Clip'}` }, comment);
			continue;
		}
		const index = storyline.blocks.findIndex((b) =>
			comment.subject_kind === 'block' ? b.id === comment.subject_id : b.frames.some((f) => f.id === comment.subject_id)
		);
		const block = storyline.blocks[index];
		add(`block:${block?.id ?? 'none'}`, { kind: 'block', frame: null, blockId: block?.id, label: `${String(index + 1).padStart(2, '0')} · ${block?.title ?? 'Block'}` }, comment);
	}
	return [...groups.values()].sort((a, b) => a.comments[0].number - b.comments[0].number).sort((a, b) => (a.kind === b.kind ? 0 : a.kind === 'block' ? -1 : 1));
}

export function commentCounts(comments: Comment[]): CommentCounts {
	let open = 0;
	let toCheck = 0;
	let resolved = 0;
	for (const comment of comments) {
		if (comment.status === 'resolved') resolved++;
		else open++;
		if (comment.status === 'addressed') toCheck++;
	}
	return { all: comments.length, open, to_check: toCheck, resolved };
}

export function matchesFilter(comment: Comment, filter: CommentFilter): boolean {
	if (filter === 'to_check') return comment.status === 'addressed';
	if (filter === 'open') return comment.status !== 'resolved';
	if (filter === 'resolved') return comment.status === 'resolved';
	return true;
}

export function filterComments(comments: Comment[], filter: CommentFilter): Comment[] {
	return comments.filter((comment) => matchesFilter(comment, filter));
}

export function defaultFilter(counts: CommentCounts): CommentFilter {
	return counts.to_check > 0 ? 'to_check' : 'all';
}

export function byNumber(comments: Comment[]): Comment[] {
	return [...comments].sort((a, b) => a.number - b.number);
}

export function scopeComments(storyline: Storyline, scope: Scope): Comment[] {
	if (scope.kind === 'clip') {
		return byNumber(storyline.comments.filter((c) => c.subject_kind === 'clip' && c.subject_id === scope.id));
	}
	const block = storyline.blocks.find((b) => b.id === scope.id);
	if (!block) return [];
	const frameIds = new Set(block.frames.map((f) => f.id));
	return byNumber(
		storyline.comments.filter(
			(c) =>
				(c.subject_kind === 'block' && c.subject_id === block.id) ||
				(c.subject_kind === 'frame' && frameIds.has(c.subject_id))
		)
	);
}

export function groupComments(comments: Comment[], block: Block | null): CommentGroup[] {
	const groups = new Map<string, CommentGroup>();
	for (const comment of byNumber(comments)) {
		let key = 'scope';
		let kind: CommentGroup['kind'] = comment.subject_kind;
		let frame: Frame | null = null;
		if (comment.subject_kind === 'frame') {
			key = `frame:${comment.subject_id}`;
			frame = block?.frames.find((f) => f.id === comment.subject_id) ?? null;
		} else if (comment.subject_kind === 'block') {
			key = 'block';
		} else {
			key = 'clip';
		}
		let group = groups.get(key);
		if (!group) {
			group = { key, kind, frame, comments: [] };
			groups.set(key, group);
		}
		group.comments.push(comment);
	}
	return [...groups.values()];
}

export function splitResolved(comments: Comment[]): { active: Comment[]; resolved: Comment[] } {
	const active: Comment[] = [];
	const resolved: Comment[] = [];
	for (const comment of comments) (comment.status === 'resolved' ? resolved : active).push(comment);
	return { active, resolved };
}

export function frameTitle(frame: Frame, index: number): string {
	const letter = frameLetter(index);
	const name = frame.label.trim() || roleName(frame.role);
	return `${letter} · ${name}`;
}

export function roleName(role: Frame['role']): string {
	return { main: 'Main', angle: 'Angle', first: 'First', last: 'Last', reference: 'Reference' }[role] ?? role;
}

export function viewedRevision(frame: Frame, selectedId: string | null): Revision | null {
	const wanted = selectedId ?? frame.current_revision_id;
	return frame.revisions.find((r) => r.id === wanted) ?? frame.revisions.find((r) => r.id === frame.current_revision_id) ?? null;
}

export function visibleRevisions(frame: Frame): Revision[] {
	return frame.revisions.filter((r) => r.candidate_group === null || r.candidate_state === 'picked' || r.candidate_state === 'rejected').sort((a, b) => a.number - b.number);
}

export interface ShownPins {
	real: Comment[];
	ghosts: Comment[];
	ghostLabel: string;
}

export function shownPins(comments: Comment[], frameId: string, viewed: Revision | null): ShownPins {
	const real: Comment[] = [];
	const ghosts: Comment[] = [];
	if (!viewed) return { real, ghosts, ghostLabel: '' };
	for (const comment of comments) {
		if (comment.subject_kind !== 'frame' || comment.subject_id !== frameId || !comment.pin) continue;
		if (comment.revision_id === null || comment.revision_id === viewed.id) {
			real.push(comment);
			continue;
		}
		if (comment.status !== 'resolved' && (comment.revision_number ?? 0) < viewed.number) ghosts.push(comment);
	}
	const numbers = [...new Set(ghosts.map((c) => c.revision_number ?? 0))].sort((a, b) => a - b);
	const ghostLabel = numbers.length === 1 ? `v${numbers[0]} pins` : numbers.length > 1 ? 'Earlier pins' : '';
	return { real, ghosts, ghostLabel };
}

export function ghostSource(comment: Comment): string {
	return comment.revision_number ? `from v${comment.revision_number}` : 'earlier';
}

export function shownRevision(frame: Frame): Revision | null {
	if (!frame.current_revision_id) return null;
	return frame.revisions.find((r) => r.id === frame.current_revision_id) ?? null;
}

export function pendingCandidateSets(frame: Frame): Revision[][] {
	const sets = new Map<string, Revision[]>();
	for (const revision of frame.revisions) {
		if (revision.candidate_group === null || revision.candidate_state !== 'pending') continue;
		const list = sets.get(revision.candidate_group) ?? [];
		list.push(revision);
		sets.set(revision.candidate_group, list);
	}
	const newest = (set: Revision[]) => Math.max(...set.map((r) => Date.parse(r.created_at) || 0));
	const top = (set: Revision[]) => Math.max(...set.map((r) => r.number));
	return [...sets.values()]
		.map((set) => set.sort((a, b) => a.number - b.number))
		.sort((a, b) => newest(b) - newest(a) || top(b) - top(a));
}

export function activeSet(sets: Revision[][], group: string | null): Revision[] {
	return sets.find((set) => set[0]?.candidate_group === group) ?? sets[0] ?? [];
}

export function stepIndex(length: number, index: number, by: number): number {
	if (length <= 0 || index < 0) return -1;
	return Math.min(length - 1, Math.max(0, index + by));
}

export function candidateAspect(candidates: Revision[]): string {
	const known = candidates.find((c) => c.width && c.height);
	return known ? `${known.width}/${known.height}` : '9/16';
}

export function canMakeCurrent(revision: Revision): boolean {
	return revision.state === 'ready' && !['pending', 'dismissed', 'rejected'].includes(revision.candidate_state ?? '');
}

export function pendingCandidateGroup(frame: Frame): Revision[] {
	return pendingCandidateSets(frame)[0] ?? [];
}

export function revisionAddressedBy(comment: Comment, revisions: Revision[]): { before: Revision | null; after: Revision | null } {
	return {
		before: revisions.find((r) => r.id === comment.revision_id) ?? null,
		after: revisions.find((r) => r.id === comment.addressed_revision_id) ?? null
	};
}

export function latestAgentPost(revisions: Revision[], comments: Comment[]): Revision | null {
	const addressedIds = new Set(comments.filter((c) => c.status === 'addressed').map((c) => c.addressed_revision_id));
	const posted = revisions.filter((r) => addressedIds.has(r.id) && r.created_by.kind === 'agent');
	if (posted.length === 0) return null;
	return posted.reduce((a, b) => (b.number > a.number ? b : a));
}

export function addressedNumbers(revision: Revision, comments: Comment[]): number[] {
	const ids = new Set(revision.addresses);
	return comments.filter((c) => ids.has(c.id)).map((c) => c.number).sort((a, b) => a - b);
}

export function joinNumbers(numbers: number[]): string {
	if (numbers.length <= 1) return numbers.join('');
	return `${numbers.slice(0, -1).join(', ')} and ${numbers[numbers.length - 1]}`;
}

export function nextNumber(comments: Comment[]): number {
	return comments.reduce((max, c) => Math.max(max, c.number), 0) + 1;
}

export function clipOf(storyline: Storyline, clipId: string): Clip | null {
	return storyline.clips.find((c) => c.id === clipId) ?? null;
}

export function blockIndex(storyline: Storyline, blockId: string): number {
	return storyline.blocks.findIndex((b) => b.id === blockId);
}

export function neighbour(ids: string[], currentId: string, step: -1 | 1): string | null {
	const index = ids.indexOf(currentId);
	if (index < 0) return null;
	return ids[index + step] ?? null;
}
