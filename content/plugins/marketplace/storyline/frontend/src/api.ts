import type {
	Activity,
	Block,
	Clip,
	Comment,
	Feedback,
	Frame,
	FrameRole,
	MediaSource,
	Pin,
	Revision,
	Storyline,
	StorylineSummary
} from './types.ts';

export interface HostApi {
	request(method: string, path: string, data?: unknown): Promise<any>;
	getToken?(): string | null;
}

export const API_PREFIX = '/api/plugins/storyline';

let host: HostApi | null = null;

export function bindApi(next: HostApi | null): void {
	host = next;
}

function call<T>(method: string, path: string, data?: unknown): Promise<T> {
	if (!host) return Promise.reject(new Error('Storyline api is not bound'));
	return host.request(method, path, data) as Promise<T>;
}

export function errorMessage(error: unknown, fallback = 'Something went wrong'): string {
	const e = error as { message?: string; detail?: unknown } | null;
	if (typeof e?.detail === 'string') return e.detail;
	const detail = e?.detail as { message?: string } | undefined;
	if (detail && typeof detail.message === 'string') return detail.message;
	return typeof e?.message === 'string' && e.message ? e.message : fallback;
}

export function cropUrl(commentId: string): string {
	return `${API_PREFIX}/comments/${commentId}/crop`;
}

export async function listStorylines(): Promise<StorylineSummary[]> {
	const out = await call<{ storylines: StorylineSummary[] }>('GET', '/storylines');
	return out?.storylines ?? [];
}
export const createStoryline = (body: { title: string; brief?: string; aspect?: string }) =>
	call<Storyline>('POST', '/storylines', body);
export const getStoryline = (id: string) => call<Storyline>('GET', `/storylines/${id}`);
export const updateStoryline = (id: string, body: { title?: string; brief?: string; aspect?: string }) =>
	call<Storyline>('PATCH', `/storylines/${id}`, body);
export const deleteStoryline = (id: string) => call<void>('DELETE', `/storylines/${id}`);

export const createBlock = (
	storylineId: string,
	body: { title: string; intent?: string; duration_ms?: number; position?: number }
) => call<Block>('POST', `/storylines/${storylineId}/blocks`, body);
export const updateBlock = (id: string, body: { title?: string; intent?: string; duration_ms?: number }) =>
	call<Block>('PATCH', `/blocks/${id}`, body);
export const deleteBlock = (id: string) => call<void>('DELETE', `/blocks/${id}`);
export const reorderBlocks = (storylineId: string, blockIds: string[]) =>
	call<void>('POST', `/storylines/${storylineId}/blocks/reorder`, { block_ids: blockIds });
export const approveBlock = (id: string) => call<Block>('POST', `/blocks/${id}/approve`);
export const unapproveBlock = (id: string) => call<Block>('POST', `/blocks/${id}/unapprove`);

export const addFrame = (blockId: string, body: { role: FrameRole; label?: string; source: MediaSource }) =>
	call<Frame>('POST', `/blocks/${blockId}/frames`, body);
export const updateFrame = (id: string, body: { role?: FrameRole; label?: string; position?: number }) =>
	call<Frame>('PATCH', `/frames/${id}`, body);
export const deleteFrame = (id: string) => call<void>('DELETE', `/frames/${id}`);
export const addFrameRevision = (
	id: string,
	body: { source: MediaSource; message?: string; addresses?: string[] }
) => call<Revision>('POST', `/frames/${id}/revisions`, body);
export const setFrameCurrent = (id: string, revisionId: string) =>
	call<Frame>('POST', `/frames/${id}/current`, { revision_id: revisionId });
export const addFrameCandidates = (id: string, body: { sources: MediaSource[]; message?: string }) =>
	call<Revision[]>('POST', `/frames/${id}/candidates`, body);
export const rejectCandidates = (id: string, body: { candidate_group?: string; reason?: string } = {}) =>
	call<Frame>('POST', `/frames/${id}/candidates/reject`, body);
export const pickCandidate = (id: string, revisionId: string) =>
	call<Frame>('POST', `/frames/${id}/candidates/pick`, { revision_id: revisionId });

export const createClip = (storylineId: string, body: { block_ids: string[]; title?: string }) =>
	call<Clip>('POST', `/storylines/${storylineId}/clips`, body);
export const updateClip = (id: string, body: { block_ids?: string[]; title?: string }) =>
	call<Clip>('PATCH', `/clips/${id}`, body);
export const deleteClip = (id: string) => call<void>('DELETE', `/clips/${id}`);
export const addClipRevision = (
	id: string,
	body: { source: MediaSource; message?: string; addresses?: string[] }
) => call<Revision>('POST', `/clips/${id}/revisions`, body);
export const setClipCurrent = (id: string, revisionId: string) =>
	call<Clip>('POST', `/clips/${id}/current`, { revision_id: revisionId });
export const approveClip = (id: string) => call<Clip>('POST', `/clips/${id}/approve`);
export const unapproveClip = (id: string) => call<Clip>('POST', `/clips/${id}/unapprove`);

export interface CommentInput {
	subject_kind: 'block' | 'frame' | 'clip';
	subject_id: string;
	revision_id?: string | null;
	parent_id?: string | null;
	pin?: Pin | null;
	time_start_ms?: number | null;
	time_end_ms?: number | null;
	text: string;
}
export const addComment = (storylineId: string, body: CommentInput) =>
	call<Comment>('POST', `/storylines/${storylineId}/comments`, body);
export const updateComment = (id: string, text: string) => call<Comment>('PATCH', `/comments/${id}`, { text });
export const deleteComment = (id: string) => call<void>('DELETE', `/comments/${id}`);
export const resolveComment = (id: string) => call<Comment>('POST', `/comments/${id}/resolve`);
export const reopenComment = (id: string) => call<Comment>('POST', `/comments/${id}/reopen`);

export async function listActivity(
	storylineId: string,
	params: { limit?: number; before?: string } = {}
): Promise<Activity[]> {
	const query = new URLSearchParams();
	if (params.limit) query.set('limit', String(params.limit));
	if (params.before) query.set('before', params.before);
	const suffix = query.size ? `?${query}` : '';
	const out = await call<{ items: Activity[] }>('GET', `/storylines/${storylineId}/activity${suffix}`);
	return out?.items ?? [];
}
export const getFeedback = (storylineId: string) => call<Feedback>('GET', `/storylines/${storylineId}/feedback`);
