export type ActorKind = 'user' | 'agent';
export type FrameRole = 'main' | 'angle' | 'first' | 'last' | 'reference';
export type BlockStatus = 'draft' | 'changes_requested' | 'approved' | 'in_clip' | 'clip_ready';
export type ClipStatus = 'queued' | 'generating' | 'changes_requested' | 'approved' | 'done';
export type CommentStatus = 'open' | 'addressed' | 'resolved';
export type Pin = { kind: 'point' | 'box'; x: number; y: number; w?: number; h?: number };
export type Actor = { kind: ActorKind; label: string };

export interface Revision {
	id: string;
	number: number;
	state: 'pending' | 'ready' | 'failed';
	media_type: 'image' | 'video';
	output_id: string | null;
	library_item_id: string | null;
	generation_id: string | null;
	url: string | null;
	thumbnail_url: string | null;
	width: number | null;
	height: number | null;
	duration_ms: number | null;
	seed: number | null;
	candidate_group: string | null;
	candidate_state: 'pending' | 'picked' | 'dismissed' | 'rejected' | null;
	message: string | null;
	addresses: string[];
	created_by: Actor;
	created_at: string;
}
export interface Frame {
	id: string;
	position: number;
	role: FrameRole;
	label: string;
	current_revision_id: string | null;
	revisions: Revision[];
	open_comments: number;
}
export interface Block {
	id: string;
	position: number;
	title: string;
	intent: string;
	duration_ms: number;
	status: BlockStatus;
	approved_at: string | null;
	frames: Frame[];
	open_comments: number;
	addressed_comments: number;
	clip_id: string | null;
}
export interface Clip {
	id: string;
	title: string;
	block_ids: string[];
	status: ClipStatus;
	current_revision_id: string | null;
	revisions: Revision[];
	duration_ms: number;
	approved_at: string | null;
	open_comments: number;
}
export interface Comment {
	id: string;
	subject_kind: 'block' | 'frame' | 'clip';
	subject_id: string;
	revision_id: string | null;
	revision_number: number | null;
	parent_id: string | null;
	pin: Pin | null;
	time_start_ms: number | null;
	time_end_ms: number | null;
	text: string;
	status: CommentStatus;
	addressed_revision_id: string | null;
	addressed_revision_number: number | null;
	author: Actor;
	created_at: string;
	resolved_at: string | null;
	replies: Comment[];
	number: number;
}
export interface WaitingItem {
	kind: 'comments' | 'candidates' | 'clip_review';
	block_id: string | null;
	clip_id: string | null;
	frame_id: string | null;
	count: number;
	summary: string;
}
export interface StorylineSummary {
	id: string;
	title: string;
	aspect: string;
	block_count: number;
	clip_count: number;
	duration_ms: number;
	status_counts: Record<BlockStatus, number>;
	waiting_count: number;
	cover_thumbnail_url: string | null;
	cover_thumbnails: string[];
	working: boolean;
	created_by: Actor;
	updated_at: string;
}
export interface Storyline extends StorylineSummary {
	brief: string;
	width: number | null;
	height: number | null;
	blocks: Block[];
	clips: Clip[];
	comments: Comment[];
	waiting: WaitingItem[];
}
export interface Activity {
	id: string;
	actor: Actor;
	verb: string;
	summary: string;
	subject_kind: string | null;
	subject_id: string | null;
	created_at: string;
}
export interface FeedbackItem {
	comment: Comment;
	block_id: string | null;
	block_title: string | null;
	block_intent: string | null;
	frame_label: string | null;
	crop_url: string | null;
}
export interface Feedback {
	storyline_id: string;
	items: FeedbackItem[];
	pending_candidates: { frame_id: string; block_title: string; count: number }[];
	rejected_candidates?: { frame_id: string; block_title: string; count: number; reason: string | null }[];
}

export type MediaSource = { output_id: string } | { library_item_id: string } | { generation_id: string };
