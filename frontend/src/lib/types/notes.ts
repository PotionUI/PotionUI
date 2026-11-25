export type NoteStatus = 'open' | 'resolved';
export type NoteOrigin = 'ui' | 'mcp';
export type NoteMediaType = 'image' | 'video' | 'audio';
export type NoteTagScope = 'all' | 'video';

export interface NotePin {
	kind: 'point' | 'box';
	x: number;
	y: number;
	w?: number;
	h?: number;
}

export interface NoteTime {
	start_ms: number;
	end_ms: number;
}

export interface NoteTarget {
	kind: 'output' | 'library_item';
	output_id?: string;
	generation_id?: string;
	library_item_id?: string;
	output_index?: number;
	media_type?: NoteMediaType;
	from_generation_id?: string;
}

export interface Note {
	id: string;
	number: number;
	target: NoteTarget;
	status: NoteStatus;
	resolved_by: 'user' | 'mcp' | null;
	resolved_by_label: string | null;
	resolved_at: string | null;
	text: string;
	tags: string[];
	pin: NotePin | null;
	time: NoteTime | null;
	origin: NoteOrigin;
	origin_label: string | null;
	message_count: number;
	unread_count: number;
	has_unread_reply: boolean;
	linked_generation_ids: string[];
	last_activity_at: string;
	created_at: string;
	updated_at: string;
}

export interface NoteFollowUp {
	generation_id: string;
	status: string;
	available: boolean;
	thumbnail_url: string | null;
}

export interface NoteMessage {
	id: string;
	note_id: string;
	author: 'user' | 'mcp';
	kind: 'message' | 'resolve' | 'reopen';
	text: string;
	origin_label: string | null;
	follow_up_generation_id: string | null;
	follow_up: NoteFollowUp | null;
	read: boolean;
	created_at: string;
}

export interface NoteOutputInfo {
	url: string;
	media_type: NoteMediaType;
	width: number | null;
	height: number | null;
	fps: number | null;
	duration_seconds: number | null;
}

export interface NoteDetail extends Note {
	thread: NoteMessage[];
	output?: NoteOutputInfo;
}

export interface NoteCounts {
	open: number;
	resolved: number;
	total: number;
	unread: number;
}

export interface NoteOutputGroup {
	output_id: string;
	output_index: number;
	media_type: NoteMediaType;
	thumbnail_url: string | null;
	counts: NoteCounts;
	notes: Note[];
}

export interface GenerationNotes {
	generation_id: string;
	counts: NoteCounts;
	outputs: NoteOutputGroup[];
}

export interface OutputNotes {
	output_id: string;
	counts: NoteCounts;
	notes: Note[];
}

export interface LibraryItemNotes {
	library_item_id: string;
	source: { generation_id: string; output_id: string } | null;
	counts: NoteCounts;
	notes: Note[];
}

export interface NoteTag {
	key: string;
	label: string;
	scope: NoteTagScope;
	position?: number;
}

export interface NoteTagInput {
	key?: string;
	label: string;
	scope?: NoteTagScope;
}

export interface NoteDraft {
	text: string;
	tags?: string[];
	pin?: NotePin | null;
	time?: NoteTime | null;
}

export interface NotePatch {
	text?: string;
	tags?: string[];
	pin?: NotePin | null;
	time?: NoteTime | null;
	status?: NoteStatus;
}

export interface NoteListQuery {
	status?: NoteStatus;
	tag?: string;
}

export interface NoteInboxQuery extends NoteListQuery {
	source?: 'history' | 'library';
	preset?: string;
	mode?: string;
	generation_id?: string;
	has_unread?: boolean;
	limit?: number;
	cursor?: string;
}

export interface NoteInbox {
	notes: Note[];
	next_cursor: string | null;
	counts: NoteCounts;
}

export interface NoteChangedMessage {
	type: 'note_changed';
	change: 'created' | 'updated' | 'deleted' | 'message' | 'read';
	note_id: string;
	generation_id: string | null;
	output_id: string | null;
	library_item_id: string | null;
	origin: NoteOrigin;
}

export interface NoteHostTarget {
	kind: 'generation' | 'library_item';
	generationId?: string;
	libraryItemId?: string;
}

export const EMPTY_COUNTS: NoteCounts = { open: 0, resolved: 0, total: 0, unread: 0 };
