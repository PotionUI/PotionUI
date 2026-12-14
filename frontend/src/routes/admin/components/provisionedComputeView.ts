import type { ProvisionProgressEntry } from '$lib/services/admin-api';
import { parseServerDate } from '$lib/utils/relativeTime';
import { stopConsequence, terminateConsequence } from './computeCost';

const STAGE_LABELS: Record<string, string> = {
	preparing: 'Preparing',
	creating: 'Creating',
	starting: 'Starting',
	waiting_worker: 'Waiting for worker',
	ready: 'Ready'
};

const STATUS_VARIANTS: Record<string, 'success' | 'warning' | 'danger' | 'neutral' | 'signal'> = {
	provisioning: 'signal',
	starting: 'signal',
	running: 'success',
	stopped: 'neutral',
	missing: 'danger',
	unreachable: 'danger',
	paused: 'warning',
	failed: 'danger',
	unknown: 'warning'
};

export function statusVariant(status: string): 'success' | 'warning' | 'danger' | 'neutral' | 'signal' {
	return STATUS_VARIANTS[status] ?? 'neutral';
}

/** Rows a background job is driving — rendered as a live timeline. */
export function isBringingUp(status: string): boolean {
	return status === 'provisioning' || status === 'starting';
}

/** Title of the live timeline card — mirrors `operations.STARTABLE_STATES`'s
 * counterpart: `starting` came from a Start, everything else is a fresh
 * provision. */
export function bringUpTitle(status: string): string {
	return status === 'starting' ? 'Starting' : 'Provisioning';
}

/** Rows the server accepts at `POST /{row_id}/start` (`STARTABLE_STATES`). */
export function canStart(status: string): boolean {
	return status === 'stopped' || status === 'unreachable' || status === 'unknown';
}

/** `snake_case` -> "Snake case" for any stage the conventional list doesn't name. */
export function stageLabel(stage: string): string {
	const known = STAGE_LABELS[stage];
	if (known) return known;
	const words = stage.split('_').filter(Boolean);
	if (words.length === 0) return stage;
	return words
		.map((word, i) => (i === 0 ? word.charAt(0).toUpperCase() + word.slice(1) : word))
		.join(' ');
}

function pad2(n: number): string {
	return n < 10 ? `0${n}` : String(n);
}

/** Local `HH:MM:SS`, 24h, zero-padded — '' for an unparsable timestamp. */
export function formatClockTime(iso: string): string {
	const date = parseServerDate(iso);
	if (!date) return '';
	return `${pad2(date.getHours())}:${pad2(date.getMinutes())}:${pad2(date.getSeconds())}`;
}

/** null for a null/unparsable `iso` (never checked yet); otherwise "checked ... ago". */
export function checkedAgo(iso: string | null, now: number = Date.now()): string | null {
	if (!iso) return null;
	const then = parseServerDate(iso)?.getTime();
	if (then == null) return null;
	const deltaSeconds = Math.max(0, Math.floor((now - then) / 1000));
	if (deltaSeconds < 5) return 'checked just now';
	if (deltaSeconds < 60) return `checked ${deltaSeconds}s ago`;
	if (deltaSeconds < 3600) return `checked ${Math.floor(deltaSeconds / 60)}m ago`;
	return `checked ${Math.floor(deltaSeconds / 3600)}h ago`;
}

/** True when a scrollable element's viewport is at (or within `threshold`px
 * of) its bottom edge — used to decide whether a freshly-appended timeline
 * entry should auto-follow or leave a scrolled-up reader where they are. */
export function isNearBottom(
	scrollTop: number,
	clientHeight: number,
	scrollHeight: number,
	threshold: number
): boolean {
	return scrollHeight - scrollTop - clientHeight <= threshold;
}

/** Last non-null `percent` in the timeline, clamped to 0-100 — null when the
 * timeline is empty or every entry so far is indeterminate. */
export function latestPercent(progress: ProvisionProgressEntry[]): number | null {
	for (let i = progress.length - 1; i >= 0; i--) {
		const percent = progress[i].percent;
		if (percent !== null && percent !== undefined) {
			return Math.min(100, Math.max(0, percent));
		}
	}
	return null;
}

export type ComputeActionKind = 'stop' | 'terminate';

export interface ComputeRowActions {
	primary: 'start' | 'stop' | null;
	primaryEnabled: boolean;
}

export function computeRowActions(status: string): ComputeRowActions {
	if (isBringingUp(status) || status === 'failed') return { primary: null, primaryEnabled: false };
	if (canStart(status)) return { primary: 'start', primaryEnabled: true };
	return { primary: 'stop', primaryEnabled: status === 'running' };
}

export function confirmTitle(kind: ComputeActionKind): string {
	return kind === 'terminate' ? 'Terminate compute' : 'Stop compute';
}

type ConfirmRow = {
	status: string;
	profile_name: string;
	handle?: string;
	price_per_hour?: number | null;
	stopped_price_per_hour?: number | null;
	accrued_cost?: number | null;
};

export function confirmMessage(kind: ComputeActionKind, row: ConfirmRow): string {
	if (kind === 'stop') {
		return `Stop "${row.profile_name}"? This backend is disabled until it's started again. Models on its volume persist.${stopConsequence(row)}`;
	}
	if (row.status === 'provisioning') {
		return `Cancel provisioning of "${row.profile_name}"? The half-built pod is torn down and this backend returns to "Not configured".`;
	}
	if (row.status === 'starting') {
		return `Cancel starting "${row.profile_name}"? The pod is torn down and this backend returns to "Not configured".`;
	}
	return `Terminate "${row.profile_name}"? This tears down the pod and clears this backend's connection, returning it to "Not configured".${terminateConsequence(row)} This cannot be undone.`;
}

export function canClone(row: { handle: string; status: string }): boolean {
	return !!row.handle && row.status !== 'missing' && !isBringingUp(row.status);
}

export const CLONE_CONFIRM_TITLE = 'Rent another GPU';

export function cloneConfirmMessage(row: { profile_name: string }): string {
	return `Rent a second GPU like "${row.profile_name}"? It is billed separately from the first and uses the same storage.`;
}

export const INTERRUPTIBLE_RENTAL = 'interruptible';

export const PAUSED_NOTICE =
	'Paused – outbid. Resumes automatically when your bid has priority again; storage still bills.';

export function isInterruptible(row: { rental_type?: string | null }): boolean {
	return row.rental_type === INTERRUPTIBLE_RENTAL;
}

export function canChangeBid(row: { rental_type?: string | null; handle: string; status: string }): boolean {
	return isInterruptible(row) && !!row.handle && !isBringingUp(row.status) && row.status !== 'missing' && row.status !== 'failed';
}

export function formatBid(price: number): string {
	return `$${parseFloat(price.toFixed(4))}/hr`;
}

export function rentalSummary(row: { rental_type?: string | null; bid_price?: number | null }): string | null {
	if (!isInterruptible(row)) return null;
	return typeof row.bid_price === 'number' ? `Interruptible · bid ${formatBid(row.bid_price)}` : 'Interruptible';
}

export function parseBidInput(text: string): number | null {
	const trimmed = text.trim();
	if (!trimmed) return null;
	const value = Number(trimmed);
	return Number.isFinite(value) && value > 0 ? value : null;
}

export const CHANGE_BID_TITLE = 'Change bid';

export const RENT_NO_PROVIDERS_HINT = 'Enable a compute provider plugin in Admin → Plugins to rent GPUs.';

export function isComputeGone(response: { success: boolean; error?: string }): boolean {
	return !response.success && response.error === 'not_found';
}

export function acceptsComputeRow(
	incoming: { id: string },
	removedIds: ReadonlySet<string>,
	current: { id: string } | null = null,
	requireCurrent = false
): boolean {
	if (removedIds.has(incoming.id)) return false;
	return !requireCurrent || current?.id === incoming.id;
}
