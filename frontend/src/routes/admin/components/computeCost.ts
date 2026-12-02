import type { ComputeFileProgress, ComputePackageProgress, ProvisionedCompute } from '$lib/services/admin-api';
import { parseServerDate } from '$lib/utils/relativeTime';

export const HOURS_PER_DAY = 24;
export const HOURS_PER_MONTH = 730;
const MS_PER_HOUR = 3_600_000;
const MS_PER_MINUTE = 60_000;

export type CostFields = Pick<
	ProvisionedCompute,
	'status' | 'price_per_hour' | 'stopped_price_per_hour' | 'billing_rate' | 'accrued_cost' | 'started_at'
>;

export function formatMoney(value: number): string {
	if (!Number.isFinite(value) || value <= 0) return '$0.00';
	if (value < 0.01) return '<$0.01';
	if (value >= 1000) return `$${Math.round(value).toLocaleString('en-US')}`;
	return `$${value.toFixed(2)}`;
}

export function formatRate(perHour: number): string {
	if (!Number.isFinite(perHour) || perHour <= 0) return '$0.00/hr';
	if (perHour < 0.01) return `$${parseFloat(perHour.toPrecision(2))}/hr`;
	return `$${perHour.toFixed(2)}/hr`;
}

export function formatPerDay(perHour: number): string {
	return `${formatMoney(perHour * HOURS_PER_DAY)} per day`;
}

export function formatMonthly(perHour: number): string {
	return `${formatMoney(perHour * HOURS_PER_MONTH)}/mo`;
}

export function formatDuration(ms: number): string {
	const totalMinutes = Math.floor(Math.max(0, ms) / MS_PER_MINUTE);
	if (totalMinutes < 1) return ms >= 1000 ? `${Math.floor(ms / 1000)}s` : '0m';
	const days = Math.floor(totalMinutes / 1440);
	const hours = Math.floor((totalMinutes % 1440) / 60);
	const minutes = totalMinutes % 60;
	if (days > 0) return `${days}d ${hours}h`;
	if (hours > 0) return `${hours}h ${minutes}m`;
	return `${minutes}m`;
}

function clockTime(date: Date): string {
	const pad = (n: number) => (n < 10 ? `0${n}` : String(n));
	return `${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function shortGpuName(gpuTypeId: string | null | undefined): string | null {
	if (!gpuTypeId) return null;
	const spaced = gpuTypeId.replace(/_/g, ' ').trim();
	const stripped = spaced.replace(/^NVIDIA\s+(GeForce\s+)?/i, '').trim();
	return stripped || spaced;
}

export function hasCost(row: Pick<ProvisionedCompute, 'price_per_hour' | 'stopped_price_per_hour'>): boolean {
	return typeof row.price_per_hour === 'number' || typeof row.stopped_price_per_hour === 'number';
}

export function currentRate(row: Pick<ProvisionedCompute, 'billing_rate'>): number | null {
	return typeof row.billing_rate === 'number' ? row.billing_rate : null;
}

export function isStorageOnly(status: string): boolean {
	return status === 'stopped' || status === 'paused';
}

export function accruedNow(
	row: Pick<ProvisionedCompute, 'accrued_cost' | 'billing_rate'>,
	receivedAt: number,
	now: number
): number | null {
	if (typeof row.accrued_cost !== 'number') return null;
	const rate = currentRate(row) ?? 0;
	const elapsedHours = Math.max(0, now - receivedAt) / MS_PER_HOUR;
	return row.accrued_cost + rate * elapsedHours;
}

export function uptimeMs(row: Pick<ProvisionedCompute, 'status' | 'started_at'>, now: number): number | null {
	if (row.status !== 'running' || !row.started_at) return null;
	const started = parseServerDate(row.started_at)?.getTime();
	return started == null ? null : Math.max(0, now - started);
}

export function uptimeLabel(row: Pick<ProvisionedCompute, 'status' | 'started_at'>, now: number): string | null {
	const ms = uptimeMs(row, now);
	return ms === null ? null : formatDuration(ms);
}

export function startedClock(row: Pick<ProvisionedCompute, 'started_at'>): string | null {
	const started = parseServerDate(row.started_at);
	return started ? clockTime(started) : null;
}

export type FileProgress = ComputeFileProgress;
export type PackageProgress = ComputePackageProgress;

export function isDownloadingPackages(row: Pick<ProvisionedCompute, 'status' | 'package_progress'>): boolean {
	const progress = row.package_progress;
	if (!progress || progress.complete || progress.total <= 0) return false;
	return row.status === 'running' || row.status === 'unreachable';
}

export function formatBytes(bytes: number): string {
	if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
	const gb = bytes / 1e9;
	if (gb >= 1) return `${gb >= 100 ? Math.round(gb) : gb.toFixed(1)} GB`;
	const mb = bytes / 1e6;
	return `${mb >= 100 ? Math.round(mb) : mb.toFixed(mb >= 10 ? 0 : 1)} MB`;
}

export function formatSpeed(bytesPerSecond: number | null | undefined): string | null {
	if (typeof bytesPerSecond !== 'number' || bytesPerSecond <= 0) return null;
	const mb = bytesPerSecond / 1e6;
	return `${mb >= 100 ? Math.round(mb) : mb.toFixed(mb >= 10 ? 0 : 1)} MB/s`;
}

export function filePercent(file: Pick<FileProgress, 'downloaded_bytes' | 'total_bytes' | 'state'>): number | null {
	if (file.state === 'done') return 100;
	if (!file.total_bytes) return null;
	return Math.min(100, Math.max(0, Math.round((file.downloaded_bytes / file.total_bytes) * 100)));
}

export function packagePercent(progress: PackageProgress): number {
	if (progress.total_bytes && progress.total_bytes > 0) {
		return Math.min(100, Math.round((progress.downloaded_bytes / progress.total_bytes) * 100));
	}
	if (progress.total <= 0) return 0;
	return Math.round((progress.finished / progress.total) * 100);
}

export function packageSummary(progress: PackageProgress): string {
	const parts = [`${progress.finished} of ${progress.total} files`];
	if (progress.total_bytes) {
		parts.push(`${formatBytes(progress.downloaded_bytes)} / ${formatBytes(progress.total_bytes)}`);
	} else if (progress.downloaded_bytes > 0) {
		parts.push(formatBytes(progress.downloaded_bytes));
	}
	const speed = formatSpeed(progress.speed_bytes_per_sec);
	if (speed) parts.push(speed);
	return parts.join(' · ');
}

export type StepState = 'done' | 'active' | 'pending' | 'failed';

export interface BringUpStep {
	key: 'rent' | 'start' | 'connect' | 'download' | 'ready';
	label: string;
	state: StepState;
	detail: string | null;
	at: string | null;
}

const STAGE_TO_STEP: Record<string, number> = {
	preparing: 0,
	creating: 0,
	starting: 1,
	waiting_worker: 2,
	model_packages: 3,
	ready: 4
};

const STEP_LABELS: Array<[BringUpStep['key'], string]> = [
	['rent', 'GPU rented'],
	['start', 'Started'],
	['connect', 'Connected'],
	['download', 'Download models'],
	['ready', 'Ready']
];

export function bringUpSteps(
	row: Pick<ProvisionedCompute, 'status' | 'progress' | 'package_ids' | 'package_progress'>
): BringUpStep[] {
	const wantsModels = (row.package_ids?.length ?? 0) > 0 || !!row.package_progress;
	let reached = 0;
	for (const entry of row.progress) {
		const step = STAGE_TO_STEP[entry.stage];
		if (step !== undefined && step > reached) reached = step;
	}
	let current = reached;
	if (row.status === 'running' || row.status === 'unreachable') {
		current = isDownloadingPackages(row) ? 3 : STEP_LABELS.length;
	}

	const latest: Array<{ message: string; at: string } | null> = STEP_LABELS.map(() => null);
	for (const entry of row.progress) {
		const step = STAGE_TO_STEP[entry.stage];
		if (step !== undefined) latest[step] = { message: entry.message, at: entry.at };
	}

	const steps: BringUpStep[] = [];
	STEP_LABELS.forEach(([key, label], index) => {
		if (key === 'download' && !wantsModels) return;
		let state: StepState = 'pending';
		if (index < current) state = 'done';
		else if (index === current) state = row.status === 'failed' ? 'failed' : 'active';
		const showDetail = state !== 'pending';
		const detail =
			key === 'download' && row.package_progress ? packageSummary(row.package_progress) : (latest[index]?.message ?? null);
		steps.push({ key, label, state, detail: showDetail ? detail : null, at: showDetail ? (latest[index]?.at ?? null) : null });
	});
	return steps;
}

export interface IdleView {
	minutes: number;
	overridden: boolean;
	enabled: boolean;
	counting: boolean;
	remainingMs: number | null;
	idleForMs: number | null;
}

export function idleView(
	row: Pick<ProvisionedCompute, 'status' | 'idle_stop_minutes' | 'idle_since' | 'idle_stop_at'>,
	globalMinutes: number,
	now: number
): IdleView {
	const overridden = typeof row.idle_stop_minutes === 'number';
	const minutes = overridden ? (row.idle_stop_minutes as number) : globalMinutes;
	const since = parseServerDate(row.idle_since)?.getTime() ?? null;
	const stopAt = parseServerDate(row.idle_stop_at)?.getTime() ?? null;
	const counting = row.status === 'running' && minutes > 0 && since !== null && stopAt !== null;
	return {
		minutes,
		overridden,
		enabled: minutes > 0,
		counting,
		remainingMs: counting ? Math.max(0, (stopAt as number) - now) : null,
		idleForMs: counting ? Math.max(0, now - (since as number)) : null
	};
}

export function idleSentence(view: IdleView): string {
	if (!view.enabled) return 'Off. This GPU keeps running until you stop it.';
	if (view.counting && view.remainingMs !== null && view.idleForMs !== null) {
		return `Idle for ${formatDuration(view.idleForMs)}. Stops in ${formatDuration(view.remainingMs)}.`;
	}
	const source = view.overridden ? '' : ' (default)';
	return `Stops after ${view.minutes} min without work${source}.`;
}

export const IDLE_CHOICES = [5, 10, 15, 30, 60, 120];

export function idleChoices(current: number): number[] {
	return current > 0 && !IDLE_CHOICES.includes(current) ? [...IDLE_CHOICES, current].sort((a, b) => a - b) : IDLE_CHOICES;
}

export interface CostCell {
	primary: string | null;
	secondary: string | null;
}

export type CostCellRow = CostFields &
	Pick<ProvisionedCompute, 'status_detail' | 'package_progress' | 'handle'>;

const SECONDARY_DETAIL_MAX = 48;

function clip(text: string | null | undefined): string | null {
	if (!text) return null;
	return text.length > SECONDARY_DETAIL_MAX ? `${text.slice(0, SECONDARY_DETAIL_MAX - 1)}…` : text;
}

export function costCell(row: CostCellRow, now: number): CostCell {
	const status = row.status;
	if (isDownloadingPackages(row)) {
		const progress = row.package_progress as PackageProgress;
		return {
			primary: typeof row.price_per_hour === 'number' ? formatRate(row.price_per_hour) : null,
			secondary: `Fetching ${progress.finished} of ${progress.total}`
		};
	}
	if (status === 'running') {
		return {
			primary: typeof row.price_per_hour === 'number' ? formatRate(row.price_per_hour) : null,
			secondary: uptimeLabel(row, now)
		};
	}
	if (status === 'stopped' || status === 'paused') {
		return {
			primary: typeof row.stopped_price_per_hour === 'number' ? formatRate(row.stopped_price_per_hour) : null,
			secondary: status === 'paused' ? 'Outbid · storage only' : 'Storage only'
		};
	}
	if (status === 'provisioning' || status === 'starting') {
		return {
			primary: typeof row.price_per_hour === 'number' ? formatRate(row.price_per_hour) : null,
			secondary: status === 'starting' ? 'Starting' : 'Renting'
		};
	}
	if (status === 'failed') {
		return { primary: null, secondary: clip(row.status_detail) };
	}
	return {
		primary: typeof row.price_per_hour === 'number' ? formatRate(row.price_per_hour) : null,
		secondary: clip(row.status_detail)
	};
}

export interface SpendTotals {
	today: number;
	month: number;
	currency?: string;
}

export interface SpendStrip {
	rented: number;
	billingNow: number;
	today: number | null;
	month: number | null;
}

export function spendStrip(
	rows: Array<Pick<ProvisionedCompute, 'status' | 'handle' | 'billing_rate'>>,
	totals: SpendTotals | null
): SpendStrip | null {
	const rented = rows.filter((row) => !!row.handle && row.status !== 'missing' && row.status !== 'failed');
	if (rented.length === 0) return null;
	return {
		rented: rented.length,
		billingNow: rented.reduce((sum, row) => sum + (currentRate(row) ?? 0), 0),
		today: totals ? totals.today : null,
		month: totals ? totals.month : null
	};
}

export type StillBilling = { tone: 'info' | 'warning' | 'danger'; text: string } | null;

export function stillBillingNotice(
	row: Pick<ProvisionedCompute, 'status' | 'handle' | 'stopped_price_per_hour' | 'price_per_hour' | 'status_detail'>
): StillBilling {
	if (row.status === 'stopped') {
		const storage =
			typeof row.stopped_price_per_hour === 'number'
				? `Only storage is billed: ${formatRate(row.stopped_price_per_hour)} for the disk and volume.`
				: 'Only storage still bills.';
		return { tone: 'info', text: `Stopped. ${storage} Start it again and the models are still there.` };
	}
	if (row.status === 'paused') {
		const storage =
			typeof row.stopped_price_per_hour === 'number'
				? `Storage bills ${formatRate(row.stopped_price_per_hour)}.`
				: 'Storage still bills.';
		return { tone: 'warning', text: `Paused because you were outbid. ${storage} It resumes when your bid has priority again.` };
	}
	if (row.status === 'unreachable' || row.status === 'unknown') {
		const rate =
			typeof row.price_per_hour === 'number' ? `You are still billed ${formatRate(row.price_per_hour)}.` : 'You are still billed.';
		const why = row.status === 'unknown' ? 'The provider could not be reached.' : 'The GPU is up but the worker is not answering.';
		return { tone: 'warning', text: `${why} ${rate}` };
	}
	if (row.status === 'failed') {
		return row.handle
			? { tone: 'danger', text: 'This rental failed after a machine was rented. Check the provider console that nothing is still billing.' }
			: { tone: 'danger', text: 'No GPU was rented, so you were not billed.' };
	}
	return null;
}

export function terminateConsequence(row: { handle?: string; accrued_cost?: number | null }): string {
	if (row.handle === '') return '';
	const spent = typeof row.accrued_cost === 'number' && row.accrued_cost > 0 ? ` Spent so far: ${formatMoney(row.accrued_cost)}.` : '';
	return ` Models on the GPU's own disk are lost, and a persistent volume stays and keeps billing.${spent}`;
}

export function stopConsequence(row: Pick<ProvisionedCompute, 'stopped_price_per_hour'>): string {
	return typeof row.stopped_price_per_hour === 'number'
		? ` Storage keeps billing at ${formatRate(row.stopped_price_per_hour)}.`
		: ' Storage keeps billing.';
}

export interface StatTile {
	key: 'gpu' | 'rate' | 'up' | 'spent';
	label: string;
	value: string;
	sub: string | null;
}

export type StatRow = Pick<
	ProvisionedCompute,
	| 'status'
	| 'gpu_type_id'
	| 'region'
	| 'price_per_hour'
	| 'stopped_price_per_hour'
	| 'billing_rate'
	| 'accrued_cost'
	| 'started_at'
>;

export function statTiles(row: StatRow, receivedAt: number, now: number): StatTile[] {
	const tiles: StatTile[] = [];
	const gpu = shortGpuName(row.gpu_type_id);
	if (gpu) tiles.push({ key: 'gpu', label: 'GPU', value: gpu, sub: row.region ?? null });

	if (isStorageOnly(row.status)) {
		if (typeof row.stopped_price_per_hour === 'number') {
			tiles.push({ key: 'rate', label: 'Rate', value: formatRate(row.stopped_price_per_hour), sub: 'storage only' });
		}
	} else if (typeof row.price_per_hour === 'number') {
		tiles.push({ key: 'rate', label: 'Rate', value: formatRate(row.price_per_hour), sub: formatPerDay(row.price_per_hour) });
	}

	const uptime = uptimeLabel(row, now);
	if (uptime) {
		const since = startedClock(row);
		tiles.push({ key: 'up', label: 'Up', value: uptime, sub: since ? `since ${since}` : null });
	}

	const spent = accruedNow(row, receivedAt, now);
	if (spent !== null) tiles.push({ key: 'spent', label: 'Spent', value: formatMoney(spent), sub: 'this rental' });
	return tiles;
}
