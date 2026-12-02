import { describe, it, expect } from 'vitest';
import {
	accruedNow,
	bringUpSteps,
	costCell,
	filePercent,
	formatBytes,
	formatDuration,
	formatMoney,
	formatMonthly,
	formatPerDay,
	formatRate,
	formatSpeed,
	hasCost,
	idleChoices,
	idleSentence,
	idleView,
	isDownloadingPackages,
	packagePercent,
	packageSummary,
	shortGpuName,
	spendStrip,
	statTiles,
	startedClock,
	stillBillingNotice,
	stopConsequence,
	terminateConsequence,
	uptimeLabel,
	type PackageProgress
} from './computeCost';
import type { ProvisionedCompute } from '$lib/services/admin-api';

const NOW = Date.parse('2026-03-10T14:00:00Z');

function progress(overrides: Partial<PackageProgress> = {}): PackageProgress {
	return {
		total: 5,
		finished: 2,
		failed: 0,
		downloaded_bytes: 21.3e9,
		total_bytes: 38.4e9,
		speed_bytes_per_sec: 142e6,
		complete: false,
		files: [],
		...overrides
	};
}

function row(overrides: Partial<ProvisionedCompute> = {}): ProvisionedCompute {
	return {
		id: 'r1',
		provider_id: 'runpod',
		handle: 'h',
		profile_name: 'Pod A',
		status: 'running',
		backend_id: 'b1',
		resource_ref: null,
		gpu_type_id: null,
		region: null,
		created_by: null,
		status_detail: null,
		status_checked_at: null,
		progress: [],
		created_at: null,
		updated_at: null,
		...overrides
	};
}

describe('money formatting', () => {
	it('formats amounts to cents and keeps tiny amounts visible', () => {
		expect(formatMoney(0.76)).toBe('$0.76');
		expect(formatMoney(0)).toBe('$0.00');
		expect(formatMoney(0.004)).toBe('<$0.01');
		expect(formatMoney(1234.56)).toBe('$1,235');
	});

	it('formats rates, per-day and monthly figures', () => {
		expect(formatRate(0.34)).toBe('$0.34/hr');
		expect(formatRate(0.0014)).toBe('$0.0014/hr');
		expect(formatPerDay(0.34)).toBe('$8.16 per day');
		expect(formatMonthly(0.0192)).toBe('$14.02/mo');
	});
});

describe('durations and uptime', () => {
	it('shortens a duration to its two largest units', () => {
		expect(formatDuration(30_000)).toBe('30s');
		expect(formatDuration(14 * 60_000)).toBe('14m');
		expect(formatDuration((2 * 60 + 14) * 60_000)).toBe('2h 14m');
		expect(formatDuration((3 * 24 + 4) * 3_600_000)).toBe('3d 4h');
	});

	it('shows uptime only for a running row with a start time', () => {
		const started = new Date(NOW - 134 * 60_000).toISOString();
		expect(uptimeLabel(row({ started_at: started }), NOW)).toBe('2h 14m');
		expect(uptimeLabel(row({ started_at: started, status: 'stopped' }), NOW)).toBeNull();
		expect(uptimeLabel(row({ started_at: null }), NOW)).toBeNull();
	});

	it('reads the clock time the run started', () => {
		expect(startedClock(row({ started_at: null }))).toBeNull();
		expect(startedClock(row({ started_at: '2026-03-10T14:02:00Z' }))).toMatch(/^\d{2}:\d{2}$/);
	});
});

describe('accrued cost', () => {
	it('adds what the current rate has accrued since the row arrived', () => {
		const priced = row({ accrued_cost: 0.5, billing_rate: 0.6 });
		expect(accruedNow(priced, NOW, NOW + 3_600_000)).toBeCloseTo(1.1);
	});

	it('is null when the provider reported no prices and never goes backwards', () => {
		expect(accruedNow(row({ accrued_cost: null }), NOW, NOW)).toBeNull();
		expect(accruedNow(row({ accrued_cost: 1, billing_rate: 0.6 }), NOW, NOW - 5000)).toBe(1);
	});

	it('detects a priced row', () => {
		expect(hasCost(row())).toBe(false);
		expect(hasCost(row({ price_per_hour: 0.3 }))).toBe(true);
		expect(hasCost(row({ stopped_price_per_hour: 0.01 }))).toBe(true);
	});
});

describe('shortGpuName', () => {
	it('drops the vendor prefix and underscores', () => {
		expect(shortGpuName('NVIDIA GeForce RTX 4090')).toBe('RTX 4090');
		expect(shortGpuName('RTX_4090')).toBe('RTX 4090');
		expect(shortGpuName('NVIDIA A100 80GB PCIe')).toBe('A100 80GB PCIe');
		expect(shortGpuName(null)).toBeNull();
	});
});

describe('costCell', () => {
	it('shows the rate and uptime of a running row', () => {
		const started = new Date(NOW - 134 * 60_000).toISOString();
		expect(costCell(row({ price_per_hour: 0.34, started_at: started }), NOW)).toEqual({
			primary: '$0.34/hr',
			secondary: '2h 14m'
		});
	});

	it('shows the storage rate of a stopped or paused row', () => {
		expect(costCell(row({ status: 'stopped', stopped_price_per_hour: 0.01 }), NOW)).toEqual({
			primary: '$0.01/hr',
			secondary: 'Storage only'
		});
		expect(costCell(row({ status: 'paused', stopped_price_per_hour: 0.01 }), NOW).secondary).toBe('Outbid · storage only');
	});

	it('shows file progress while models download', () => {
		const downloading = row({ price_per_hour: 0.34, package_progress: progress() });
		expect(costCell(downloading, NOW)).toEqual({ primary: '$0.34/hr', secondary: 'Fetching 2 of 5' });
	});

	it('hides what the provider did not report', () => {
		expect(costCell(row(), NOW)).toEqual({ primary: null, secondary: null });
	});

	it('names the failure reason of a failed row, clipped', () => {
		const cell = costCell(row({ status: 'failed', status_detail: 'x'.repeat(80) }), NOW);
		expect(cell.primary).toBeNull();
		expect(cell.secondary?.length).toBe(48);
		expect(cell.secondary?.endsWith('…')).toBe(true);
	});
});

describe('spendStrip', () => {
	const rented = [
		row({ id: 'a', billing_rate: 0.34 }),
		row({ id: 'b', status: 'stopped', billing_rate: 0.01 }),
		row({ id: 'c', status: 'failed', handle: '' }),
		row({ id: 'd', status: 'missing', billing_rate: 0 })
	];

	it('counts rented GPUs and sums what bills right now', () => {
		const strip = spendStrip(rented, { today: 6.84, month: 112.3 });
		expect(strip?.rented).toBe(2);
		expect(strip?.billingNow).toBeCloseTo(0.35);
		expect(strip?.today).toBe(6.84);
		expect(strip?.month).toBe(112.3);
	});

	it('is hidden when nothing is rented', () => {
		expect(spendStrip([row({ status: 'failed', handle: '' })], { today: 1, month: 2 })).toBeNull();
		expect(spendStrip([], null)).toBeNull();
	});

	it('keeps the strip but drops the totals until they load', () => {
		const strip = spendStrip(rented, null);
		expect(strip?.today).toBeNull();
		expect(strip?.month).toBeNull();
	});
});

describe('package progress', () => {
	it('formats sizes and speeds', () => {
		expect(formatBytes(24e9)).toBe('24.0 GB');
		expect(formatBytes(150e9)).toBe('150 GB');
		expect(formatBytes(70e6)).toBe('70 MB');
		expect(formatSpeed(142e6)).toBe('142 MB/s');
		expect(formatSpeed(null)).toBeNull();
		expect(formatSpeed(0)).toBeNull();
	});

	it('summarises files, bytes and speed', () => {
		expect(packageSummary(progress())).toBe('2 of 5 files · 21.3 GB / 38.4 GB · 142 MB/s');
		expect(packageSummary(progress({ total_bytes: null, downloaded_bytes: 0, speed_bytes_per_sec: null }))).toBe(
			'2 of 5 files'
		);
	});

	it('computes overall and per-file percentages', () => {
		expect(packagePercent(progress())).toBe(55);
		expect(packagePercent(progress({ total_bytes: null }))).toBe(40);
		expect(filePercent({ state: 'done', downloaded_bytes: 0, total_bytes: null })).toBe(100);
		expect(filePercent({ state: 'active', downloaded_bytes: 5, total_bytes: 10 })).toBe(50);
		expect(filePercent({ state: 'active', downloaded_bytes: 5, total_bytes: null })).toBeNull();
	});

	it('knows when a running row is still downloading', () => {
		expect(isDownloadingPackages(row({ package_progress: progress() }))).toBe(true);
		expect(isDownloadingPackages(row({ package_progress: progress({ complete: true }) }))).toBe(false);
		expect(isDownloadingPackages(row({ status: 'stopped', package_progress: progress() }))).toBe(false);
		expect(isDownloadingPackages(row())).toBe(false);
	});
});

describe('bringUpSteps', () => {
	const entry = (stage: string) => ({ stage, message: '', percent: null, at: '' });

	it('marks steps before the reached stage done and the reached one active', () => {
		const steps = bringUpSteps(
			row({ status: 'provisioning', progress: [entry('preparing'), entry('creating'), entry('starting')] })
		);
		expect(steps.map((s) => [s.key, s.state])).toEqual([
			['rent', 'done'],
			['start', 'active'],
			['connect', 'pending'],
			['ready', 'pending']
		]);
	});

	it('adds the download step when packages were requested and makes it active while fetching', () => {
		const steps = bringUpSteps(
			row({ package_ids: ['p1'], progress: [entry('ready')], package_progress: progress() })
		);
		expect(steps.map((s) => [s.key, s.state])).toEqual([
			['rent', 'done'],
			['start', 'done'],
			['connect', 'done'],
			['download', 'active'],
			['ready', 'pending']
		]);
	});

	it('carries each step\'s latest message, and the download summary for the download step', () => {
		const steps = bringUpSteps(
			row({
				package_ids: ['p1'],
				progress: [
					{ stage: 'creating', message: 'Pod created', percent: 30, at: '2026-03-10T14:02:11Z' },
					{ stage: 'ready', message: 'Worker is up', percent: 100, at: '2026-03-10T14:03:41Z' }
				],
				package_progress: progress()
			})
		);
		expect(steps[0].detail).toBe('Pod created');
		expect(steps[0].at).toBe('2026-03-10T14:02:11Z');
		expect(steps.find((s) => s.key === 'download')?.detail).toBe('2 of 5 files · 21.3 GB / 38.4 GB · 142 MB/s');
		expect(steps.find((s) => s.key === 'ready')?.detail).toBeNull();
	});

	it('marks the failing step on a failed row', () => {
		const steps = bringUpSteps(
			row({ status: 'failed', progress: [entry('creating'), entry('starting'), entry('waiting_worker')] })
		);
		expect(steps.find((s) => s.state === 'failed')?.key).toBe('connect');
		expect(steps.filter((s) => s.state === 'done').map((s) => s.key)).toEqual(['rent', 'start']);
	});

	it('shows every step done once the row runs with nothing left to download', () => {
		const steps = bringUpSteps(row({ package_ids: ['p1'], package_progress: progress({ complete: true }) }));
		expect(steps.every((s) => s.state === 'done')).toBe(true);
	});
});

describe('idle stop', () => {
	const base = { status: 'running', idle_stop_minutes: null, idle_since: null, idle_stop_at: null };

	it('uses the per-rental override over the global minutes', () => {
		expect(idleView({ ...base, idle_stop_minutes: 15 }, 30, NOW)).toMatchObject({ minutes: 15, overridden: true, enabled: true });
		expect(idleView(base, 30, NOW)).toMatchObject({ minutes: 30, overridden: false });
	});

	it('treats an override of 0 as off even when the global setting is on', () => {
		const view = idleView({ ...base, idle_stop_minutes: 0 }, 30, NOW);
		expect(view.enabled).toBe(false);
		expect(idleSentence(view)).toContain('Off');
	});

	it('counts down to the stop time the server published', () => {
		const idle = {
			...base,
			idle_stop_minutes: 15,
			idle_since: new Date(NOW - 4 * 60_000).toISOString(),
			idle_stop_at: new Date(NOW + 11 * 60_000).toISOString()
		};
		const view = idleView(idle, 0, NOW);
		expect(view.counting).toBe(true);
		expect(idleSentence(view)).toBe('Idle for 4m. Stops in 11m.');
	});

	it('does not count down while the GPU is working or not running', () => {
		expect(idleSentence(idleView({ ...base, idle_stop_minutes: 15 }, 0, NOW))).toBe(
			'Stops after 15 min without work.'
		);
		expect(idleSentence(idleView(base, 30, NOW))).toBe('Stops after 30 min without work (default).');
		const stoppedView = idleView(
			{ ...base, status: 'stopped', idle_stop_minutes: 15, idle_since: new Date(NOW).toISOString(), idle_stop_at: new Date(NOW).toISOString() },
			0,
			NOW
		);
		expect(stoppedView.counting).toBe(false);
	});

	it('offers the preset choices plus an unusual current value', () => {
		expect(idleChoices(15)).toEqual([5, 10, 15, 30, 60, 120]);
		expect(idleChoices(45)).toEqual([5, 10, 15, 30, 45, 60, 120]);
		expect(idleChoices(0)).toEqual([5, 10, 15, 30, 60, 120]);
	});
});

describe('what still bills', () => {
	it('says a stopped row bills storage only, with the rate when known', () => {
		const notice = stillBillingNotice(row({ status: 'stopped', stopped_price_per_hour: 0.01 }));
		expect(notice?.tone).toBe('info');
		expect(notice?.text).toContain('$0.01/hr');
		expect(stillBillingNotice(row({ status: 'stopped' }))?.text).toContain('Only storage still bills');
	});

	it('warns that a paused row bills storage and resumes on its own', () => {
		const notice = stillBillingNotice(row({ status: 'paused', stopped_price_per_hour: 0.01 }));
		expect(notice?.tone).toBe('warning');
		expect(notice?.text).toContain('outbid');
	});

	it('says an unreachable row is still billing at the running rate', () => {
		const notice = stillBillingNotice(row({ status: 'unreachable', price_per_hour: 0.86 }));
		expect(notice?.tone).toBe('warning');
		expect(notice?.text).toContain('$0.86/hr');
	});

	it('says a failed row without a machine was not billed', () => {
		expect(stillBillingNotice(row({ status: 'failed', handle: '' }))?.text).toContain('not billed');
		expect(stillBillingNotice(row({ status: 'failed' }))?.text).toContain('provider console');
	});

	it('has nothing to say about a healthy running row', () => {
		expect(stillBillingNotice(row())).toBeNull();
	});

	it('lists what a terminate loses and what keeps billing', () => {
		const text = terminateConsequence({ accrued_cost: 0.76 });
		expect(text).toContain('keeps billing');
		expect(text).toContain('$0.76');
		expect(terminateConsequence({ handle: '' })).toBe('');
	});

	it('names the storage rate that keeps billing after a stop', () => {
		expect(stopConsequence({ stopped_price_per_hour: 0.01 })).toContain('$0.01/hr');
		expect(stopConsequence({})).toContain('Storage keeps billing');
	});
});

describe('statTiles', () => {
	const started = new Date(NOW - 134 * 60_000).toISOString();

	it('leads a running row with its GPU, rate, uptime and spend', () => {
		const tiles = statTiles(
			row({
				gpu_type_id: 'NVIDIA GeForce RTX 4090',
				region: 'EU-RO-1',
				price_per_hour: 0.34,
				billing_rate: 0.34,
				accrued_cost: 0.76,
				started_at: started
			}),
			NOW,
			NOW
		);
		expect(tiles.map((t) => [t.key, t.value, t.sub])).toEqual([
			['gpu', 'RTX 4090', 'EU-RO-1'],
			['rate', '$0.34/hr', '$8.16 per day'],
			['up', '2h 14m', expect.stringMatching(/^since \d{2}:\d{2}$/)],
			['spent', '$0.76', 'this rental']
		]);
	});

	it('shows only the storage rate and no uptime for a stopped row', () => {
		const tiles = statTiles(
			row({ status: 'stopped', gpu_type_id: 'RTX_4090', stopped_price_per_hour: 0.01, accrued_cost: 4.12, started_at: started }),
			NOW,
			NOW
		);
		expect(tiles.map((t) => t.key)).toEqual(['gpu', 'rate', 'spent']);
		expect(tiles[1].sub).toBe('storage only');
	});

	it('hides every tile the provider reported nothing for', () => {
		expect(statTiles(row(), NOW, NOW)).toEqual([]);
	});

	it('ticks the spend forward from when the row arrived', () => {
		const tiles = statTiles(row({ billing_rate: 3.6, accrued_cost: 0 }), NOW, NOW + 1_000_000);
		expect(tiles[0].value).toBe('$1.00');
	});
});
