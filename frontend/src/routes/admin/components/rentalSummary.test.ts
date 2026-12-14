import { describe, it, expect } from 'vitest';
import type { ComputeField } from '$lib/services/admin-api';
import { buildRentalSummary, footerSummary, formatStopped } from './rentalSummary';

function field(key: string, extra: Partial<ComputeField> = {}): ComputeField {
	return { key, label: key, type: 'text', required: false, default: null, help_text: null, options: null, depends_on: [], ...extra };
}

const runpod: ComputeField[] = [
	field('network_volume', {
		type: 'select',
		label: 'Network Volume',
		group: 'storage',
		options: [
			{ value: '__create__', label: 'Create new volume', detail: null, cells: { storage_gb_month: 0.07 } },
			{ value: '__none__', label: 'No persistent storage', detail: null },
			{ value: 'vol-1', label: 'models-eu', detail: null, cells: { size_gb: 200, storage_gb_month: 0.07 } }
		]
	}),
	field('data_center_id', {
		type: 'select',
		label: 'Data Center',
		group: 'filter',
		options: [{ value: '', label: 'Automatic', detail: null }]
	}),
	field('gpu_type_id', {
		type: 'select',
		display: 'offers',
		columns: [
			{ key: 'gpu', label: 'GPU', kind: 'text' },
			{ key: 'vram_gb', label: 'VRAM', kind: 'gb' },
			{ key: 'price', label: 'Price', kind: 'money_hr' },
			{ key: 'stock', label: 'Availability', kind: 'stock' }
		],
		options: [
			{ value: '4090', label: 'NVIDIA GeForce RTX 4090', detail: null, cells: { gpu: 'RTX 4090', vram_gb: 24, price: 0.34, stock: 'high' } },
			{ value: 'h200', label: 'H200', detail: null, cells: { gpu: 'H200', vram_gb: 141, price: 3.59, stock: 'out' } }
		]
	}),
	field('volume_size_gb', { type: 'number', label: 'Volume Size (GB)', group: 'storage', visible_when: { key: 'network_volume', equals: '__create__' } })
];

describe('buildRentalSummary', () => {
	it('prices the selected offer per hour and per day', () => {
		const s = buildRentalSummary(runpod, { gpu_type_id: '4090', network_volume: '__none__', data_center_id: '' });
		expect(s.pricePerHour).toBe(0.34);
		expect(s.perDay).toBeCloseTo(8.16, 2);
		expect(s.name).toBe('RTX 4090');
		expect(s.outOfStock).toBe(false);
		expect(s.lines[0]).toEqual({ label: 'GPU', value: 'RTX 4090 · 24 GB' });
		expect(s.lines).toContainEqual({ label: 'Data Center', value: 'Automatic' });
	});

	it('derives the stopped cost from the new volume size', () => {
		const s = buildRentalSummary(runpod, { gpu_type_id: '4090', network_volume: '__create__', volume_size_gb: 100 });
		expect(s.stoppedPerHour).toBeCloseTo((0.07 * 100) / 730, 6);
		expect(s.lines).toContainEqual({ label: 'Network Volume', value: 'Create new volume · 100 GB' });
		expect(s.lines.find((l) => l.label === 'While stopped')?.value).toBe('$0.010/hr storage');
	});

	it('uses the size of an existing volume and says nothing bills for no storage', () => {
		const existing = buildRentalSummary(runpod, { gpu_type_id: '4090', network_volume: 'vol-1', volume_size_gb: 5 });
		expect(existing.stoppedPerHour).toBeCloseTo((0.07 * 200) / 730, 6);
		const none = buildRentalSummary(runpod, { gpu_type_id: '4090', network_volume: '__none__' });
		expect(none.stoppedPerHour).toBeNull();
	});

	it('flags an out of stock pick', () => {
		const s = buildRentalSummary(runpod, { gpu_type_id: 'h200', network_volume: '__none__' });
		expect(s.outOfStock).toBe(true);
	});

	it('prices storage from the offer when the provider rents a plain disk', () => {
		const vast: ComputeField[] = [
			field('gpu_type_id', {
				type: 'select',
				display: 'offers',
				columns: [
					{ key: 'gpu', label: 'GPU', kind: 'text' },
					{ key: 'price', label: 'Min bid', kind: 'money_hr' }
				],
				options: [{ value: 'rtx', label: 'RTX', detail: null, cells: { gpu: 'RTX 4090', price: 0.21, storage_gb_month: 0.2 } }]
			}),
			field('disk_size_gb', { type: 'number', label: 'Disk Size (GB)', group: 'storage' })
		];
		const s = buildRentalSummary(vast, { gpu_type_id: 'rtx', disk_size_gb: 146 });
		expect(s.stoppedPerHour).toBeCloseTo((0.2 * 146) / 730, 6);
		expect(s.priceNote).toBe('min bid');
		expect(s.lines).toContainEqual({ label: 'Disk Size', value: '146 GB' });
		expect(footerSummary(s)).toBe('$0.21/hr min bid · RTX 4090');
	});

	it('includes the package label and an empty footer prompt', () => {
		expect(buildRentalSummary(runpod, { gpu_type_id: '4090', network_volume: '__none__' }, 'Starter · 38 GB').lines).toContainEqual({
			label: 'Models',
			value: 'Starter · 38 GB'
		});
		const empty = buildRentalSummary(runpod, { gpu_type_id: 'gone' });
		expect(empty.offer).toBeNull();
		expect(footerSummary(empty)).toBe('Pick a GPU to continue');
	});

	it('formats sub-cent storage costs with three decimals', () => {
		expect(formatStopped(0.0096)).toBe('$0.010');
		expect(formatStopped(0.2)).toBe('$0.20');
	});
});
