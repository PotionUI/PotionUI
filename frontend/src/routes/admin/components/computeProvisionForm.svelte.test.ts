import { describe, it, expect, vi, beforeEach } from 'vitest';
import type { ComputeField } from '$lib/services/admin-api';

const getProviderFields = vi.fn();

vi.mock('$lib/services/admin-api', () => ({
	getComputeProviders: vi.fn(),
	getProviderFields: (...args: unknown[]) => getProviderFields(...args)
}));
vi.mock('$lib/stores/toast', () => ({ toasts: { error: vi.fn() } }));
vi.mock('$lib/utils/logger', () => ({ getApiErrorMessage: () => 'failed' }));

import { ComputeProvisionForm } from './computeProvisionForm.svelte';

function field(key: string, extra: Partial<ComputeField> = {}): ComputeField {
	return {
		key,
		label: key,
		type: 'text',
		required: false,
		default: null,
		help_text: null,
		options: null,
		depends_on: [],
		...extra
	};
}

const fields = [
	field('min_ram', { type: 'number' }),
	field('note', { type: 'number' }),
	field('gpu', { type: 'select', depends_on: ['min_ram'], options: [] })
];

describe('ComputeProvisionForm.refreshDependents', () => {
	let form: ComputeProvisionForm;

	beforeEach(() => {
		getProviderFields.mockReset();
		getProviderFields.mockResolvedValue({ success: true, data: { fields } });
		form = new ComputeProvisionForm();
		form.selectedProviderId = 'p';
		form.fields = fields;
	});

	it('reloads the fields when a number field another field depends on changes', () => {
		form.values = { min_ram: 120 };
		form.refreshDependents(fields[0]);
		expect(getProviderFields).toHaveBeenCalledTimes(1);
		expect(getProviderFields).toHaveBeenCalledWith('p', expect.objectContaining({ min_ram: 120 }));
	});

	it('does not reload when nothing depends on the changed field', () => {
		form.refreshDependents(fields[1]);
		expect(getProviderFields).not.toHaveBeenCalled();
	});
});

const offerColumns = [
	{ key: 'gpu', label: 'GPU', kind: 'text' as const },
	{ key: 'price', label: 'Price', kind: 'money_hr' as const },
	{ key: 'stock', label: 'Availability', kind: 'stock' as const }
];

const offerFields = [
	field('gpu_type_id', {
		type: 'select',
		display: 'offers',
		columns: offerColumns,
		default: 'in',
		options: [
			{ value: 'in', label: 'In', detail: null, cells: { gpu: 'In', price: 1, stock: 'high' } },
			{ value: 'out', label: 'Out', detail: null, cells: { gpu: 'Out', price: 2, stock: 'out' } }
		]
	}),
	field('keep_trying', { type: 'boolean', default: false })
];

describe('ComputeProvisionForm waiting for capacity', () => {
	let form: ComputeProvisionForm;

	beforeEach(() => {
		getProviderFields.mockReset();
		getProviderFields.mockResolvedValue({ success: true, data: { fields: offerFields } });
		form = new ComputeProvisionForm();
		form.selectedProviderId = 'p';
	});

	it('turns keep trying on when an out of stock offer is picked and back off for an in stock one', async () => {
		await form.loadFields();
		expect(form.values.keep_trying).toBe(false);

		form.setSelectValue(offerFields[0], 'out');
		expect(form.values.keep_trying).toBe(true);
		expect(form.summary.outOfStock).toBe(true);

		form.setSelectValue(offerFields[0], 'in');
		expect(form.values.keep_trying).toBe(false);
		expect(form.summary.outOfStock).toBe(false);
	});

	it('leaves a keep trying the operator chose themselves alone', async () => {
		await form.loadFields();
		form.values.keep_trying = true;

		form.setSelectValue(offerFields[0], 'in');

		expect(form.values.keep_trying).toBe(true);
	});

	it('waits for capacity when the default offer is already out of stock', async () => {
		getProviderFields.mockResolvedValue({
			success: true,
			data: { fields: [{ ...offerFields[0], default: 'out' }, offerFields[1]] }
		});

		await form.loadFields();

		expect(form.values.gpu_type_id).toBe('out');
		expect(form.values.keep_trying).toBe(true);
	});

	it('ignores a field list with no offers table', async () => {
		getProviderFields.mockResolvedValue({ success: true, data: { fields: [field('keep_trying', { type: 'boolean' })] } });
		await form.loadFields();
		form.values.keep_trying = false;

		expect(form.offersField).toBeNull();
		expect(form.summary.offer).toBeNull();
	});
});
