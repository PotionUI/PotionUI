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
