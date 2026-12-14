// @vitest-environment jsdom
import { describe, it, expect, afterEach, vi } from 'vitest';
import { mount, unmount, flushSync } from 'svelte';
import type { ComputeField } from '$lib/services/admin-api';

const getProviderFields = vi.fn();
vi.mock('$lib/services/admin-api', () => ({
	getComputeProviders: vi.fn(),
	getProviderFields: (...args: unknown[]) => getProviderFields(...args)
}));
vi.mock('$lib/stores/toast', () => ({ toasts: { error: vi.fn(), info: vi.fn() } }));

const { default: Fields } = await import('../../src/routes/admin/components/ComputeProvisionFormFields.svelte');
const { ComputeProvisionForm } = await import('../../src/routes/admin/components/computeProvisionForm.svelte');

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

const fields: ComputeField[] = [
	field('gpu', { type: 'text', required: true }),
	field('keep_trying', { type: 'boolean', label: 'Keep trying', default: false, help_text: 'Nothing is billed.' }),
	field('every', {
		type: 'number',
		label: 'Every',
		default: 30,
		required: true,
		min: 10,
		unit: 's',
		visible_when: { key: 'keep_trying', equals: true }
	})
];

let component: ReturnType<typeof mount> | undefined;
let target: HTMLDivElement;

function render() {
	const form = new ComputeProvisionForm();
	form.providers = [{ provider_id: 'p', label: 'P', signup_url: '', signup_note: '' }];
	form.selectedProviderId = 'p';
	form.fields = fields;
	form.values = { gpu: 'x', keep_trying: false, every: 30 };
	target = document.createElement('div');
	document.body.appendChild(target);
	component = mount(Fields as never, { target, props: { form, emptyMessage: 'none' } });
	flushSync();
	return form;
}

const toggle = () => target.querySelector<HTMLInputElement>('#provision-field-keep_trying')!;
const every = () => target.querySelector<HTMLInputElement>('#provision-field-every');

afterEach(() => {
	if (component) unmount(component);
	component = undefined;
	document.body.innerHTML = '';
});

describe('ComputeProvisionFormFields boolean and visibility', () => {
	it('renders a boolean as a switch with its help text, not a text input', () => {
		render();
		expect(toggle().getAttribute('role')).toBe('switch');
		expect(toggle().checked).toBe(false);
		expect(target.textContent).toContain('Nothing is billed.');
	});

	it('hides a field whose condition is false', () => {
		render();
		expect(every()).toBeNull();
	});

	it('stores a real boolean and reveals the conditional field with unit and min', () => {
		const form = render();
		toggle().click();
		flushSync();
		expect(form.values.keep_trying).toBe(true);
		expect(every()).not.toBeNull();
		expect(every()!.min).toBe('10');
		expect(every()!.className).toContain('tabular-nums');
		expect(target.textContent).toContain('s');
		expect(target.querySelector('span.font-mono')?.textContent).toBe('s');
	});

	it('leaves hidden fields out of the submitted values and out of required checks', () => {
		const form = render();
		form.values.every = '';
		expect(form.canSubmit).toBe(true);
		expect(form.submittedValues).toEqual({ gpu: 'x', keep_trying: false });
		form.values.keep_trying = true;
		expect(form.canSubmit).toBe(false);
		form.values.every = 20;
		expect(form.canSubmit).toBe(true);
		expect(form.submittedValues).toEqual({ gpu: 'x', keep_trying: true, every: 20 });
	});
});

describe('ComputeProvisionFormFields boolean filters', () => {
	it('reloads the fields that depend on a toggled boolean with the new value', async () => {
		const dependent = [
			field('verified_only', { type: 'boolean', label: 'Verified only', default: false }),
			field('offer', { type: 'select', depends_on: ['verified_only'], options: [] })
		];
		getProviderFields.mockReset();
		getProviderFields.mockResolvedValue({ success: true, data: { fields: dependent } });
		const form = new ComputeProvisionForm();
		form.providers = [{ provider_id: 'p', label: 'P', signup_url: '', signup_note: '' }];
		form.selectedProviderId = 'p';
		form.fields = dependent;
		form.values = { verified_only: false, offer: '' };
		target = document.createElement('div');
		document.body.appendChild(target);
		component = mount(Fields as never, { target, props: { form, emptyMessage: 'none' } });
		flushSync();
		target.querySelector<HTMLInputElement>('#provision-field-verified_only')!.click();
		flushSync();
		await vi.waitFor(() => expect(getProviderFields).toHaveBeenCalledTimes(1));
		expect(getProviderFields).toHaveBeenCalledWith('p', expect.objectContaining({ verified_only: true }));
	});
});
