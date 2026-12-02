// @vitest-environment jsdom
import { describe, it, expect, afterEach, vi } from 'vitest';
import { mount, unmount, flushSync } from 'svelte';
import type { ComputeField } from '$lib/services/admin-api';

vi.mock('$lib/services/admin-api', () => ({
	getComputeProviders: vi.fn(),
	getProviderFields: vi.fn(),
	listModelPackages: vi.fn(),
	rentCompute: vi.fn()
}));
vi.mock('$lib/stores/toast', () => ({ toasts: { error: vi.fn(), info: vi.fn() } }));

const { default: Fields } = await import('../../src/routes/admin/components/ComputeProvisionFormFields.svelte');
const { default: Dialog } = await import('../../src/routes/admin/components/RentComputeDialog.svelte');
const { ComputeProvisionForm } = await import('../../src/routes/admin/components/computeProvisionForm.svelte');
const adminApi = await import('$lib/services/admin-api');

function field(key: string, extra: Partial<ComputeField> = {}): ComputeField {
	return { key, label: key, type: 'text', required: false, default: null, help_text: null, options: null, depends_on: [], ...extra };
}

const columns = [
	{ key: 'gpu', label: 'GPU', kind: 'text' as const },
	{ key: 'vram_gb', label: 'VRAM', kind: 'gb' as const },
	{ key: 'price', label: 'Price', kind: 'money_hr' as const },
	{ key: 'stock', label: 'Availability', kind: 'stock' as const },
	{ key: 'dcs', label: 'Data centers', kind: 'chips' as const }
];

const fields: ComputeField[] = [
	field('network_volume', {
		type: 'select',
		label: 'Network Volume',
		group: 'storage',
		required: true,
		default: '__create__',
		options: [
			{ value: '__create__', label: 'Create new volume', detail: 'Keeps models between rentals.', cells: { storage_gb_month: 0.07 } },
			{ value: '__none__', label: 'No persistent storage', detail: 'Models re-upload.' }
		]
	}),
	field('gpu_type_id', {
		type: 'select',
		label: 'GPU',
		required: true,
		default: '4090',
		display: 'offers',
		columns,
		groups: [
			{ key: 'in_stock', label: 'In stock', detail: null },
			{ key: 'out_of_stock', label: 'Out of stock', detail: 'Can wait for capacity' }
		],
		options: [
			{ value: '4090', label: 'RTX 4090', detail: null, group: 'in_stock', cells: { gpu: 'RTX 4090', vram_gb: 24, price: 0.34, stock: 'high', dcs: ['US-TX-3', 'EU-RO-1', 'EU-CZ-1'] } },
			{ value: 'a6000', label: 'A6000', detail: null, group: 'in_stock', cells: { gpu: 'A6000', vram_gb: 48, price: 0.49, stock: 'low', dcs: ['US-GA-2'] } },
			{ value: 'h200', label: 'H200', detail: null, group: 'out_of_stock', cells: { gpu: 'H200', vram_gb: 141, price: 3.59, stock: 'out', dcs: [] } }
		]
	}),
	field('volume_size_gb', { type: 'number', label: 'Volume Size (GB)', group: 'storage', unit: 'GB', default: 100, required: true }),
	field('worker_image', { label: 'Worker Image', group: 'advanced', default: 'img:latest' }),
	field('keep_trying', { type: 'boolean', label: 'Keep trying', default: false, group: 'advanced' })
];

let component: ReturnType<typeof mount> | undefined;
let target: HTMLDivElement;

function setup(extra: Partial<InstanceType<typeof ComputeProvisionForm>> = {}) {
	const form = new ComputeProvisionForm();
	form.providers = [
		{ provider_id: 'p', label: 'P', signup_url: '', signup_note: '' },
		{ provider_id: 'q', label: 'Q', signup_url: '', signup_note: '' }
	];
	form.selectedProviderId = 'p';
	form.fields = fields;
	form.values = { network_volume: '__create__', gpu_type_id: '4090', volume_size_gb: 100, worker_image: 'img:latest', keep_trying: false };
	Object.assign(form, extra);
	target = document.createElement('div');
	document.body.appendChild(target);
	return form;
}

function renderFields(form: InstanceType<typeof ComputeProvisionForm>) {
	component = mount(Fields as never, { target, props: { form, emptyMessage: 'none', idPrefix: 'rent' } });
	flushSync();
}

const rows = () => Array.from(target.querySelectorAll<HTMLElement>('[data-offer]'));

afterEach(() => {
	if (component) unmount(component);
	component = undefined;
	document.body.innerHTML = '';
	vi.clearAllMocks();
});

describe('Rent form offer table', () => {
	it('lists every offer under its group, in stock first', () => {
		renderFields(setup());

		expect(rows().map((r) => r.dataset.offer)).toEqual(['4090', 'a6000', 'h200']);
		expect(target.textContent).toContain('In stock');
		expect(target.textContent).toContain('Can wait for capacity');
		expect(rows()[0].getAttribute('aria-checked')).toBe('true');
		expect(rows()[0].textContent).toContain('$0.34');
		expect(rows()[0].textContent).toContain('+1');
	});

	it('selects an offer and keeps the form value in sync', () => {
		const form = setup();
		renderFields(form);

		rows()[1].click();
		flushSync();

		expect(form.values.gpu_type_id).toBe('a6000');
		expect(rows()[1].getAttribute('aria-checked')).toBe('true');
	});

	it('waits for capacity when an out of stock offer is picked', () => {
		const form = setup();
		renderFields(form);

		rows()[2].click();
		flushSync();

		expect(form.values.keep_trying).toBe(true);
		expect(form.summary.outOfStock).toBe(true);
	});

	it('hides out of stock rows with the in stock filter and small cards with the VRAM filter', () => {
		renderFields(setup());

		target.querySelector<HTMLInputElement>('#rent-in-stock')!.click();
		flushSync();
		expect(rows().map((r) => r.dataset.offer)).toEqual(['4090', 'a6000']);

		const fortyEight = Array.from(target.querySelectorAll('button')).find((b) => b.textContent?.trim() === '48 GB+')!;
		fortyEight.click();
		flushSync();
		expect(rows().map((r) => r.dataset.offer)).toEqual(['a6000']);
	});

	it('shows a way out when filters leave nothing', () => {
		renderFields(setup());
		target.querySelector<HTMLInputElement>('#rent-in-stock')!.click();
		Array.from(target.querySelectorAll('button')).find((b) => b.textContent?.trim() === '80 GB+')!.click();
		flushSync();

		expect(target.textContent).toContain('No GPUs match these filters.');
		Array.from(target.querySelectorAll('button')).find((b) => b.textContent?.trim() === 'Clear filters')!.click();
		flushSync();
		expect(rows()).toHaveLength(3);
	});

	it('shows storage as choice cards and keeps Advanced collapsed until opened', () => {
		renderFields(setup());

		expect(target.querySelectorAll('[role="radiogroup"] [role="radio"]').length).toBeGreaterThanOrEqual(5);
		expect(target.textContent).toContain('Keeps models between rentals.');
		expect(target.querySelector('#rent-field-worker_image')).toBeNull();

		const advanced = Array.from(target.querySelectorAll('button')).find((b) => b.textContent?.includes('Advanced'))!;
		expect(advanced.getAttribute('aria-expanded')).toBe('false');
		advanced.click();
		flushSync();
		expect(target.querySelector('#rent-field-worker_image')).not.toBeNull();
	});

	it('shows the provider switch and loads the picked provider', () => {
		const form = setup();
		const select = vi.spyOn(form, 'selectProvider').mockResolvedValue();
		renderFields(form);

		Array.from(target.querySelectorAll('button')).find((b) => b.textContent?.trim().startsWith('Q'))!.click();

		expect(select).toHaveBeenCalledWith('q');
	});
});

describe('Rent form states', () => {
	it('shows the checking state with no table rows while the first fields load', () => {
		const form = setup({ fields: [], fieldsLoading: true });
		renderFields(form);

		expect(target.textContent).toContain('Checking live stock');
		expect(rows()).toHaveLength(0);
	});

	it('shows not connected with a link to the plugins instead of the table', () => {
		const form = setup({ fields: [], error: 'RunPod API key was rejected (401)' });
		renderFields(form);

		expect(target.textContent).toContain("P isn't connected");
		expect(target.textContent).toContain('Open plugin settings');
		expect(target.querySelector('a[href*="tab=plugins"]')).not.toBeNull();
		expect(rows()).toHaveLength(0);
	});

	it('keeps the plain error with Retry for other failures', () => {
		const form = setup({ fields: [], error: 'catalog unreachable' });
		renderFields(form);

		expect(target.textContent).toContain('catalog unreachable');
		expect(target.textContent).toContain('Retry');
		expect(target.textContent).not.toContain("isn't connected");
	});

	it('renders a provider without an offers field as the plain field list', () => {
		const plain = [field('gpu', { type: 'select', label: 'GPU', options: [{ value: 'a', label: 'A', detail: null }], default: 'a' })];
		const form = setup({ fields: plain, values: { gpu: 'a' } });
		renderFields(form);

		expect(target.querySelector('[data-testid="offer-table"]')).toBeNull();
		expect(target.querySelector('#rent-field-gpu')).not.toBeNull();
	});
});

describe('Rent dialog', () => {
	function mountDialog() {
		vi.mocked(adminApi.getComputeProviders).mockResolvedValue({
			success: true,
			data: { providers: [{ provider_id: 'p', label: 'P', signup_url: '', signup_note: '' }] }
		} as never);
		vi.mocked(adminApi.getProviderFields).mockResolvedValue({ success: true, data: { fields } } as never);
		vi.mocked(adminApi.listModelPackages).mockResolvedValue([]);
		target = document.createElement('div');
		document.body.appendChild(target);
		component = mount(Dialog as never, { target, props: { onRented: vi.fn(), onCancel: vi.fn() } });
	}

	async function settle() {
		for (let i = 0; i < 6; i++) {
			await Promise.resolve();
			await new Promise((r) => setTimeout(r, 0));
			flushSync();
		}
	}

	it('shows the table and the summary with the price of the default GPU', async () => {
		mountDialog();
		await settle();

		const dialog = document.body;
		expect(dialog.querySelectorAll('[data-offer]').length).toBe(3);
		const summary = dialog.querySelector('[data-testid="rental-summary"]')!;
		expect(summary.textContent).toContain('$0.34');
		expect(summary.textContent).toContain('per day');
		expect(dialog.textContent).toContain('Rent GPU');
	});

	it('relabels the rent button for an out of stock pick', async () => {
		mountDialog();
		await settle();

		document.body.querySelector<HTMLElement>('[data-offer="h200"]')!.click();
		flushSync();

		expect(document.body.textContent).toContain('Rent when available');
		expect(document.body.querySelector('[data-testid="rental-summary"]')!.textContent).toContain('Out of stock right now');
	});
});
