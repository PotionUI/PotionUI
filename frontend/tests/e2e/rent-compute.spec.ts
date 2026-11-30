import { test, expect, type Page, type Route } from '@playwright/test';
import { loginAsOwner, screenshot } from './helpers';

const JOURNEY = 'rent-compute';

const ENGINES = [
	{ engine: 'native', driver: 'native.local', label: 'Native (local)', singleton: true, creatable: false, fields: [] },
	{ engine: 'native', driver: 'native.remote', label: 'Native (Remote Worker)', singleton: false, creatable: true, fields: [] }
];

const PROVIDERS = [{ provider_id: 'fake-cloud', label: 'Fake Cloud', signup_url: '', signup_note: '' }];

const FIELDS = [
	{
		key: 'gpu_type_id',
		label: 'GPU',
		type: 'select',
		required: true,
		default: 'rtx-4090',
		help_text: null,
		options: [
			{
				value: 'rtx-3090',
				label: 'NVIDIA GeForce RTX 3090',
				detail: 'In 3 data centers',
				badges: [{ label: '24 GB', tone: 'neutral' }, { label: 'Medium stock', tone: 'warning' }]
			},
			{
				value: 'rtx-4090',
				label: 'NVIDIA GeForce RTX 4090',
				detail: 'In 2 data centers',
				badges: [{ label: '24 GB', tone: 'neutral' }, { label: 'High stock', tone: 'success' }]
			},
			{
				value: 'h100',
				label: 'NVIDIA H100 80GB HBM3',
				detail: 'In 1 data center',
				badges: [{ label: '80 GB', tone: 'neutral' }, { label: 'Low stock', tone: 'danger' }]
			},
			{ value: 'plain', label: 'Plain option without badges' }
		],
		depends_on: []
	},
	{
		key: 'keep_trying',
		label: 'Keep trying until a GPU is available',
		type: 'boolean',
		required: false,
		default: false,
		help_text: 'Nothing is billed while waiting.',
		options: null,
		depends_on: []
	},
	{
		key: 'retry_every_seconds',
		label: 'Try again every',
		type: 'number',
		required: false,
		default: 30,
		help_text: 'In seconds, at least 10.',
		options: null,
		depends_on: [],
		visible_when: { key: 'keep_trying', equals: true },
		min: 10,
		unit: 's'
	},
	{
		key: 'retry_stop_after_minutes',
		label: 'Give up after',
		type: 'number',
		required: false,
		default: 60,
		help_text: 'In minutes. 0 = keep trying until cancelled.',
		options: null,
		depends_on: [],
		visible_when: { key: 'keep_trying', equals: true },
		min: 0,
		unit: 'min'
	},
	{
		key: 'volume_gb',
		label: 'Volume size (GB)',
		type: 'number',
		required: true,
		default: null,
		help_text: 'Models and outputs live here.',
		options: null,
		depends_on: []
	}
];

function backend(id: string, name: string, driver: string, isDefault = false) {
	return {
		id,
		name,
		engine: 'native',
		driver,
		enabled: true,
		is_default: isDefault,
		priority: 1,
		timeout_seconds: 300,
		scheduling_policy: 'fifo',
		scheduling_max_consecutive_same_model: 3,
		configured: true,
		quick_actions: []
	};
}

function computeRow(id: string, backendId: string, name: string, status: string) {
	return {
		id,
		provider_id: 'fake-cloud',
		handle: `handle-${id}`,
		profile_name: name,
		status,
		backend_id: backendId,
		resource_ref: null,
		gpu_type_id: 'rtx-4090',
		region: null,
		created_by: null,
		status_detail: null,
		status_checked_at: null,
		progress: [],
		created_at: '2026-11-28T10:00:00Z',
		updated_at: '2026-11-28T10:00:00Z'
	};
}

async function json(route: Route, data: unknown, status = 200) {
	await route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(data) });
}

interface Mocks {
	backends: ReturnType<typeof backend>[];
	rows: ReturnType<typeof computeRow>[];
	providers: typeof PROVIDERS;
	calls: { method: string; path: string; body: any }[];
	listRequests: number;
	rentOverride: { status: number; body: unknown } | null;
}

async function mockCompute(page: Page, overrides: Partial<Mocks> = {}): Promise<Mocks> {
	const mocks: Mocks = {
		backends: [
			backend('local', 'Local GPU', 'native.local', true),
			backend('pod-a', 'Pod Alpha', 'native.remote'),
			backend('pod-b', 'Pod Beta', 'native.remote'),
			backend('plain', 'Plain Worker', 'native.remote')
		],
		rows: [computeRow('row-a', 'pod-a', 'Pod Alpha', 'running'), computeRow('row-b', 'pod-b', 'Pod Beta', 'stopped')],
		providers: PROVIDERS,
		calls: [],
		listRequests: 0,
		rentOverride: null,
		...overrides
	};

	await page.route(
		(url) => url.pathname.startsWith('/api/backends'),
		async (route) => {
			const path = new URL(route.request().url()).pathname;
			const method = route.request().method();
			if (path === '/api/backends/engines') return json(route, { success: true, data: ENGINES });
			if (path === '/api/backends/health') {
				return json(route, {
					success: true,
					data: mocks.backends.map((b) => ({ backend_id: b.id, health: { status: 'healthy' } }))
				});
			}
			if (path === '/api/backends' && method === 'GET') return json(route, { success: true, data: mocks.backends });
			return route.fallback();
		}
	);

	await page.route(
		(url) => url.pathname.startsWith('/api/admin/provisioning'),
		async (route) => {
			const request = route.request();
			const path = new URL(request.url()).pathname;
			const method = request.method();
			const sub = path.replace('/api/admin/provisioning', '');
			const body = method === 'POST' ? (request.postDataJSON() ?? {}) : null;
			if (method === 'POST') mocks.calls.push({ method, path: sub, body });

			if (sub === '' && method === 'GET') {
				mocks.listRequests += 1;
				return json(route, { success: true, data: { items: mocks.rows } });
			}
			if (sub === '/providers') return json(route, { success: true, data: { providers: mocks.providers } });
			if (sub.endsWith('/fields')) return json(route, { success: true, data: { fields: FIELDS } });

			if (sub === '/rent') {
				if (mocks.rentOverride) return json(route, mocks.rentOverride.body, mocks.rentOverride.status);
				const id = `row-${mocks.rows.length + 1}`;
				const backendId = `rented-${id}`;
				const name = body.name || 'Fake Cloud GPU';
				mocks.backends.push(backend(backendId, name, 'native.remote'));
				const row = computeRow(id, backendId, name, 'provisioning');
				mocks.rows.push(row);
				return json(route, { success: true, data: row });
			}

			const action = sub.match(/^\/([^/]+)\/(clone|stop|start|terminate)$/);
			if (action && method === 'POST') {
				const [, rowId, verb] = action;
				const row = mocks.rows.find((r) => r.id === rowId)!;
				if (verb === 'clone') {
					const id = `row-${mocks.rows.length + 1}`;
					const backendId = `clone-${id}`;
					const name = `${row.profile_name} 2`;
					mocks.backends.push(backend(backendId, name, 'native.remote'));
					const created = computeRow(id, backendId, name, 'provisioning');
					mocks.rows.push(created);
					return json(route, { success: true, data: created });
				}
				if (verb === 'stop') row.status = 'stopped';
				if (verb === 'start') row.status = 'starting';
				if (verb === 'terminate') {
					mocks.rows = mocks.rows.filter((r) => r.id !== rowId);
					return json(route, { success: true, data: { terminated: rowId } });
				}
				return json(route, { success: true, data: row });
			}
			return route.fallback();
		}
	);

	return mocks;
}

function rowOf(page: Page, name: string) {
	return page.getByRole('row').filter({ hasText: name });
}

async function openComputeMenu(page: Page, name: string) {
	const trigger = rowOf(page, name).getByRole('button', { name: 'Compute actions' });
	await trigger.click();
	const menu = page.getByRole('menu', { name: 'Compute actions' });
	await expect(menu).toBeVisible();
	return menu;
}

async function chooseComputeAction(page: Page, name: string, item: string) {
	const menu = await openComputeMenu(page, name);
	await menu.getByRole('menuitem', { name: item }).click();
	await expect(menu).toHaveCount(0);
}

async function openBackends(page: Page) {
	await loginAsOwner(page);
	await page.goto('/admin?tab=backends');
	await expect(page.getByText('Pod Alpha').first()).toBeVisible({ timeout: 15000 });
}

test.describe('rent compute', () => {
	test('the Compute column shows a status badge only for backends with rented compute', async ({ page }) => {
		const mocks = await mockCompute(page);
		await openBackends(page);

		await expect(rowOf(page, 'Pod Alpha').getByText('running', { exact: true })).toBeVisible();
		await expect(rowOf(page, 'Pod Beta').getByText('stopped', { exact: true })).toBeVisible();
		await expect(rowOf(page, 'Plain Worker').getByText('running')).toHaveCount(0);
		await expect(rowOf(page, 'Plain Worker').getByText('stopped')).toHaveCount(0);

		await expect(rowOf(page, 'Plain Worker').getByRole('button', { name: 'Compute actions' })).toHaveCount(0);
		await expect(rowOf(page, 'Local GPU').getByRole('button', { name: 'Compute actions' })).toHaveCount(0);
		await expect(page.getByRole('button', { name: 'Terminate compute' })).toHaveCount(0);

		await screenshot(page, JOURNEY, 'backends-list-with-pods');

		const alphaTrigger = rowOf(page, 'Pod Alpha').getByRole('button', { name: 'Compute actions' });
		const alphaMenu = await openComputeMenu(page, 'Pod Alpha');
		await expect(alphaMenu.getByRole('menuitem')).toHaveText(['Stop compute', 'Rent another GPU', 'Terminate compute']);
		await expect(alphaMenu.getByRole('menuitem', { name: 'Stop compute' })).toBeEnabled();
		await screenshot(page, JOURNEY, 'compute-menu-open');
		await page.keyboard.press('Escape');
		await expect(alphaMenu).toHaveCount(0);
		await expect(alphaTrigger).toBeFocused();

		const betaMenu = await openComputeMenu(page, 'Pod Beta');
		await expect(betaMenu.getByRole('menuitem')).toHaveText(['Start compute', 'Rent another GPU', 'Terminate compute']);
		await page.keyboard.press('Escape');
		await expect(betaMenu).toHaveCount(0);

		const before = mocks.listRequests;
		await page.waitForTimeout(2500);
		expect(mocks.listRequests, 'no runaway request loop on /api/admin/provisioning').toBeLessThanOrEqual(3);
		expect(mocks.listRequests - before, 'no requests while idle').toBeLessThanOrEqual(1);
	});

	test('Rent GPU opens a prefilled dialog and sends the chosen values to /rent', async ({ page }) => {
		const mocks = await mockCompute(page);
		await openBackends(page);

		const rentButton = page.getByRole('button', { name: 'Rent GPU' });
		await expect(rentButton).toBeEnabled();
		await rentButton.click();

		const dialog = page.getByRole('dialog');
		await expect(dialog).toBeVisible();
		await expect(dialog.getByLabel('Provider')).toHaveValue('fake-cloud');
		const gpu = dialog.getByRole('combobox', { name: 'GPU' });
		await expect(gpu).toContainText('NVIDIA GeForce RTX 4090');
		await expect(gpu).toContainText('High stock');

		const confirm = dialog.getByRole('button', { name: 'Rent GPU' });
		await expect(dialog.getByLabel(/Volume size/)).toHaveValue('');
		await expect(confirm).toBeDisabled();

		await screenshot(page, JOURNEY, 'rent-gpu-dialog');

		await gpu.click();
		const listbox = page.getByRole('listbox', { name: 'GPU' });
		await expect(listbox.getByRole('option')).toHaveCount(4);
		await listbox.getByRole('option', { name: /H100/ }).click();
		await expect(gpu).toContainText('Low stock');
		await dialog.getByLabel(/Volume size/).fill('120');
		await dialog.getByLabel('Name').fill('Burst Pod');
		await expect(confirm).toBeEnabled();
		await confirm.click();

		await expect(dialog).toHaveCount(0);
		const rent = mocks.calls.find((c) => c.path === '/rent');
		expect(rent?.body).toMatchObject({
			provider_id: 'fake-cloud',
			name: 'Burst Pod',
			values: { gpu_type_id: 'h100', volume_gb: 120 }
		});
		await expect(rowOf(page, 'Burst Pod').getByText('provisioning', { exact: true })).toBeVisible();
	});

	for (const viewport of [
		{ width: 1440, height: 900 },
		{ width: 390, height: 844 }
	]) {
		test(`the GPU picker lists label, detail and badges at ${viewport.width}px`, async ({ page }) => {
			await page.setViewportSize(viewport);
			await mockCompute(page);
			await openBackends(page);
			await page.getByRole('button', { name: 'Rent GPU' }).click();
			const dialog = page.getByRole('dialog');
			const gpu = dialog.getByRole('combobox', { name: 'GPU' });
			await expect(gpu).toBeVisible();
			await screenshot(page, JOURNEY, `gpu-picker-closed-${viewport.width}`);

			await gpu.focus();
			await page.keyboard.press('ArrowDown');
			const listbox = page.getByRole('listbox', { name: 'GPU' });
			await expect(listbox).toBeVisible();
			await expect(listbox.getByRole('option', { name: /RTX 4090/ })).toContainText('In 2 data centers');
			await page.keyboard.press('ArrowDown');
			await screenshot(page, JOURNEY, `gpu-picker-open-${viewport.width}`);
			await page.keyboard.press('Enter');
			await expect(listbox).toHaveCount(0);
			await expect(gpu).toContainText('Low stock');
			await expect(dialog).toBeVisible();
		});
	}

	for (const viewport of [
		{ width: 1440, height: 900 },
		{ width: 390, height: 844 }
	]) {
		test(`keep trying reveals the retry fields and sends them at ${viewport.width}px`, async ({ page }) => {
			await page.setViewportSize(viewport);
			const mocks = await mockCompute(page);
			await openBackends(page);
			await page.getByRole('button', { name: 'Rent GPU' }).click();
			const dialog = page.getByRole('dialog');
			const toggle = dialog.getByRole('switch', { name: /Keep trying/ });
			await expect(toggle).not.toBeChecked();
			await expect(dialog.getByLabel('Try again every')).toHaveCount(0);

			await toggle.check({ force: true });
			const every = dialog.getByLabel('Try again every');
			await expect(every).toHaveValue('30');
			await expect(every).toHaveAttribute('min', '10');
			await expect(dialog.getByText('0 = keep trying until cancelled.')).toBeVisible();
			await dialog.getByLabel(/Volume size/).fill('50');
			await screenshot(page, JOURNEY, `keep-trying-on-${viewport.width}`);

			await dialog.getByRole('button', { name: 'Rent GPU' }).click();
			await expect(dialog).toHaveCount(0);
			const rent = mocks.calls.find((c) => c.path === '/rent');
			expect(rent?.body.values).toMatchObject({
				keep_trying: true,
				retry_every_seconds: 30,
				retry_stop_after_minutes: 60
			});
		});
	}

	test('with keep trying off the retry values are not sent', async ({ page }) => {
		const mocks = await mockCompute(page);
		await openBackends(page);
		await page.getByRole('button', { name: 'Rent GPU' }).click();
		const dialog = page.getByRole('dialog');
		await dialog.getByLabel(/Volume size/).fill('50');
		await dialog.getByRole('button', { name: 'Rent GPU' }).click();
		await expect(dialog).toHaveCount(0);
		const values = mocks.calls.find((c) => c.path === '/rent')?.body.values;
		expect(values.keep_trying).toBe(false);
		expect(values).not.toHaveProperty('retry_every_seconds');
		expect(values).not.toHaveProperty('retry_stop_after_minutes');
	});

	test('Rent GPU is disabled with a hint when no compute provider is available', async ({ page }) => {
		await mockCompute(page, { providers: [] });
		await openBackends(page);

		const rentButton = page.getByRole('button', { name: 'Rent GPU' });
		await expect(rentButton).toBeDisabled();
		await rentButton.locator('xpath=..').hover({ force: true });
		await expect(page.getByText('Enable a compute provider plugin in Admin → Plugins to rent GPUs.')).toBeVisible();
	});

	test('a rent error keeps the dialog open and shows the server message', async ({ page }) => {
		const message = 'A compute named "Burst Pod" already exists.';
		await mockCompute(page, {
			rentOverride: { status: 200, body: { success: false, error: 'compute_name_in_use', message } }
		});
		await openBackends(page);

		await page.getByRole('button', { name: 'Rent GPU' }).click();
		const dialog = page.getByRole('dialog');
		await dialog.getByLabel(/Volume size/).fill('50');
		await dialog.getByLabel('Name').fill('Burst Pod');
		await dialog.getByRole('button', { name: 'Rent GPU' }).click();

		await expect(dialog.getByText(message)).toBeVisible();
		await expect(dialog).toBeVisible();
		await expect(dialog.getByRole('button', { name: 'Rent GPU' })).toBeEnabled();
	});

	test('Rent another confirms separate billing and shared storage, then adds a second row', async ({ page }) => {
		const mocks = await mockCompute(page);
		await openBackends(page);

		await chooseComputeAction(page, 'Pod Alpha', 'Rent another GPU');
		const dialog = page.getByRole('alertdialog');
		await expect(dialog.getByText(/billed separately/)).toBeVisible();
		await expect(dialog.getByText(/uses the same storage/)).toBeVisible();

		await screenshot(page, JOURNEY, 'rent-another-confirmation');

		await dialog.getByRole('button', { name: 'Rent another' }).click();
		await expect(dialog).toHaveCount(0);

		expect(mocks.calls.some((c) => c.path === '/row-a/clone')).toBe(true);
		await expect(rowOf(page, 'Pod Alpha 2').getByText('provisioning', { exact: true })).toBeVisible();
	});

	test('Stop and Terminate confirm, hit the right endpoint and update the badge', async ({ page }) => {
		const mocks = await mockCompute(page);
		await openBackends(page);

		await chooseComputeAction(page, 'Pod Alpha', 'Stop compute');
		await expect(page.getByRole('alertdialog').getByText(/Stop "Pod Alpha"/)).toBeVisible();
		await page.getByRole('alertdialog').getByRole('button', { name: 'Confirm' }).click();
		expect(mocks.calls.some((c) => c.path === '/row-a/stop')).toBe(true);
		await expect(rowOf(page, 'Pod Alpha').getByText('stopped', { exact: true })).toBeVisible();
		const stoppedMenu = await openComputeMenu(page, 'Pod Alpha');
		await expect(stoppedMenu.getByRole('menuitem', { name: 'Start compute' })).toBeVisible();
		await page.keyboard.press('Escape');

		await chooseComputeAction(page, 'Pod Beta', 'Terminate compute');
		await expect(page.getByRole('alertdialog').getByText(/Terminate "Pod Beta"/)).toBeVisible();
		await page.getByRole('alertdialog').getByRole('button', { name: 'Confirm' }).click();
		expect(mocks.calls.some((c) => c.path === '/row-b/terminate')).toBe(true);
		await expect(rowOf(page, 'Pod Beta').getByText('stopped')).toHaveCount(0);
		await expect(rowOf(page, 'Pod Beta').getByRole('button', { name: 'Compute actions' })).toHaveCount(0);
	});

	for (const viewport of [
		{ width: 1280, height: 720 },
		{ width: 1600, height: 900 }
	]) {
		test(`every row action stays inside the pane at ${viewport.width}x${viewport.height}`, async ({ page }) => {
			await page.setViewportSize(viewport);
			await mockCompute(page);
			await openBackends(page);

			for (const name of ['Pod Alpha', 'Plain Worker']) {
				const actions = rowOf(page, name).getByTestId('backend-row-actions');
				const controls = actions.getByRole('button');
				const count = await controls.count();
				expect(count, `${name} has row controls`).toBeGreaterThanOrEqual(3);
				for (let i = 0; i < count; i++) {
					const box = await controls.nth(i).boundingBox();
					expect(box, `${name} control ${i} is rendered`).not.toBeNull();
					expect(box!.x, `${name} control ${i} starts inside the viewport`).toBeGreaterThanOrEqual(0);
					expect(box!.x + box!.width, `${name} control ${i} ends inside the viewport`).toBeLessThanOrEqual(viewport.width);
				}
				await expect(controls.last()).toBeInViewport({ ratio: 1 });
			}

			const overflow = await page.evaluate(() => {
				const row = document.querySelector('[role="row"]');
				const offenders: string[] = [];
				let node: HTMLElement | null = row as HTMLElement | null;
				let scrollers = 0;
				while (node && node !== document.documentElement) {
					const overflowX = getComputedStyle(node).overflowX;
					if (overflowX !== 'visible' || node === row) {
						scrollers++;
						if (node.scrollWidth > node.clientWidth) offenders.push(`${node.tagName}.${node.className}: ${node.scrollWidth} > ${node.clientWidth}`);
					}
					node = node.parentElement;
				}
				return { offenders, scrollers, pageOverflow: document.documentElement.scrollWidth > document.documentElement.clientWidth };
			});
			expect(overflow.scrollers).toBeGreaterThan(1);
			expect(overflow.offenders, 'no pane or row scrolls sideways').toEqual([]);
			expect(overflow.pageOverflow).toBe(false);

			await screenshot(page, JOURNEY, `backends-list-${viewport.width}-after`);

			const menu = await openComputeMenu(page, 'Pod Alpha');
			const menuBox = await menu.boundingBox();
			expect(menuBox!.x).toBeGreaterThanOrEqual(0);
			expect(menuBox!.x + menuBox!.width).toBeLessThanOrEqual(viewport.width);
			await expect(menu.getByRole('menuitem', { name: 'Terminate compute' })).toBeVisible();
			await screenshot(page, JOURNEY, `backends-list-${viewport.width}-menu-open-after`);
		});
	}

	test('Generation settings send the auto-fetch switch and idle-stop minutes and reject bad minutes', async ({ page }) => {
		await loginAsOwner(page);
		await page.goto('/admin?tab=settings&view=generation');

		const toggle = page.getByRole('switch', { name: 'Remote GPUs fetch their own models' });
		const minutes = page.getByLabel('Stop idle rented compute');
		await expect(toggle).toBeVisible();
		await expect(minutes).toBeVisible();
		await screenshot(page, JOURNEY, 'generation-settings-panel');

		const save = page.getByRole('button', { name: /^Save/ });
		await expect(save).toBeDisabled();
		const original = await minutes.inputValue();

		await minutes.fill('-5');
		await minutes.blur();
		await expect(minutes).toHaveValue(original);
		await minutes.fill('');
		await minutes.blur();
		await expect(minutes).toHaveValue(original);
		await expect(save).toBeDisabled();

		const wasOn = await toggle.isChecked();
		await toggle.click();
		await minutes.fill('15');
		await minutes.blur();
		await expect(save).toBeEnabled();

		const [request] = await Promise.all([
			page.waitForRequest((r) => new URL(r.url()).pathname === '/api/settings' && r.method() === 'PUT'),
			save.click()
		]);
		const body = request.postDataJSON();
		expect(body['remote.auto_fetch_models']).toBe(!wasOn);
		expect(body['provisioning.idle_stop_minutes']).toBe(15);
		await expect(save).toBeDisabled();
	});
});
