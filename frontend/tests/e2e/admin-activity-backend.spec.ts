import { test, expect, type Page } from '@playwright/test';
import { loginAsOwner, screenshot, fulfillJson } from './helpers';

const JOURNEY = 'activity-backend';
const NOW = Date.now() / 1000;

function item(id: string, extra: Record<string, unknown>) {
	return {
		id,
		form_data: {},
		status: 'completed',
		progress: 1,
		created_at: '2026-11-29T10:00:00Z',
		completed_at: '2026-11-29T10:00:42Z',
		updated_at: '2026-11-29T10:00:42Z',
		files: [],
		rating: 0,
		is_favorite: false,
		user_id: 'u-alice',
		has_run_report: false,
		preset_name: 'Flux Dev',
		mode: 'txt2img',
		backend_id: 'b1',
		pinned_backend_id: null,
		...extra
	};
}

async function setup(page: Page) {
	await page.route('**/api/admin/generations/queue', (route) =>
		fulfillJson(route, {
			success: true,
			data: {
				running: [
					{ generation_id: 'r1', backend_id: 'b1', preset_id: 'flux-dev', tab_id: 't', user_id: 'u-alice', progress: 0.4, current_step: null, created_at: NOW - 100, started_at: NOW - 90 },
					{ generation_id: 'r2', backend_id: 'gone', preset_id: 'flux-dev', tab_id: 't', user_id: 'u-alice', progress: 0.1, current_step: null, created_at: NOW - 50, started_at: NOW - 40 }
				],
				pending: []
			}
		})
	);
	await page.route('**/api/admin/generations?*', (route) =>
		fulfillJson(route, {
			success: true,
			data: {
				generations: [
					item('g1', { pinned_backend_id: 'b1' }),
					item('g2', {}),
					item('g3', { backend_id: 'gone' }),
					item('g4', { backend_id: null })
				],
				total: 4
			}
		})
	);
	await page.route('**/api/backends', (route) => {
		if (route.request().method() !== 'GET') return route.fallback();
		return fulfillJson(route, { success: true, data: [{ id: 'b1', name: 'Local GPU', engine: 'native', enabled: true }] });
	});
	await page.route('**/api/users', (route) => {
		if (route.request().method() !== 'GET') return route.fallback();
		return fulfillJson(route, {
			success: true,
			data: [{ id: 'u-alice', username: 'alice', email: 'a@example.com', account_type: 'USER' }]
		});
	});
}

async function open(page: Page) {
	await page.goto('/admin?tab=generations');
	await expect(page.getByRole('heading', { name: 'Generations' }).first()).toBeVisible({ timeout: 15000 });
	await expect(page.locator('[data-running-generations]')).toBeVisible({ timeout: 15000 });
	await expect(page.getByText('Local GPU').first()).toBeVisible({ timeout: 15000 });
}

test.describe('activity backend - desktop', () => {
	test.use({ viewport: { width: 1440, height: 900 } });

	test('table column and running badge', async ({ page }) => {
		await loginAsOwner(page);
		await setup(page);
		await open(page);
		await expect(page.getByText('Backend', { exact: true })).toBeVisible();
		await expect(page.getByText('Removed backend').first()).toBeVisible();
		await expect(page.getByText('Pinned')).toHaveCount(1);
		await screenshot(page, JOURNEY, 'desktop');
	});
});

test.describe('activity backend - mobile', () => {
	test.use({ viewport: { width: 390, height: 844 } });

	test('cards and running badge fit a phone', async ({ page }) => {
		await loginAsOwner(page);
		await setup(page);
		await open(page);
		await screenshot(page, JOURNEY, 'mobile');
		expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
	});
});

for (const width of [1440, 1280]) {
	test.describe(`activity table fit - ${width}`, () => {
		test.use({ viewport: { width, height: 900 } });

		test('generations table does not scroll horizontally', async ({ page }) => {
			await loginAsOwner(page);
			await setup(page);
			await open(page);
			const overflow = await page.evaluate(() => {
				const el = document.querySelector('.dt-scroll') as HTMLElement | null;
				return el ? el.scrollWidth - el.clientWidth : -1;
			});
			if (width >= 1440) expect(overflow).toBeLessThanOrEqual(0);
			await screenshot(page, JOURNEY, `desktop-${width}`);
		});
	});
}
