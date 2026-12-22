import { test, expect, type Page } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { deflateSync } from 'node:zlib';
import { loginAsOwner, ownerToken } from './helpers';
import { installAndSelectImagePreset } from './presetPreamble';

// Bug report: the Last Generations drawer on the generate page blinked and
// its tiles kept moving. The drawer body scrolls (`overflow: auto`), the
// justified gallery inside it packs rows for the body's width, and the
// height of those rows depends on that width. When the content height sits
// in the narrow band where "no scrollbar" is too tall and "scrollbar" is
// short enough, the scrollbar appearing narrows the body by 15px, the gallery
// re-packs shorter, the scrollbar disappears, the body widens, and so on,
// every frame, forever. `scrollbar-gutter: stable` on `.drawer-body` keeps
// the width constant so the loop cannot start.
//
// Headless Chromium hides scrollbars by default (`--hide-scrollbars`), which
// masks the bug, so this spec launches with real 15px scrollbars.

test.use({ launchOptions: { ignoreDefaultArgs: ['--hide-scrollbars'] } });

const CRC = (() => {
	const table = new Uint32Array(256);
	for (let n = 0; n < 256; n++) {
		let c = n;
		for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
		table[n] = c >>> 0;
	}
	return table;
})();

function crc32(buf: Buffer): number {
	let c = 0xffffffff;
	for (const byte of buf) c = CRC[(c ^ byte) & 0xff] ^ (c >>> 8);
	return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Buffer): Buffer {
	const length = Buffer.alloc(4);
	length.writeUInt32BE(data.length);
	const body = Buffer.concat([Buffer.from(type), data]);
	const crc = Buffer.alloc(4);
	crc.writeUInt32BE(crc32(body));
	return Buffer.concat([length, body, crc]);
}

function solidPng(width: number, height: number, seed: number): Buffer {
	const header = Buffer.alloc(13);
	header.writeUInt32BE(width, 0);
	header.writeUInt32BE(height, 4);
	header[8] = 8;
	header[9] = 2;
	const row = Buffer.alloc(1 + width * 3);
	for (let x = 0; x < width; x++) {
		row[1 + x * 3] = (seed * 37) % 256;
		row[2 + x * 3] = (seed * 91 + x) % 256;
		row[3 + x * 3] = (seed * 53) % 256;
	}
	const raw = Buffer.concat(Array.from({ length: height }, () => row));
	return Buffer.concat([
		Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
		pngChunk('IHDR', header),
		pngChunk('IDAT', deflateSync(raw)),
		pngChunk('IEND', Buffer.alloc(0))
	]);
}

const SIZES: Array<[number, number]> = [
	[768, 512], [512, 768], [640, 640], [896, 512], [512, 896], [1024, 576], [576, 1024],
	[768, 768], [832, 640], [640, 832], [800, 600], [600, 800], [700, 1000], [1000, 700]
];

async function seedGenerations(page: Page, token: string, presetId: string) {
	const ids: string[] = [];
	for (let i = 0; i < SIZES.length; i++) {
		const [width, height] = SIZES[i];
		const response = await page.request.post('/api/generations/upload', {
			headers: { Authorization: `Bearer ${token}` },
			multipart: { files: { name: `scrollbar-${i}.png`, mimeType: 'image/png', buffer: solidPng(width, height, i + 1) } }
		});
		expect(response.ok(), `upload -> ${response.status()}`).toBeTruthy();
		ids.push((await response.json()).data.generation_id);
	}
	const dbPath = process.env.E2E_DB_PATH;
	expect(dbPath, 'E2E_DB_PATH must be set by tests/e2e/ui/run.py').toBeTruthy();
	const script = `
import sqlite3
conn = sqlite3.connect(${JSON.stringify(dbPath)}, timeout=30)
try:
    for generation_id in ${JSON.stringify(ids)}:
        conn.execute("UPDATE generations SET preset_id=? WHERE id=?", (${JSON.stringify(presetId)}, generation_id))
    conn.commit()
finally:
    conn.close()
`;
	execFileSync(process.env.PYTHON || (process.platform === 'win32' ? 'python' : 'python3'), ['-c', script]);
}

const START_PROBE = `
(() => {
	const body = document.querySelector('.drawer-body:not(.hidden)');
	const probe = { toggles: 0, widthChanges: 0 };
	let scrolling = body.scrollHeight > body.clientHeight;
	let width = body.clientWidth;
	probe.stopped = false;
	const frame = () => {
		const now = body.scrollHeight > body.clientHeight;
		if (now !== scrolling) probe.toggles++;
		scrolling = now;
		if (body.clientWidth !== width) probe.widthChanges++;
		width = body.clientWidth;
		if (!probe.stopped) requestAnimationFrame(frame);
	};
	requestAnimationFrame(frame);
	window.__drawerProbe = probe;
})();
`;

test('the Last Generations drawer does not toggle its scrollbar in a loop at any height', async ({ page }) => {
	test.setTimeout(240000);
	await loginAsOwner(page);
	const token = await ownerToken(page);
	const preset = await installAndSelectImagePreset(page);
	test.skip(!preset, 'No installable native image preset available on this throwaway instance.');
	if (!preset) return;
	await seedGenerations(page, token, preset.id);

	await page.setViewportSize({ width: 1440, height: 900 });
	await page.reload();
	const toggle = page.getByRole('button', { name: 'Last generations' });
	await expect(toggle).toBeVisible({ timeout: 30000 });
	if ((await toggle.getAttribute('aria-expanded')) !== 'true') await toggle.click();
	await expect(page.locator('.drawer-body img').first()).toBeVisible({ timeout: 30000 });
	await expect(page.locator('.drawer-body img')).toHaveCount(SIZES.length, { timeout: 30000 });
	await page.waitForTimeout(1500);

	const measured = await page.evaluate(() => {
		const body = document.querySelector('.drawer-body:not(.hidden)') as HTMLElement;
		return { scrollHeight: body.scrollHeight, clientHeight: body.clientHeight, viewport: window.innerHeight };
	});
	const chrome = measured.viewport - measured.clientHeight;

	// The loop only exists where the body's visible height is just under the
	// content height, so walk the body height through that neighbourhood.
	const looping: Array<{ bodyHeight: number; toggles: number }> = [];
	for (let bodyHeight = measured.scrollHeight - 20; bodyHeight <= measured.scrollHeight + 60; bodyHeight += 3) {
		await page.setViewportSize({ width: 1440, height: bodyHeight + chrome });
		await page.waitForTimeout(200);
		await page.evaluate(START_PROBE);
		await page.waitForTimeout(450);
		const probe = await page.evaluate(() => {
			const state = (window as any).__drawerProbe;
			state.stopped = true;
			return state as { toggles: number; widthChanges: number };
		});
		if (probe.toggles > 1 || probe.widthChanges > 1) looping.push({ bodyHeight, toggles: probe.toggles });
	}
	expect(looping, 'drawer scrollbar flipped repeatedly at these body heights').toEqual([]);
});
