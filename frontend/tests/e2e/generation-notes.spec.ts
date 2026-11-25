import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test, expect, type Page, type Route, type WebSocketRoute } from '@playwright/test';
import { loginAsOwner, screenshot } from './helpers';

const JOURNEY = 'generation-notes';
const GEN = '01NOTESGEN000000000000001';
const VIDEO_GEN = '01NOTESVID000000000000001';
const LIB_ITEM = 'lib-notes-1';
const NOW = '2026-11-20T10:00:00Z';
const WEBM = readFileSync(join(process.cwd(), 'tests', 'e2e', 'fixtures', 'preset-cover.webm'));

function art(label: string, hue: number, w: number, h: number): string {
	return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="hsl(${hue},55%,22%)"/><stop offset="1" stop-color="hsl(${(hue + 60) % 360},60%,38%)"/></linearGradient></defs>
<rect width="${w}" height="${h}" fill="url(#g)"/>
<circle cx="${w * 0.5}" cy="${h * 0.62}" r="${w * 0.24}" fill="hsl(${hue},70%,60%)" opacity="0.85"/>
<circle cx="${w * 0.72}" cy="${h * 0.26}" r="${w * 0.12}" fill="hsl(${(hue + 30) % 360},60%,75%)" opacity="0.8"/>
<text x="${w * 0.06}" y="${h * 0.08}" font-size="${w * 0.06}" fill="white" font-family="monospace">${label}</text></svg>`;
}

type Json = Record<string, any>;

function note(id: string, number: number, over: Json = {}): Json {
	return {
		id,
		number,
		target: { kind: 'output', output_id: 'f1', generation_id: GEN, output_index: 0, media_type: 'image' },
		status: 'open',
		resolved_by: null,
		resolved_by_label: null,
		resolved_at: null,
		text: `Note ${id}`,
		tags: [],
		pin: null,
		time: null,
		origin: 'ui',
		origin_label: null,
		message_count: 0,
		unread_count: 0,
		has_unread_reply: false,
		linked_generation_ids: [],
		last_activity_at: NOW,
		created_at: NOW,
		updated_at: NOW,
		...over
	};
}

function counts(notes: Json[]) {
	const open = notes.filter((n) => n.status === 'open').length;
	return { open, resolved: notes.length - open, total: notes.length, unread: notes.filter((n) => n.unread_count > 0).length };
}

function imageGeneration() {
	return {
		id: GEN,
		preset_id: 'p/image',
		preset_name: 'Alchemist at the bench',
		mode: 'text_to_image',
		form_data: {},
		status: 'completed',
		progress: 1,
		created_at: NOW,
		completed_at: NOW,
		updated_at: NOW,
		rating: 0,
		is_favorite: false,
		tags: [],
		segments: [],
		files: [
			{ id: 'f1', file_path: 'e2e/one.png', file_type: 'image', is_final: true, created_at: NOW, width: 1024, height: 1792 },
			{ id: 'f2', file_path: 'e2e/two.png', file_type: 'image', is_final: true, created_at: NOW, width: 1024, height: 1792 }
		]
	};
}

function videoGeneration() {
	return {
		...imageGeneration(),
		id: VIDEO_GEN,
		preset_name: 'Wine bar push-in',
		files: [{ id: 'v1', file_path: 'e2e/clip.webm', file_type: 'video', is_final: true, created_at: NOW, width: 320, height: 180, duration_seconds: 2, fps: 24 }]
	};
}

interface Fake {
	notes: Json[];
	videoNotes: Json[];
	libraryNotes: Json[];
	posted: Json[];
	patched: Json[];
	messages: Json[];
	historyQueries: string[];
}

function seed(): Fake {
	return {
		notes: [
			note('n1', 1, {
				text: 'Face is soft and the right eye is smudged. Skin looks waxy next to the flask.',
				tags: ['faces'],
				pin: { kind: 'box', x: 0.62, y: 0.18, w: 0.16, h: 0.17 },
				message_count: 2,
				unread_count: 2,
				has_unread_reply: true
			}),
			note('n2', 2, { text: 'Gears inside the flask fuse into one blob.', tags: ['artifacts'], pin: { kind: 'point', x: 0.5, y: 0.7 } }),
			note('n4', 3, { status: 'resolved', text: 'Cork is cropped at the top edge.', tags: ['composition'], linked_generation_ids: ['9c21e0aaaa'], message_count: 3 }),
			note('n5', 1, {
				target: { kind: 'output', output_id: 'f2', generation_id: GEN, output_index: 1, media_type: 'image' },
				text: 'Liquid reads cyan, the preset is meant to be warm amber.',
				tags: ['colour'],
				pin: { kind: 'point', x: 0.4, y: 0.55 }
			})
		],
		videoNotes: [
			note('v-n1', 1, {
				target: { kind: 'output', output_id: 'v1', generation_id: VIDEO_GEN, output_index: 0, media_type: 'video' },
				text: 'The blink reads as a glitch.',
				tags: ['faces', 'motion'],
				time: { start_ms: 500, end_ms: 500 }
			}),
			note('v-n2', 2, {
				target: { kind: 'output', output_id: 'v1', generation_id: VIDEO_GEN, output_index: 0, media_type: 'video' },
				text: 'Hand morphs, the fingers merge into the chin.',
				tags: ['hands', 'motion'],
				pin: { kind: 'box', x: 0.35, y: 0.4, w: 0.2, h: 0.2 },
				time: { start_ms: 800, end_ms: 1400 },
				unread_count: 1,
				has_unread_reply: true,
				message_count: 1
			}),
			note('v-n3', 3, {
				target: { kind: 'output', output_id: 'v1', generation_id: VIDEO_GEN, output_index: 0, media_type: 'video' },
				text: 'Background shelves flicker for the last half second.',
				tags: ['artifacts'],
				time: { start_ms: 1500, end_ms: 2000 },
				origin: 'mcp',
				origin_label: 'Claude Desktop'
			})
		],
		libraryNotes: [
			note('l-n1', 1, {
				target: { kind: 'output', output_id: 'f1', generation_id: GEN, output_index: 1, media_type: 'image', from_generation_id: GEN },
				text: 'Liquid reads cyan.',
				tags: ['colour'],
				pin: { kind: 'point', x: 0.4, y: 0.55 }
			}),
			note('l-n2', 2, {
				target: { kind: 'library_item', library_item_id: LIB_ITEM, media_type: 'image' },
				text: 'Crop the top before printing.',
				pin: { kind: 'box', x: 0.1, y: 0.05, w: 0.5, h: 0.2 }
			})
		],
		posted: [],
		patched: [],
		messages: [],
		historyQueries: []
	};
}

function thread(n: Json, extra: Json[] = []): Json {
	const messages =
		n.id === 'n1'
			? [
					{
						id: 'm1',
						note_id: 'n1',
						author: 'mcp',
						kind: 'message',
						text: 'Confirmed. Reran with a stronger negative prompt and steps raised from 20 to 28.',
						origin_label: 'Claude Desktop',
						follow_up_generation_id: '9c21e0aaaa',
						follow_up: { generation_id: '9c21e0aaaa', status: 'completed', available: true, thumbnail_url: null },
						read: false,
						created_at: NOW
					}
				]
			: [];
	return { ...n, number: n.id === 'l-n2' ? 1 : n.number, thread: [...messages, ...extra] };
}

async function mock(page: Page, fake: Fake) {
	const ok = (route: Route, data: unknown) => route.fulfill({ json: { success: true, data } });
	await generationImageRoutes(page);

	const findNote = (id: string) => [...fake.notes, ...fake.videoNotes, ...fake.libraryNotes].find((n) => n.id === id);

	await page.route('**/api/generations/**', async (route) => {
		const url = new URL(route.request().url());
		const path = url.pathname;
		const method = route.request().method();
		const gens = [imageGeneration(), videoGeneration()].map((g) => {
			const list = g.id === GEN ? fake.notes : fake.videoNotes;
			return { ...g, notes_open: list.filter((n) => n.status === 'open').length, notes_total: list.length, has_unread_reply: list.some((n) => n.unread_count > 0) };
		});
		if (path === '/api/generations/history') {
			fake.historyQueries.push(url.search);
			const only = url.searchParams.get('has_open_notes') === 'true' ? gens.filter((g) => g.notes_open > 0) : gens;
			return ok(route, { generations: only, total: only.length });
		}
		if (path === '/api/generations/history/facets') return ok(route, { modes: [], presets: [], models: [], notes: { open_generations: 2 } });
		const byId = path.match(/^\/api\/generations\/history\/([^/]+)$/);
		if (byId) return ok(route, gens.find((g) => g.id === byId[1]));
		if (/\/params\/\d+$/.test(path)) return ok(route, { parameters: { seed: 4211984, steps: 28 }, models: [] });
		const listNotes = path.match(/^\/api\/generations\/([^/]+)\/notes$/);
		if (listNotes && method === 'GET') {
			const id = listNotes[1];
			const list = id === GEN ? fake.notes : fake.videoNotes;
			const groups = id === GEN ? [['f1', 0], ['f2', 1]] : [['v1', 0]];
			return ok(route, {
				generation_id: id,
				counts: counts(list),
				outputs: groups.map(([outputId, index]) => {
					const notes = list.filter((n) => n.target.output_id === outputId);
					return {
						output_id: outputId,
						output_index: index,
						media_type: id === GEN ? 'image' : 'video',
						thumbnail_url: null,
						counts: counts(notes),
						notes
					};
				})
			});
		}
		return route.fallback();
	});

	await page.route('**/api/outputs/*/notes', async (route) => {
		if (route.request().method() !== 'POST') return route.fallback();
		const body = route.request().postDataJSON();
		fake.posted.push(body);
		const outputId = new URL(route.request().url()).pathname.split('/')[3];
		const created = note(`new-${fake.posted.length}`, fake.notes.filter((n) => n.target.output_id === outputId).length + 1, {
			target: { kind: 'output', output_id: outputId, generation_id: GEN, output_index: outputId === 'f2' ? 1 : 0, media_type: 'image' },
			text: body.text,
			tags: body.tags ?? [],
			pin: body.pin ?? null
		});
		fake.notes.push(created);
		return ok(route, thread(created));
	});

	await page.route('**/api/notes/tags', (route) =>
		ok(route, [
			{ key: 'faces', label: 'Faces', scope: 'all', position: 0 },
			{ key: 'hands', label: 'Hands', scope: 'all', position: 1 },
			{ key: 'artifacts', label: 'Artifacts', scope: 'all', position: 2 },
			{ key: 'prompt_ignored', label: 'Prompt ignored', scope: 'all', position: 3 },
			{ key: 'composition', label: 'Composition', scope: 'all', position: 4 },
			{ key: 'colour', label: 'Colour', scope: 'all', position: 5 },
			{ key: 'motion', label: 'Motion / temporal', scope: 'video', position: 6 }
		])
	);

	await page.route(/\/api\/notes\/[^/]+(\/messages|\/read)?$/, async (route) => {
		const url = new URL(route.request().url());
		const parts = url.pathname.split('/');
		const id = parts[3];
		const tail = parts[4];
		const target = findNote(id);
		if (!target) return route.fallback();
		const method = route.request().method();
		if (tail === 'read') {
			target.unread_count = 0;
			target.has_unread_reply = false;
			return ok(route, { note_id: id, unread_count: 0 });
		}
		if (tail === 'messages') {
			const body = route.request().postDataJSON();
			fake.messages.push({ id, ...body });
			target.message_count += 1;
			return ok(route, { id: 'm-new', note_id: id, author: 'user', kind: 'message', text: body.text, origin_label: null, follow_up_generation_id: null, follow_up: null, read: true, created_at: NOW });
		}
		if (method === 'PATCH') {
			const body = route.request().postDataJSON();
			fake.patched.push({ id, ...body });
			Object.assign(target, body);
			return ok(route, thread(target));
		}
		return ok(route, thread(target));
	});

	await page.route(/\/api\/library\/items\/[^/]+\/notes$/, (route) =>
		ok(route, { library_item_id: LIB_ITEM, source: { generation_id: GEN, output_id: 'f1' }, counts: counts(fake.libraryNotes), notes: fake.libraryNotes })
	);
	await page.route(/\/api\/library\/items(\?.*)?$/, (route) =>
		ok(route, {
			items: [
				{
					id: LIB_ITEM,
					filename: `${LIB_ITEM}.png`,
					original_filename: 'flask.png',
					media_type: 'image',
					mime_type: 'image/png',
					url: '/api/media/uploads/lib.png',
					thumbnail_medium: '/api/media/uploads/lib.png',
					width: 1024,
					height: 1792,
					size: 2411520,
					tags: [],
					is_favorite: false,
					created_at: NOW,
					source_generation_id: GEN,
					source_output_id: 'f1',
					notes_open: 2,
					notes_total: 2,
					has_unread_reply: false
				}
			],
			total: 1,
			limit: 24,
			offset: 0
		})
	);
	await page.route(/\/api\/library\/facets(\?.*)?$/, (route) => ok(route, { media_types: { image: 1 }, has_open_notes: 1 }));
	await page.route(/\/api\/collections\/?(\?.*)?$/, (route) => ok(route, { collections: [], smart_counts: { all: 1, favorites: 0, unsorted: 1 } }));
}

async function generationImageRoutes(page: Page) {
	await page.route('**/api/media/generations/**', async (route) => {
		const url = route.request().url();
		if (url.endsWith('.webm')) {
			const range = /bytes=(\d*)-(\d*)/.exec(route.request().headers()['range'] ?? '');
			if (!range) return route.fulfill({ body: WEBM, contentType: 'video/webm', headers: { 'accept-ranges': 'bytes' } });
			const start = range[1] ? Number(range[1]) : 0;
			const end = range[2] ? Math.min(Number(range[2]), WEBM.length - 1) : WEBM.length - 1;
			return route.fulfill({
				status: 206,
				body: WEBM.subarray(start, end + 1),
				contentType: 'video/webm',
				headers: { 'accept-ranges': 'bytes', 'content-range': `bytes ${start}-${end}/${WEBM.length}` }
			});
		}
		const hue = url.includes('two') ? 150 : 215;
		return route.fulfill({ body: art(url.includes('two') ? 'output 2' : 'output 1', hue, 1024, 1792), contentType: 'image/svg+xml' });
	});
	await page.route('**/api/media/uploads/**', (route) => route.fulfill({ body: art('library', 215, 1024, 1792), contentType: 'image/svg+xml' }));
}

async function openDetails(page: Page, generationId: string) {
	await loginAsOwner(page);
	await page.goto(`/history?generation=${generationId}`);
	await page.waitForLoadState('networkidle');
	await expect(page.locator('[data-details-window]')).toBeVisible({ timeout: 15000 });
}

const stage = (page: Page) => page.locator('[data-details-stage]');
const panel = (page: Page) => page.locator('[data-notes-panel]');

test.describe('generation notes at desktop width', () => {
	test.use({ viewport: { width: 1440, height: 900 } });

	test('shows notes grouped per output with pins on the stage, and adds a boxed note', async ({ page }) => {
		const fake = seed();
		await mock(page, fake);
		await openDetails(page, GEN);

		await expect(page.locator('[data-notes-toggle]')).toContainText('Notes');
		await expect(page.locator('[data-notes-toggle]')).toContainText('4');
		await expect(page.locator('[data-notes-toggle] [data-notes-unread]')).toBeVisible();
		await expect(panel(page).locator('[data-notes-eyebrow]')).toHaveText('3 open · 1 resolved');
		await expect(panel(page).locator('[data-note-group]')).toHaveCount(2);
		await expect(panel(page).locator('[data-note-group="0"]')).toContainText('viewing');
		await expect(panel(page).locator('[data-note-new]')).toContainText('2 new from Claude');
		await expect(stage(page).locator('[data-pin-marker="n1"]')).toBeVisible();
		await expect(stage(page).locator('[data-pin-marker="n2"]')).toBeVisible();
		await expect(stage(page).locator('[data-pin-marker="n5"]')).toHaveCount(0);
		await expect(panel(page).locator('[data-note-row="n1"]')).toHaveAttribute('data-selected', 'true');
		await expect(stage(page).locator('[data-pin-marker="n1"]')).toHaveAttribute('aria-pressed', 'true');
		const eye = stage(page).locator('[data-pin-toolbar]').getByRole('button', { name: 'Hide pins' });
		await expect(eye).toBeVisible();
		await expect(eye.locator('svg')).toHaveCount(1);
		await eye.click();
		await expect(stage(page).locator('[data-pin-marker]')).toHaveCount(0);
		await stage(page).locator('[data-pin-toolbar]').getByRole('button', { name: 'Show pins' }).click();
		await expect(stage(page).locator('[data-pin-marker="n1"]')).toBeVisible();
		await expect(page.locator('[data-details-info] [data-details-panel]')).toHaveCount(0);
		const column = (await page.locator('[data-details-info]').boundingBox())!;
		const noteCard = (await panel(page).locator('[data-notes-list]').boundingBox())!;
		expect(column.y + column.height - (noteCard.y + noteCard.height)).toBeLessThan(20);
		await screenshot(page, JOURNEY, '01-details-1440');

		await panel(page).locator('[data-note-add]').click();
		await expect(page.locator('[data-note-composer]')).toBeVisible();
		await page.getByRole('button', { name: 'Box', exact: true }).click();

		const capture = stage(page).locator('[data-pin-capture]');
		const box = (await capture.boundingBox())!;
		await page.mouse.move(box.x + box.width * 0.2, box.y + box.height * 0.1);
		await page.mouse.down();
		await page.mouse.move(box.x + box.width * 0.45, box.y + box.height * 0.25, { steps: 6 });
		await page.mouse.up();
		await expect(stage(page).locator('[data-pin-draft="box"]')).toBeVisible();
		await expect(page.locator('[data-note-pin-summary]')).toContainText('Box');

		await page.locator('[data-note-tag="artifacts"]').click();
		await page.locator('[data-note-text]').fill('The smoke ribbon breaks into hard stripes near the top.');
		await screenshot(page, JOURNEY, '02-composer-1440');
		await page.locator('[data-note-submit]').click();

		await expect.poll(() => fake.posted.length).toBe(1);
		expect(fake.posted[0]).toMatchObject({ text: 'The smoke ribbon breaks into hard stripes near the top.', tags: ['artifacts'], time: null });
		expect(fake.posted[0].pin.kind).toBe('box');
		expect(fake.posted[0].pin.w).toBeGreaterThan(0.2);
		await expect(page.locator('[data-note-composer]')).toHaveCount(0);
		await expect(panel(page).locator('[data-note-row="new-1"]')).toBeVisible();
		await expect(stage(page).locator('[data-pin-marker="new-1"]')).toBeVisible();
	});

	test('notes mode hides the Parameters card and the toggle brings it back', async ({ page }) => {
		await mock(page, seed());
		await openDetails(page, GEN);
		await expect(panel(page)).toBeVisible();
		await expect(page.locator('[data-details-info] [data-details-panel]')).toHaveCount(0);
		await page.locator('[data-notes-toggle]').click();
		await expect(panel(page)).toHaveCount(0);
		await expect(page.locator('[data-details-info] [data-details-panel]')).toBeVisible();
		await page.locator('[data-notes-toggle]').click();
		await expect(page.locator('[data-details-info] [data-details-panel]')).toHaveCount(0);
	});

	test('cancels the composer with Escape and keeps the modal open', async ({ page }) => {
		await mock(page, seed());
		await openDetails(page, GEN);
		await panel(page).locator('[data-note-add]').click();
		await expect(page.locator('[data-pin-capture]')).toBeVisible();
		await page.keyboard.press('Escape');
		await expect(page.locator('[data-note-composer]')).toHaveCount(0);
		await expect(page.locator('[data-details-window]')).toBeVisible();
	});

	test('opens a thread, replies and resolves it', async ({ page }) => {
		const fake = seed();
		await mock(page, fake);
		await openDetails(page, GEN);

		await panel(page).locator('[data-note-row="n1"]').getByRole('button', { name: 'Note 1', exact: true }).click();
		await expect(panel(page).locator('[data-note-row="n1"]')).toHaveAttribute('data-selected', 'true');
		await panel(page).locator('[data-note-new]').click();

		await expect(panel(page).locator('[data-note-thread]')).toBeVisible();
		await expect(panel(page).locator('[data-thread-origin]')).toContainText('via MCP · Claude Desktop');
		await expect(panel(page).locator('[data-note-rerun="9c21e0aaaa"]')).toContainText('gen 9c21e0');
		await expect.poll(() => fake.notes[0].unread_count).toBe(0);
		await screenshot(page, JOURNEY, '03-thread-1440');

		await page.locator('[data-note-reply]').fill('Looks right now, thanks.');
		await page.locator('[data-note-send]').click();
		await expect.poll(() => fake.messages.length).toBe(1);
		expect(fake.messages[0]).toMatchObject({ id: 'n1', text: 'Looks right now, thanks.' });

		await page.locator('[data-note-resolve]').click();
		await expect.poll(() => fake.patched.length).toBe(1);
		expect(fake.patched[0]).toMatchObject({ id: 'n1', status: 'resolved' });
		await expect(page.locator('[data-note-status="resolved"]')).toBeVisible();
		await expect(page.locator('[data-note-reopen]')).toBeVisible();

		await page.locator('[data-note-back]').click();
		await expect(panel(page).locator('[data-notes-eyebrow]')).toHaveText('2 open · 2 resolved');
	});

	test('switches the stage to another output from the grouped list', async ({ page }) => {
		await mock(page, seed());
		await openDetails(page, GEN);
		await panel(page).locator('[data-note-group="1"]').click();
		await expect(panel(page).locator('[data-note-group="1"]')).toContainText('viewing');
		await expect(stage(page).locator('[data-pin-marker="n5"]')).toBeVisible();
		await expect(stage(page).locator('[data-pin-marker="n1"]')).toHaveCount(0);
	});

	test('selecting a note of another output switches the stage and keeps the selection and thread', async ({ page }) => {
		await mock(page, seed());
		await openDetails(page, GEN);
		const row = panel(page).locator('[data-note-row="n5"]');
		await row.getByRole('button', { name: 'Note 1', exact: true }).click();
		await expect(panel(page).locator('[data-note-group="1"]')).toContainText('viewing');
		await expect(stage(page).locator('[data-pin-marker="n5"]')).toBeVisible();
		await expect(row).toHaveAttribute('data-selected', 'true');
		await row.getByText('Liquid reads cyan').click();
		await expect(panel(page).locator('[data-note-thread]')).toBeVisible();
		await expect(panel(page).locator('[data-note-thread]')).toContainText('Liquid reads cyan');
		await expect(panel(page).locator('[data-note-group="1"]')).toHaveCount(0);
		await expect(stage(page).locator('[data-pin-marker="n5"]')).toHaveAttribute('aria-pressed', 'true');
	});

	test('video notes show a seconds timeline; a marker seeks and shows the pin on the frame', async ({ page }) => {
		const fake = seed();
		await mock(page, fake);
		await openDetails(page, VIDEO_GEN);

		const timeline = page.locator('[data-video-timeline]');
		await expect(timeline).toBeVisible({ timeout: 15000 });
		await expect(timeline.locator('[data-timeline-clock]')).toHaveText('0.0s / 2.0s');
		await expect(timeline).toContainText('snaps to 24 fps · 0.1s');
		await expect(timeline.locator('[data-timeline-marker]')).toHaveCount(3);
		await expect(stage(page).locator('[data-pin-marker="v-n2"]')).toHaveCount(0);

		await timeline.locator('[data-timeline-marker="v-n2"]').click();
		await expect(timeline.locator('[data-timeline-clock]')).toHaveText('0.8s / 2.0s');
		await expect(stage(page).locator('[data-pin-marker="v-n2"]')).toBeVisible();
		await expect(stage(page).locator('[data-pin-label]')).toContainText('0.8s–1.4s');
		await expect(timeline.locator('[data-timeline-handle]')).toHaveCount(2);
		const row = panel(page).locator('[data-note-row="v-n2"]');
		const badgeBox = (await row.locator('[class*="uppercase"]').first().boundingBox())!;
		const tagBox = (await row.locator('span', { hasText: 'Hands' }).first().boundingBox())!;
		expect(Math.abs(badgeBox.y - tagBox.y)).toBeLessThan(8);
		const rowBox = (await row.boundingBox())!;
		expect(badgeBox.x + badgeBox.width).toBeGreaterThan(rowBox.x + rowBox.width - 24);
		await screenshot(page, JOURNEY, '04-video-timeline-1440');

		await timeline.locator('[data-timeline-track]').focus();
		await page.keyboard.press('ArrowRight');
		await expect(timeline.locator('[data-timeline-clock]')).toHaveText('0.9s / 2.0s');

		await timeline.locator('[data-note-at-playhead]').click();
		await expect(page.locator('[data-note-composer]')).toBeVisible();
		await expect(page.locator('[data-note-time-summary]')).toContainText('0.9s');
		await page.locator('[data-note-text]').fill('Fingers fuse at this frame.');
		await page.locator('[data-note-submit]').click();
		await expect.poll(() => fake.posted.length).toBe(1);
		expect(fake.posted[0].time).toEqual({ start_ms: 900, end_ms: 900 });
	});

	test('History filters to generations with open notes and shows tile badges', async ({ page }) => {
		const fake = seed();
		await mock(page, fake);
		await loginAsOwner(page);
		await page.goto('/history');
		await page.waitForLoadState('networkidle');

		const badges = page.locator('[data-note-badge]');
		await expect(badges.first()).toBeVisible({ timeout: 15000 });
		await expect(page.locator('[data-note-reply-badge]').first()).toBeVisible();
		await screenshot(page, JOURNEY, '05-history-badges-1440');

		const toggle = page.locator('[data-history-notes-filter]');
		await expect(toggle).toContainText('Has open notes');
		await toggle.click();
		await expect.poll(() => fake.historyQueries.some((q) => q.includes('has_open_notes=true'))).toBe(true);
		await expect(page.locator('[data-history-notes-summary]')).toContainText('Showing generations with open notes');
		await screenshot(page, JOURNEY, '06-history-filter-1440');

		await page.locator('[data-history-notes-summary]').getByRole('button', { name: 'Clear filter' }).click();
		await expect(page.locator('[data-history-notes-summary]')).toHaveCount(0);
	});

	test('History opens filtered from the has_open_notes deep link', async ({ page }) => {
		const fake = seed();
		await mock(page, fake);
		await loginAsOwner(page);
		await page.goto('/history?has_open_notes=1');
		await page.waitForLoadState('networkidle');
		await expect.poll(() => fake.historyQueries.some((q) => q.includes('has_open_notes=true'))).toBe(true);
		await expect(page.locator('[data-history-notes-filter]')).toHaveAttribute('aria-pressed', 'true');
		await expect(page.locator('[data-history-notes-summary]')).toBeVisible();
	});

	test('a note_changed push refreshes an open notes panel and the History tiles', async ({ page }) => {
		const fake = seed();
		let socket: WebSocketRoute | null = null;
		await page.routeWebSocket(/\/ws\/notifications/, (ws) => {
			socket = ws;
		});
		await mock(page, fake);
		await openDetails(page, GEN);
		await expect(panel(page).locator('[data-note-row]')).toHaveCount(4);
		await expect.poll(() => socket !== null).toBe(true);
		const before = fake.historyQueries.length;
		fake.notes.push(note('n9', 4, { text: 'Added by Claude', origin: 'mcp', origin_label: 'Claude Desktop' }));
		socket!.send(
			JSON.stringify({ type: 'note_changed', change: 'created', note_id: 'n9', generation_id: GEN, output_id: 'f1', library_item_id: null, origin: 'mcp' })
		);
		await expect(panel(page).locator('[data-note-row="n9"]')).toBeVisible();
		await expect(page.locator('[data-notes-toggle]')).toContainText('5');
		await expect.poll(() => fake.historyQueries.length).toBeGreaterThan(before);
	});

	test('the thread header and the pin use the list number, not the per-target one', async ({ page }) => {
		await mock(page, seed());
		await loginAsOwner(page);
		await page.goto('/library');
		await page.waitForLoadState('networkidle');
		await page.locator('[data-library-card-body]').first().click();
		const row = panel(page).locator('[data-note-row="l-n2"]');
		await expect(stage(page).locator('[data-pin-marker="l-n2"]')).toHaveText('2');
		await row.getByRole('button', { name: 'Note 2', exact: true }).click();
		await row.getByRole('button', { name: 'Note 2', exact: true }).click();
		await row.locator('button').nth(1).click();
		await expect(panel(page).locator('[data-note-thread]')).toContainText(/note 2 ·/i);
	});

	test('Library viewer groups the source output notes and the item own notes', async ({ page }) => {
		await mock(page, seed());
		await loginAsOwner(page);
		await page.goto('/library');
		await page.waitForLoadState('networkidle');
		await expect(page.locator('[data-library-card] [data-note-badge]').first()).toBeVisible({ timeout: 15000 });
		await page.locator('[data-library-card-body]').first().click();

		const groups = panel(page).locator('[data-note-group]');
		await expect(groups).toHaveCount(2);
		await expect(groups.nth(0)).toContainText('From generation 01NOTESG · output 2');
		await expect(groups.nth(1)).toContainText('This library item');
		await expect(stage(page).locator('[data-pin-marker="l-n2"]')).toBeVisible();
		await expect(page.locator('[data-details-info] [data-details-section]')).toHaveCount(0);
		await screenshot(page, JOURNEY, '07-library-viewer-1440');
		await page.locator('[data-notes-toggle]').click();
		await expect(page.locator('[data-details-info] [data-details-section="library-file"]')).toBeVisible();
	});
});

test.describe('generation notes on a phone', () => {
	test.use({ viewport: { width: 390, height: 844 } });

	test('stacks the stage above the notes and the composer below it', async ({ page }) => {
		await mock(page, seed());
		await openDetails(page, GEN);
		await expect(page.locator('[data-notes-toggle]')).toBeVisible();
		await expect(panel(page)).toBeVisible();
		await screenshot(page, JOURNEY, '08-phone-details-390');

		await panel(page).locator('[data-note-add]').click();
		await expect(page.locator('[data-note-composer]')).toBeVisible();
		await expect(page.locator('[data-pin-hint]')).toBeHidden();
		await expect(page.locator('[data-note-submit]')).toBeInViewport({ ratio: 1 });
		await screenshot(page, JOURNEY, '09-phone-add-note-390');
	});

	test('video timeline fits the phone width', async ({ page }) => {
		await mock(page, seed());
		await openDetails(page, VIDEO_GEN);
		const timeline = page.locator('[data-video-timeline]');
		await expect(timeline).toBeVisible({ timeout: 15000 });
		const width = await timeline.evaluate((el) => ({ scroll: el.scrollWidth, client: el.clientWidth }));
		expect(width.scroll).toBeLessThanOrEqual(width.client + 1);
		await screenshot(page, JOURNEY, '10-phone-video-390');
	});

	test('thread view on a phone', async ({ page }) => {
		await mock(page, seed());
		await openDetails(page, GEN);
		await panel(page).locator('[data-note-row="n1"]').getByRole('button', { name: 'Note 1', exact: true }).click();
		await panel(page).locator('[data-note-new]').click();
		await expect(panel(page).locator('[data-note-thread]')).toBeVisible();
		await expect(page.locator('[data-note-send]')).toBeInViewport({ ratio: 1 });
		await expect(page.locator('[data-note-reply]')).toBeInViewport({ ratio: 1 });
		await screenshot(page, JOURNEY, '11-phone-thread-390');
	});

	test('library viewer on a phone', async ({ page }) => {
		await mock(page, seed());
		await loginAsOwner(page);
		await page.goto('/library');
		await page.waitForLoadState('networkidle');
		await page.locator('[data-library-card-body]').first().click();
		await expect(panel(page)).toBeVisible({ timeout: 15000 });
		await screenshot(page, JOURNEY, '12-phone-library-390');
	});
});
