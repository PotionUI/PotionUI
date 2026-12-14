import { describe, it, expect, vi, afterEach } from 'vitest';
import type { Writable } from 'svelte/store';

vi.mock('$lib/services/admin-api', async (importOriginal) => {
	const actual = await importOriginal<typeof import('$lib/services/admin-api')>();
	return {
		...actual,
		getAdminGenerationQueue: vi.fn(async () => ({ success: true, data: { running: [], pending: [] } })),
		getBackends: vi.fn(async () => ({ success: true, data: [{ id: 'b1', name: 'Local GPU' }] })),
		getUsers: vi.fn(async () => ({ success: true, data: [{ id: 'user-1', username: 'alice' }] })),
		getAdminGenerations: vi.fn(async () => ({
			success: true,
			data: {
				generations: [
					{
						id: 'gen-1',
						form_data: {},
						status: 'completed',
						progress: 1,
						created_at: '2026-08-14T00:00:00Z',
						completed_at: '2026-08-14T00:00:05Z',
						updated_at: '2026-08-14T00:00:05Z',
						files: [],
						rating: 0,
						is_favorite: false,
						user_id: 'user-1',
						has_run_report: true,
						preset_name: 'SDXL',
						mode: 'txt2img',
						backend_id: 'b1',
						pinned_backend_id: 'b1'
					},
					{
						id: 'gen-2',
						form_data: {},
						status: 'completed',
						progress: 1,
						created_at: '2026-08-14T00:00:00Z',
						completed_at: '2026-08-14T00:00:05Z',
						updated_at: '2026-08-14T00:00:05Z',
						files: [],
						rating: 0,
						is_favorite: false,
						user_id: 'user-1',
						has_run_report: true,
						preset_name: 'Flux',
						mode: 'txt2img',
						backend_id: 'deleted-backend',
						pinned_backend_id: null
					}
				],
				total: 2
			}
		}))
	};
});

const { default: GenerationsTab } = await import('../../src/routes/admin/components/GenerationsTab.svelte');
const { setModeLabels } = await import('$lib/utils/modeLabel.svelte');
setModeLabels({ txt2img: 'Text to Image' });
const { mount, unmount, flushSync } = await import('svelte');
const adminApi = await import('$lib/services/admin-api');
const page = (await import('$app/stores')).page as unknown as Writable<{ url: URL }>;

let target: HTMLDivElement | undefined;
let component: ReturnType<typeof mount> | null = null;

afterEach(() => {
	page.set({ url: new URL('http://localhost/admin') });
	vi.mocked(adminApi.getAdminGenerations).mockClear();
	if (component) {
		unmount(component);
		component = null;
	}
	target?.remove();
	target = undefined;
});

async function settle() {
	for (let i = 0; i < 8; i++) await new Promise((resolve) => setTimeout(resolve, 0));
	flushSync();
}

describe('GenerationsTab', () => {
	it('mounts onto LibraryShell and renders the generations table with its columns', async () => {
		target = document.createElement('div');
		document.body.appendChild(target);
		component = mount(GenerationsTab, { target });
		await settle();

		const text = target.textContent ?? '';
		expect(text).toContain('Generations');
		expect(text).toContain('Status');
		expect(text).toContain('Preset');
		expect(text).toContain('SDXL');
		expect(text).toContain('alice');
		expect(text).toContain('Text to Image');
		expect(text).not.toContain('txt2img');
	});

	it('shows the backend name, a removed fallback and the pinned badge', async () => {
		target = document.createElement('div');
		document.body.appendChild(target);
		component = mount(GenerationsTab, { target });
		await settle();

		const text = target.textContent ?? '';
		expect(text).toContain('Local GPU');
		expect(text).toContain('Removed backend');
		expect(text.match(/Pinned/g)?.length).toBe(1);
	});

	it('fetches the paged list for a history section', async () => {
		target = document.createElement('div');
		document.body.appendChild(target);
		component = mount(GenerationsTab, { target });
		await settle();

		expect(adminApi.getAdminGenerations).toHaveBeenCalledTimes(1);
	});

	it('does not fetch the paged list on the running section', async () => {
		page.set({ url: new URL('http://localhost/admin?status=running') });
		target = document.createElement('div');
		document.body.appendChild(target);
		component = mount(GenerationsTab, { target });
		await settle();

		expect(adminApi.getAdminGenerations).not.toHaveBeenCalled();
	});
});
