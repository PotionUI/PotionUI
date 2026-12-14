// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { settle } from './helpers/settle';

vi.mock('$lib/services/api/index', () => ({
	api: { createInspiration: vi.fn() }
}));

const { api } = await import('$lib/services/api/index');
const { default: PublishToInspirationsModal } = await import(
	'../../src/lib/components/modals/PublishToInspirationsModal.svelte'
);
const { createClassComponent } = await import('svelte/legacy');

function file(id: number, path: string, file_type: string) {
	return { id, file_path: path, file_type, is_final: true };
}

function mount(files: ReturnType<typeof file>[]) {
	const generation = { id: 'g1', files };
	createClassComponent({
		component: PublishToInspirationsModal as never,
		target: document.body,
		props: { generation, onClose: vi.fn() }
	});
	flushSync();
}

afterEach(() => {
	document.body.innerHTML = '';
	vi.mocked(api.createInspiration).mockReset();
});

describe('PublishToInspirationsModal', () => {
	it('leaves vector files out of the files to publish', () => {
		mount([
			file(1, 'generations/g1/1.png', 'IMAGE'),
			file(2, 'generations/g1/2.svg', 'VECTOR'),
			file(3, 'generations/g1/3.png', 'image')
		]);

		const labels = [...document.querySelectorAll('label')].map((l) => l.textContent?.trim() ?? '');

		expect(labels.filter((l) => l.startsWith('#'))).toEqual(['#1 · 1.png', '#3 · 3.png']);
	});

	it('explains that a vector-only generation cannot be published, without calling the API', async () => {
		mount([file(1, 'generations/g1/1.svg', 'VECTOR')]);

		expect(document.body.textContent).toContain('Vector (SVG) outputs cannot be published to Inspirations yet.');

		const publish = [...document.querySelectorAll('button')].find((b) => b.textContent?.trim().startsWith('Publish'));
		publish?.click();
		await settle();

		expect(document.body.textContent).toContain('Vector (SVG) outputs cannot be published to Inspirations yet.');
		expect(api.createInspiration).not.toHaveBeenCalled();
	});
});
