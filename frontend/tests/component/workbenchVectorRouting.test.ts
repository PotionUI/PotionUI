// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { settle } from './helpers/settle';

vi.mock('$lib/services/api/index', () => ({
	api: {
		getGenerationById: vi.fn(),
		getGenerationParams: vi.fn(),
		updateGenerationTags: vi.fn(),
		getBaseURL: () => 'http://localhost',
		getToken: () => null,
		setOnAuthExpired: vi.fn(),
		setOnTokenRefreshed: vi.fn(),
		getTags: vi.fn().mockResolvedValue({ success: true, data: { tags: [] } }),
		getClient: () => ({ get: vi.fn(), post: vi.fn() })
	}
}));

vi.mock('$app/stores', () => {
	const { writable } = require('svelte/store');
	return { page: writable({ url: new URL('http://localhost/generate') }) };
});

class FakeResizeObserver {
	observe() {}
	unobserve() {}
	disconnect() {}
}

const { default: Workbench } = await import('$lib/components/Workbench.svelte');
const { createClassComponent } = await import('svelte/legacy');

let originalRO: unknown;
let target: HTMLElement;
let component: { $destroy: () => void } | undefined;

beforeEach(() => {
	originalRO = (globalThis as any).ResizeObserver;
	(globalThis as any).ResizeObserver = FakeResizeObserver;
	target = document.createElement('div');
	document.body.appendChild(target);
});

afterEach(() => {
	component?.$destroy();
	component = undefined;
	target.remove();
	(globalThis as any).ResizeObserver = originalRO;
	vi.clearAllMocks();
});

const SVG_URL = '/api/media/generations/gen-1/0001_a.svg';

function mountWithVector(fileType: string, extra: Record<string, unknown> = {}) {
	component = createClassComponent({
		component: Workbench as never,
		target,
		props: {
			emptyLayout: 'pane',
			currentGeneration: { id: 'gen-1', status: 'completed' },
			isGenerating: false,
			workbenchIndex: 0,
			workbenchTotal: 1,
			batchImages: [],
			batchVideos: [],
			batchAudios: [],
			batchMeshes: [],
			batchVectors: [{ url: SVG_URL, originalUrl: SVG_URL, file_type: fileType, vector_format: 'svg' }],
			...extra
		}
	});
}

describe('Workbench shows a vector gallery item through an img only', () => {
	it.each(['vector', 'VECTOR'])('renders the %s item with the vector renderer', async (fileType) => {
		mountWithVector(fileType);
		await settle(10);

		const image = target.querySelector<HTMLImageElement>('[data-testid="vector-preview-image"]');
		expect(image).not.toBeNull();
		expect(image!.tagName).toBe('IMG');
		expect(image!.getAttribute('src')).toBe(SVG_URL);
		expect(target.querySelector('object, embed, iframe, svg[data-inline-svg]')).toBeNull();
	});

	it('never offers an open-in-new-tab button for a vector', async () => {
		mountWithVector('vector');
		await settle(10);

		expect(target.querySelector('[aria-label="Open in new tab"]')).toBeNull();
		expect(target.querySelector('[aria-label="Download file"]')).not.toBeNull();
	});

	it('reaches a vector placed after an image through the gallery strip', async () => {
		mountWithVector('vector', {
			workbenchIndex: 1,
			workbenchTotal: 2,
			batchImages: [{ url: '/api/media/generations/gen-1/0000.png', originalUrl: '/api/media/generations/gen-1/0000.png' }]
		});
		await settle(10);

		expect(target.querySelector('[data-testid="vector-preview-image"]')?.getAttribute('src')).toBe(SVG_URL);
		const tile = target.querySelector('[data-testid="gallery-vector-tile"] img');
		expect(tile?.getAttribute('src')).toBe(SVG_URL);
	});
});
