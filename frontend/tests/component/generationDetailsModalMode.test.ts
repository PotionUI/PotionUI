// @vitest-environment jsdom
import { describe, it, expect, vi, afterEach } from 'vitest';

vi.mock('$lib/services/api/index', () => ({
	api: {
		getOrganizeProvenance: vi.fn(() => Promise.resolve({ success: true, data: [] })),
		getClient: vi.fn(() => ({
			get: vi.fn().mockRejectedValue(new Error('not mocked')),
			post: vi.fn().mockRejectedValue(new Error('not mocked')),
			put: vi.fn().mockRejectedValue(new Error('not mocked'))
		})),
		getGenerationParams: vi.fn().mockResolvedValue({ success: true, data: { parameters: {}, models: [] } }),
		getGenerationById: vi.fn().mockResolvedValue({ success: false, error: 'not mocked' }),
		getTags: vi.fn().mockResolvedValue({ success: true, data: { tags: [] } }),
		getBaseURL: vi.fn(() => ''),
		getToken: vi.fn(() => null),
		setOnAuthExpired: vi.fn(),
		setOnTokenRefreshed: vi.fn()
	}
}));

const { default: GenerationDetailsModal } = await import('$lib/components/modals/GenerationDetailsModal.svelte');
const { setModeLabels } = await import('$lib/utils/modeLabel.svelte');
const { createClassComponent } = await import('svelte/legacy');

const base = {
	id: 'gen-mode',
	form_data: {},
	status: 'completed' as const,
	progress: 1,
	created_at: '2026-01-01T00:00:00Z',
	updated_at: '2026-01-01T00:00:00Z',
	segments: [],
	rating: 0,
	is_favorite: false,
	preset_id: 'p1',
	preset_name: 'Krea 2',
	files: [{ file_path: '/outputs/gen-mode/0.png', file_type: 'image', width: 512, height: 512 }]
};

let destroy: (() => void) | undefined;

afterEach(() => {
	destroy?.();
	destroy = undefined;
});

function header(extra: Record<string, unknown>, props: Record<string, unknown> = {}) {
	const target = document.createElement('div');
	document.body.appendChild(target);
	const component = createClassComponent({
		component: GenerationDetailsModal as never,
		target,
		props: { generation: { ...base, ...extra } as never, isOpen: true, ...props }
	});
	destroy = () => {
		component.$destroy();
		target.remove();
	};
	return document.querySelector('[data-details-header]') as HTMLElement;
}

describe('GenerationDetailsModal header mode', () => {
	it('shows the mode name next to the preset name', () => {
		setModeLabels({ img2img: 'Image to image' });
		const el = header({ mode: 'img2img' });
		expect(el.querySelector('h2')!.textContent).toContain('Krea 2');
		expect(el.querySelector('[data-details-mode]')!.textContent).toContain('Image to image');
	});

	it('shows only the preset name when the generation has no mode', () => {
		const el = header({});
		expect(el.querySelector('h2')!.textContent).toContain('Krea 2');
		expect(el.querySelector('[data-details-mode]')).toBeNull();
	});

	it('shows the mode beside the preset when a host supplies its own title', () => {
		setModeLabels({ img2img: 'Image to image' });
		header({ mode: 'img2img' }, { title: 'Library' });
		const mode = document.querySelector('[data-details-mode]')!;
		expect(mode.textContent).toContain('Image to image');
		expect(mode.closest('.truncate')).toBeNull();
		expect(mode.textContent).not.toContain(' · ');
	});
});
