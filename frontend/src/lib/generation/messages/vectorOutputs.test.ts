import { generationTabs } from '$lib/types/tabs';
import { describe, it, expect, beforeEach, vi } from 'vitest';
import { get } from 'svelte/store';
import { tabsStore } from '$lib/stores/tabs';
import { dispatchGenerationMessage } from '$lib/stores/generation';
import { leadOutputPatch, peekGenerationOutputs, resetGenerationOutputsRetirementForTests } from './generationOutputs';
import { mapGenerationFiles } from '$lib/utils/generationOrchestrator';
import { buildActiveCompletionPatch } from '$lib/generation/restore/reconcile';

function defaultTabId(): string {
	return generationTabs(get(tabsStore).tabs)[0].id;
}

function tabGeneration(tabId: string): any {
	return generationTabs(get(tabsStore).tabs).find((t) => t.id === tabId)!.generation;
}

function ownTab(tabId: string, generationId: string) {
	const tab = generationTabs(get(tabsStore).tabs).find((t) => t.id === tabId)!;
	tabsStore.updateTab(tabId, {
		activeGenerationId: generationId,
		generation: {
			...tab.generation,
			isGenerating: true,
			currentGeneration: { id: generationId, generation_id: generationId, status: 'running' }
		}
	});
}

describe('workbench_update message handler - vector', () => {
	beforeEach(() => tabsStore.reset());

	it('sets current_vector and vector_metadata and clears the other channels', () => {
		const tabId = defaultTabId();
		ownTab(tabId, 'gen-svg-1');

		dispatchGenerationMessage(
			{
				type: 'workbench_update',
				generation_id: 'gen-svg-1',
				output_type: 'vector',
				file_type: 'vector',
				vector_format: 'svg',
				temporary: false,
				derived: false,
				seed: 7,
				width: 1024,
				height: 768,
				view_box: [0, 0, 1024, 768],
				path: '/api/media/generations/gen-svg-1/0001_x.svg',
				vector_name: '0001_x.svg'
			} as any,
			{ unsubscribe: vi.fn() }
		);

		const gen = tabGeneration(tabId).currentGeneration;
		expect(gen.file_type).toBe('vector');
		expect(gen.current_vector).toBe('/api/media/generations/gen-svg-1/0001_x.svg');
		expect(gen.current_image).toBeNull();
		expect(gen.current_video).toBeNull();
		expect(gen.current_audio).toBeNull();
		expect(gen.current_mesh).toBeNull();
		expect(gen.vector_metadata).toEqual({
			format: 'svg',
			filename: '0001_x.svg',
			width: 1024,
			height: 768,
			view_box: [0, 0, 1024, 768],
			seed: 7,
			temporary: false,
			derived: false
		});
	});

	it('shows each temporary live preview in turn while the drawing is written', () => {
		const tabId = defaultTabId();
		ownTab(tabId, 'gen-svg-live');

		for (const name of ['tmp_vector_gen-svg-live_a.svg', 'tmp_vector_gen-svg-live_b.svg']) {
			dispatchGenerationMessage(
				{
					type: 'workbench_update',
					generation_id: 'gen-svg-live',
					output_type: 'vector',
					file_type: 'vector',
					vector_format: 'svg',
					temporary: true,
					derived: false,
					width: 1024,
					height: 512,
					view_box: [0, 256, 1024, 512],
					path: `/api/media/tmp/${name}`,
					vector_name: name
				} as any,
				{ unsubscribe: vi.fn() }
			);
			const gen = tabGeneration(tabId).currentGeneration;
			expect(gen.current_vector).toBe(`/api/media/tmp/${name}`);
			expect(gen.vector_metadata.temporary).toBe(true);
		}
		expect(tabGeneration(tabId).isGenerating).toBe(true);
	});

	it('ignores an unsaved vector with no path instead of treating it as a video', () => {
		const tabId = defaultTabId();
		ownTab(tabId, 'gen-svg-2');

		dispatchGenerationMessage(
			{ type: 'workbench_update', generation_id: 'gen-svg-2', file_type: 'vector', vector_format: 'svg' } as any,
			{ unsubscribe: vi.fn() }
		);

		const gen = tabGeneration(tabId).currentGeneration;
		expect(gen.file_type).toBeUndefined();
		expect(gen.current_vector).toBeUndefined();
		expect(gen.current_video).toBeUndefined();
	});
});

describe('gallery_update message handler - vectors', () => {
	beforeEach(() => {
		tabsStore.reset();
		resetGenerationOutputsRetirementForTests();
	});

	it('fills batchVectors from the saved vectors and counts them in the total', () => {
		const tabId = defaultTabId();
		ownTab(tabId, 'gen-svg-3');
		const first = {
			file_type: 'vector',
			vector_format: 'svg',
			temporary: false,
			derived: false,
			seed: 1,
			width: 10,
			height: 20,
			path: '/api/media/generations/gen-svg-3/a.svg'
		};
		const unsaved = { file_type: 'vector', vector_format: 'svg', temporary: false, derived: false };
		const last = {
			file_type: 'vector',
			temporary: false,
			derived: true,
			view_box: [0, 0, 4, 4],
			path: '/api/media/generations/gen-svg-3/c.svg'
		};

		dispatchGenerationMessage(
			{
				type: 'gallery_update',
				generation_id: 'gen-svg-3',
				images: [],
				vectors: [first, unsaved, last],
				vector_urls_list: [first, last]
			} as any,
			{ unsubscribe: vi.fn() }
		);

		const generation = tabGeneration(tabId);
		expect(generation.batchVectors).toEqual([
			{
				url: '/api/media/generations/gen-svg-3/a.svg',
				originalUrl: '/api/media/generations/gen-svg-3/a.svg',
				file_type: 'vector',
				vector_format: 'svg',
				derived: false,
				width: 10,
				height: 20,
				view_box: undefined,
				seed: 1
			},
			{
				url: '/api/media/generations/gen-svg-3/c.svg',
				originalUrl: '/api/media/generations/gen-svg-3/c.svg',
				file_type: 'vector',
				vector_format: 'svg',
				derived: true,
				width: undefined,
				height: undefined,
				view_box: [0, 0, 4, 4],
				seed: undefined
			}
		]);
		expect(generation.workbenchTotal).toBe(2);
		expect(peekGenerationOutputs('gen-svg-3').vectors).toHaveLength(2);
	});

	it('adds the vectors of each message to those already shown', () => {
		const tabId = defaultTabId();
		ownTab(tabId, 'gen-svg-4');
		const saved = (name: string) => ({ file_type: 'vector', path: `/api/media/generations/gen-svg-4/${name}.svg` });
		const send = (message: Record<string, unknown>) =>
			dispatchGenerationMessage({ type: 'gallery_update', generation_id: 'gen-svg-4', ...message } as any, {
				unsubscribe: vi.fn()
			});

		send({ vectors: [saved('a')], vector_urls_list: [saved('a')] });
		send({ vectors: [saved('b')], vector_urls_list: [saved('b')] });
		send({ vectors: [saved('b')], vector_urls_list: [saved('b')] });
		send({ videos: [{ path: '/v.mp4' }], video_urls_list: [{ path: '/v.mp4' }], vectors: [], vector_urls_list: [] });

		const generation = tabGeneration(tabId);
		expect(generation.batchVectors.map((v: any) => v.url)).toEqual([
			'/api/media/generations/gen-svg-4/a.svg',
			'/api/media/generations/gen-svg-4/b.svg'
		]);
		expect(generation.workbenchTotal).toBe(3);
	});
});

describe('lead output across the vector bucket', () => {
	const vector = { url: '/api/media/generations/g/a.svg', originalUrl: '/api/media/generations/g/a.svg', file_type: 'vector' as const };

	it('leads with a vector when it is the only output', () => {
		const patch = leadOutputPatch({ images: [], videos: [], audios: [], meshes: [], vectors: [vector] });
		expect(patch.file_type).toBe('vector');
		expect(patch.current_vector).toBe('/api/media/generations/g/a.svg');
		expect(patch.current_image).toBeNull();
		expect(patch.current_mesh).toBeNull();
		expect(patch.batchVectors).toEqual([vector]);
		expect(patch.workbenchTotal).toBe(1);
	});

	it('leads with a derived vector placed after an image', () => {
		const image = { url: '/i.png', originalUrl: '/i.png' };
		const patch = leadOutputPatch({ images: [image], videos: [], audios: [], meshes: [], vectors: [{ ...vector, derived: true }] });
		expect(patch.workbenchIndex).toBe(1);
		expect(patch.file_type).toBe('vector');
	});

	it('treats an outputs object without vectors as having none', () => {
		const patch = leadOutputPatch({ images: [], videos: [], audios: [], meshes: [] });
		expect(patch.batchVectors).toEqual([]);
		expect(patch.file_type).toBeNull();
	});

	it('restores a completed vector-only generation onto the tab', () => {
		const outputs = mapGenerationFiles([{ file_type: 'VECTOR', file_path: 'generations/x/G/0001_a.svg' }], 'G');
		const patch = buildActiveCompletionPatch('G', outputs) as any;
		expect(patch.currentGeneration.file_type).toBe('vector');
		expect(patch.currentGeneration.current_vector).toBe('/api/media/generations/G/0001_a.svg');
		expect(patch.batchVectors).toHaveLength(1);
		expect(patch.workbenchTotal).toBe(1);
	});
});

describe('mapGenerationFiles - VECTOR rows', () => {
	it('maps an UPPERCASE VECTOR row to a vector item with a served URL and never to an image', () => {
		const { images, vectors, totalItems } = mapGenerationFiles(
			[
				{ file_type: 'IMAGE', file_path: 'generations/x/G/0000.png' },
				{ file_type: 'VECTOR', file_path: 'generations/x/G/0001_a.svg', width: 1024, height: 768, is_derived: true, seed: 3 }
			],
			'G'
		);

		expect(images).toHaveLength(1);
		expect(totalItems).toBe(2);
		expect(vectors).toEqual([
			{
				url: '/api/media/generations/G/0001_a.svg',
				originalUrl: '/api/media/generations/G/0001_a.svg',
				file_type: 'vector',
				vector_name: '0001_a.svg',
				vector_format: 'svg',
				derived: true,
				width: 1024,
				height: 768,
				seed: 3
			}
		]);
	});
});
