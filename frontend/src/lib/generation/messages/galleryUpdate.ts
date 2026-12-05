import { generationMessageRegistry } from '$lib/registries/generationMessageRegistry';
import { directorShotIdsFor, withDirectorRunPoster } from './directorRuns';
import { resolveOwnership } from './ownership';
import { peekGenerationOutputs, setGenerationOutputs } from './generationOutputs';
import { batchPromptFields, batchTileLabel } from '$lib/generation/promptBatch';

function mergeSaved(previous: any[], incoming: any[]): any[] {
	const merged = [...previous];
	for (const image of incoming) {
		const at = merged.findIndex((existing) => existing.originalUrl === image.originalUrl);
		if (at >= 0) merged[at] = image;
		else merged.push(image);
	}
	return merged;
}

// Gallery updates can contain any combination of images, videos, and audio.
generationMessageRegistry.register('gallery_update', {
	type: 'gallery_update',
		handle(message: any, ctx) {
		const targetTabId = ctx.tabId;
		const targetTab = ctx.tab;
		// Seeded from this generation's OWN prior output, not the tab's shared
		// batch* arrays: those belong to whichever generation currently owns
		// the tab's display, which may not be this one (see ownership.ts).
		const cached = peekGenerationOutputs(ctx.generationId);
		let nextImages = cached.images;
		let nextVideos = cached.videos;
		let nextAudios = cached.audios;
		let nextMeshes = cached.meshes;
		let nextVectors = cached.vectors ?? [];

		// The message has 'images' array (base64 data) AND 'image_urls_list' (metadata)
		const suppressed = message.preview_suppressed === true;

		if (!suppressed && message.images && Array.isArray(message.images)) {
			const incomingImages = message.images.map((img: any, index: number) => {
				// Process image data (could be base64 or URL)
				let imageUrl: string;
				if (typeof img === 'string') {
					if (img.startsWith('/api/')) {
						imageUrl = img;
					} else if (img.startsWith('http')) {
						imageUrl = img.replace(/^https?:\/\/[^\/]+/, '');
					} else if (img.startsWith('data:')) {
						imageUrl = img;
					} else {
						// Raw base64
						imageUrl = `data:image/png;base64,${img}`;
					}
				} else {
					imageUrl = `data:image/png;base64,${img}`;
				}

				// Get metadata from image_urls_list if available
				let originalUrl = imageUrl;
				let derived = false;
				let label: string | null = null;
				const batch = batchPromptFields(message.image_urls_list ?? [], index);
				let seed, resolution, sampler, clip_skip, cfg, denoise, step;
				let content_flagged = message.content_flagged === true;

				if (message.image_urls_list && message.image_urls_list[index]) {
					const imageUrls = message.image_urls_list[index];
					if (imageUrls.original) {
						originalUrl = imageUrls.original;
					} else if (imageUrls.path) {
						originalUrl = imageUrls.path;
					}

					derived = imageUrls.derived === true;
					label = imageUrls.label ?? null;
					content_flagged = (imageUrls.content_flagged ?? message.content_flagged) === true;
					seed = imageUrls.seed;
					sampler = imageUrls.sampler;
					clip_skip = imageUrls.clip_skip;
					cfg = imageUrls.cfg;
					denoise = imageUrls.denoise;
					step = imageUrls.step;

					// Parse resolution
					if (imageUrls.resolution && typeof imageUrls.resolution === 'string') {
						const [width, height] = imageUrls.resolution.split('x').map(Number);
						if (!isNaN(width) && !isNaN(height)) {
							resolution = [width, height];
						}
					}
				}

				// Fallback: construct API URL if needed
				if (originalUrl === imageUrl && message.generation_id) {
					originalUrl = `/api/media/generations/${message.generation_id}/${index}.png`;
				}

				return {
					url: imageUrl,
					originalUrl: originalUrl,
					derived,
					label: label ?? batchTileLabel(batch),
					...(batch ?? {}),
					seed,
					resolution,
					sampler,
					clip_skip,
					cfg,
					denoise,
					step,
					content_flagged
				};
			});
			const allSaved =
				incomingImages.length > 0 &&
				incomingImages.every((_: unknown, index: number) => {
					const entry = message.image_urls_list?.[index];
					return !!(entry && (entry.original || entry.path));
				});
			nextImages = allSaved ? mergeSaved(cached.images, incomingImages) : incomingImages;
		}

		// Handle final videos. The serializer provides the playable API path on
		// `video_urls_list`; `videos` carries the same item metadata but may omit
		// its path for temporary entries.
		if (!suppressed && message.videos && Array.isArray(message.videos)) {
			nextVideos = message.videos
				.map((video: any, index: number) => {
					const urlData = message.video_urls_list?.[index] || {};
					const path = urlData.path || video.path || '';
					if (!path) return null;
					const batch = batchPromptFields(message.video_urls_list ?? [], index);
					return {
						url: path,
						...(batch ?? {}),
						originalUrl: path,
						file_type: 'video',
						derived: (urlData.derived ?? video.derived) === true,
						content_flagged: (urlData.content_flagged ?? video.content_flagged ?? message.content_flagged) === true,
						duration: urlData.duration ?? video.duration,
						fps: urlData.fps ?? video.fps,
						resolution: urlData.resolution ?? video.resolution,
						seed: urlData.seed ?? video.seed,
						sampler: urlData.sampler ?? video.sampler,
						clip_skip: urlData.clip_skip ?? video.clip_skip,
						cfg: urlData.cfg ?? video.cfg,
						denoise: urlData.denoise ?? video.denoise,
						step: urlData.step ?? video.step,
						motion_strength: urlData.motion_strength ?? video.motion_strength
					};
				})
				.filter(Boolean);

		}

		// Handle audio files in gallery update
		if (!suppressed && message.audios && Array.isArray(message.audios)) {
			nextAudios = message.audios.map((audio: any, index: number) => {
				// Get metadata from audio_urls_list if available
				let audioUrl = audio.path || '';
				let originalUrl = audioUrl;

				if (message.audio_urls_list && message.audio_urls_list[index]) {
					const audioUrls = message.audio_urls_list[index];
					if (audioUrls.path) {
						originalUrl = audioUrls.path;
						audioUrl = audioUrls.path;
					}
				}

				return {
					url: audioUrl,
					originalUrl: originalUrl,
					track_type: audio.track_type || 'speech',
					duration: audio.duration,
					sample_rate: audio.sample_rate,
					channels: audio.channels,
					seed: audio.seed,
					file_type: 'audio'
				};
			});

		}

		// Final meshes. Same shape as the video branch: `mesh_urls_list` carries
		// the servable path, `meshes` the item metadata - a temporary mesh has no
		// path and is skipped rather than rendered as an empty viewer.
		if (!suppressed && message.meshes && Array.isArray(message.meshes)) {
			nextMeshes = message.meshes
				.map((mesh: any, index: number) => {
					const urlData = message.mesh_urls_list?.[index] || {};
					const path = urlData.path || mesh.path || '';
					if (!path) return null;
					return {
						url: path,
						originalUrl: path,
						file_type: 'mesh',
						mesh_format: urlData.mesh_format ?? mesh.mesh_format ?? 'glb',
						derived: (urlData.derived ?? mesh.derived) === true,
						vertex_count: urlData.vertex_count ?? mesh.vertex_count,
						face_count: urlData.face_count ?? mesh.face_count,
						seed: urlData.seed ?? mesh.seed
					};
				})
				.filter(Boolean);
		}

		if (!suppressed && Array.isArray(message.vector_urls_list)) {
			const incomingVectors = message.vector_urls_list
				.filter((vector: any) => vector?.path)
				.map((vector: any) => ({
					url: vector.path,
					originalUrl: vector.path,
					file_type: 'vector',
					vector_format: vector.vector_format ?? 'svg',
					derived: vector.derived === true,
					width: vector.width,
					height: vector.height,
					view_box: vector.view_box,
					seed: vector.seed
				}));
			nextVectors = mergeSaved(nextVectors, incomingVectors);
		}

		setGenerationOutputs(ctx.generationId, {
			images: nextImages,
			videos: nextVideos,
			audios: nextAudios,
			meshes: nextMeshes,
			vectors: nextVectors
		});

		// Video Director run tracking (PLAN.md §C W3): the row thumb switches to
		// the output poster as soon as the final video is known, without
		// waiting for `generation_complete`. Independent of tab ownership below
		// -- a backgrounded Director shot still needs its own poster tracked.
		const directorShotIds = directorShotIdsFor(targetTab, ctx.generationId);
		const directorPosterUrl = nextVideos[0]?.originalUrl ?? nextVideos[0]?.url ?? null;

		// The tab's shared batch*/workbenchTotal only ever reflect the
		// generation currently owning the display -- a queued generation whose
		// own gallery_update proves it's running adopts an orphaned tab on the
		// spot (see ownership.ts).
		const { isOwner, adopted } = resolveOwnership(targetTab, ctx.generationId);

		ctx.tabsStore.updateTab(targetTabId, {
			...(adopted ? { activeGenerationId: adopted.activeGenerationId } : {}),
			...(isOwner
				? {
						generation: {
							...targetTab.generation,
							...(adopted ? adopted.generation : {}),
							currentGeneration: targetTab.generation.currentGeneration
								? { ...targetTab.generation.currentGeneration, preview_suppressed: suppressed }
								: targetTab.generation.currentGeneration,
							batchImages: nextImages,
							batchVideos: nextVideos,
							batchAudios: nextAudios,
							batchMeshes: nextMeshes,
							batchVectors: nextVectors,
							workbenchTotal:
								nextImages.length + nextVideos.length + nextAudios.length + nextMeshes.length + nextVectors.length
						}
					}
				: {}),
			...(directorShotIds && directorPosterUrl
				? { directorRuns: withDirectorRunPoster(targetTab, directorShotIds, directorPosterUrl, ctx.generationId) }
				: {})
		});
	}
});
