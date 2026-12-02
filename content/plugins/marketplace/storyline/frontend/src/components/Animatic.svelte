<script>
	import { onMount, untrack } from 'svelte';
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import Glyph from './Glyph.svelte';
	import Spin from './Spin.svelte';
	import * as api from '../api.ts';
	import { refresh } from '../store.svelte.ts';
	import { toast, suppressShortcuts } from '../host.ts';
	import { formatDuration, formatSeconds } from '../format.ts';
	import { blockCover, blockNumber, clipSpans, sortedBlocks, stepDuration } from '../board.ts';
	import { blockIndexAt, buildTimeline, dragDuration, locate, playheadPercent, stepSegment, totalDuration } from '../animatic.ts';

	let { storyline, back } = $props();

	let mode = $state('clips');
	let time = $state(0);
	let playing = $state(false);
	let loop = $state(false);
	let selectedId = $state(null);
	let durations = $state({});
	let videoEl = $state();
	let stage = $state();
	let strip = $state();
	let scrubbing = false;

	const model = $derived({
		blocks: storyline.blocks.map((b) => (durations[b.id] ? { ...b, duration_ms: durations[b.id] } : b)),
		clips: storyline.clips
	});
	const blocks = $derived(sortedBlocks(model.blocks));
	const segments = $derived(buildTimeline(model, mode));
	const total = $derived(totalDuration(segments));
	const loc = $derived(locate(segments, time));
	const seg = $derived(loc.index >= 0 ? segments[loc.index] : null);
	const spans = $derived(clipSpans(model.blocks, storyline.clips));
	const currentBlock = $derived.by(() => {
		if (!seg) return null;
		const i = blockIndexAt(model.blocks, seg, loc.offset);
		return blocks[i] ?? null;
	});
	const currentBlockStill = $derived(seg?.imageUrl ?? null);
	const selected = $derived(blocks.find((b) => b.id === selectedId) ?? null);
	const clipCount = $derived(storyline.clips.length);
	const statusLine = $derived.by(() => {
		if (!seg) return '';
		if (seg.kind === 'clip') {
			const n = spans.find((s) => s.clip.id === seg.clipId)?.number;
			return `Clip · C${n}`;
		}
		if (seg.clipId) {
			const n = spans.find((s) => s.clip.id === seg.clipId)?.number;
			return seg.pending ? `Still · C${n} is generating` : `Still · C${n} has no video yet`;
		}
		return 'Still';
	});

	$effect(() => {
		if (!videoEl) return;
		const want = seg?.kind === 'clip' ? loc.offset / 1000 : null;
		if (want === null) {
			videoEl.pause();
			return;
		}
		const drift = Math.abs(videoEl.currentTime - want);
		if (!playing || drift > 0.5) {
			untrack(() => {
				videoEl.currentTime = want;
			});
		}
		if (playing && videoEl.paused) videoEl.play().catch(() => {});
		if (!playing && !videoEl.paused) videoEl.pause();
	});

	onMount(() => {
		const release = suppressShortcuts();
		let raf = 0;
		let last = performance.now();
		const tick = (now) => {
			const dt = now - last;
			last = now;
			if (playing && !scrubbing) {
				const next = time + dt;
				if (next >= total) {
					if (loop && total > 0) time = 0;
					else {
						time = total;
						playing = false;
					}
				} else time = next;
			}
			raf = requestAnimationFrame(tick);
		};
		raf = requestAnimationFrame(tick);
		return () => {
			cancelAnimationFrame(raf);
			release();
		};
	});

	function keydown(event) {
		const tag = event.target?.tagName;
		if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
		if (event.key === ' ') {
			event.preventDefault();
			toggle();
		} else if (event.key === 'ArrowRight') step(1);
		else if (event.key === 'ArrowLeft') step(-1);
		else if (event.key === 'Escape' && !document.fullscreenElement) back();
	}

	function toggle() {
		if (!total) return;
		if (!playing && time >= total) time = 0;
		playing = !playing;
	}

	function step(direction) {
		time = stepSegment(segments, time, direction);
	}

	function seekFromPointer(event) {
		if (!strip) return;
		const r = strip.getBoundingClientRect();
		const ratio = Math.min(1, Math.max(0, (event.clientX - r.left) / r.width));
		time = Math.min(total - 1, ratio * total);
	}

	function startScrub(event) {
		if (event.target.closest('[data-handle]')) return;
		scrubbing = true;
		event.currentTarget.setPointerCapture(event.pointerId);
		seekFromPointer(event);
		selectedId = currentBlock?.id ?? null;
	}

	function moveScrub(event) {
		if (scrubbing) seekFromPointer(event);
	}

	function endScrub(event) {
		scrubbing = false;
		event.currentTarget.releasePointerCapture?.(event.pointerId);
	}

	function startResize(block, event) {
		event.stopPropagation();
		event.preventDefault();
		const rect = strip.getBoundingClientRect();
		const pxPerMs = rect.width / Math.max(total, 1);
		const startX = event.clientX;
		const startDuration = durations[block.id] ?? block.duration_ms;
		const target = event.currentTarget;
		target.setPointerCapture(event.pointerId);
		selectedId = block.id;
		const move = (e) => {
			durations = { ...durations, [block.id]: dragDuration(startDuration, e.clientX - startX, pxPerMs) };
		};
		const up = async () => {
			target.removeEventListener('pointermove', move);
			target.removeEventListener('pointerup', up);
			target.removeEventListener('pointercancel', up);
			await commit(block.id);
		};
		target.addEventListener('pointermove', move);
		target.addEventListener('pointerup', up);
		target.addEventListener('pointercancel', up);
	}

	async function commit(id) {
		const value = durations[id];
		const original = storyline.blocks.find((b) => b.id === id)?.duration_ms;
		if (!value || value === original) {
			const { [id]: _drop, ...rest } = durations;
			durations = rest;
			return;
		}
		try {
			await api.updateBlock(id, { duration_ms: value });
			await refresh();
		} catch (e) {
			toast('error', api.errorMessage(e, 'Could not change the length'));
		} finally {
			const { [id]: _drop, ...rest } = durations;
			durations = rest;
		}
	}

	async function nudge(direction) {
		if (!selected) return;
		durations = { ...durations, [selected.id]: stepDuration(selected.duration_ms, direction) };
		await commit(selected.id);
	}

	function fullscreen() {
		if (document.fullscreenElement) document.exitFullscreen();
		else stage?.requestFullscreen?.();
	}

	const MODES = [
		{ id: 'clips', label: 'Clips where ready', icon: 'film' },
		{ id: 'stills', label: 'Stills only', icon: 'image' }
	];
</script>

<svelte:window onkeydown={keydown} />

<div class="flex h-full min-h-0 flex-col bg-canvas">
	<header class="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-line bg-surface-1/60 px-4 py-2.5">
		<HostUi name="Button" props={{ variant: 'ghost', size: 'sm', icon: 'chevron-left', onclick: back }}>{storyline.title}</HostUi>
		<span class="h-5 w-px bg-line" aria-hidden="true"></span>
		<h1 class="text-md font-semibold text-fg">Animatic</h1>
		<span class="font-mono text-sm tracking-wide tabular-nums text-fg-subtle uppercase">{formatDuration(total)} &middot; {blocks.length} blocks &middot; {clipCount} clips</span>
		<span class="ml-auto flex items-center gap-2">
			<HostUi name="SegmentedControl" props={{ items: MODES, selected: mode, onSelect: (id) => (mode = id), ariaLabel: 'Animatic source', variant: 'toggle', size: 'sm' }} />
			<HostUi name="IconButton" props={{ icon: 'refresh', label: 'Loop playback', size: 'sm', ariaPressed: loop, active: loop, onclick: () => (loop = !loop) }} />
			<HostUi name="IconButton" props={{ icon: 'expand', label: 'Full screen', size: 'sm', onclick: fullscreen }} />
		</span>
	</header>

	<div bind:this={stage} class="relative flex min-h-0 flex-1 flex-col bg-black">
		<div class="relative flex min-h-0 flex-1 items-center justify-center p-4">
			{#if seg}
				<div class="absolute top-3 right-4 left-4 z-10 flex items-center justify-between gap-3 text-sm text-fg-muted">
					<span class="inline-flex items-center gap-2 font-mono">
						{#if currentBlock}<Glyph name="clip" size={12} />{blockNumber(currentBlock, storyline.blocks)} <span class="font-sans text-fg">&middot; {currentBlock.title}</span>{/if}
					</span>
					<span class="inline-flex items-center gap-2 font-mono">
						{#if seg.pending}<span class="text-signal"><Spin size={12} /></span>{/if}{statusLine}
					</span>
				</div>
				{#if seg.kind === 'clip'}
					<video bind:this={videoEl} src={seg.videoUrl} poster={seg.imageUrl ?? undefined} class="max-h-full max-w-full object-contain" playsinline preload="auto"></video>
				{:else if currentBlockStill}
					<img src={currentBlockStill} alt={currentBlock?.title ?? 'Still'} class="max-h-full max-w-full object-contain" draggable="false" />
				{:else}
					<span class="text-base text-fg-subtle">No picture for this block yet</span>
				{/if}
			{:else}
				<span class="text-base text-fg-subtle">Nothing to play yet. Add blocks with pictures first.</span>
			{/if}

			{#if selected}
				<div class="absolute right-4 bottom-4 z-10 w-[232px] rounded-lg border border-line-strong bg-surface-2 p-3 shadow-floating">
					<p class="mb-2 truncate text-base font-semibold text-fg"><span class="mr-1.5 font-mono tabular-nums text-fg-subtle">{blockNumber(selected, storyline.blocks)}</span>{selected.title}</p>
					<div class="flex items-center gap-1">
						<HostUi name="IconButton" props={{ icon: 'minus', label: 'Shorter', size: 'sm', variant: 'secondary', onclick: () => nudge(-1) }} />
						<span class="flex-1 text-center font-mono text-md tabular-nums text-fg">{formatSeconds(selected.duration_ms)}</span>
						<HostUi name="IconButton" props={{ icon: 'plus', label: 'Longer', size: 'sm', variant: 'secondary', onclick: () => nudge(1) }} />
					</div>
					<p class="mt-2 text-sm text-fg-muted">The agent uses this length when it animates the block.</p>
				</div>
			{/if}
		</div>

		<div class="border-t border-line bg-canvas px-4 pt-2 pb-3">
			<div class="mb-2 flex flex-wrap items-center gap-3">
				<HostUi name="IconButton" props={{ icon: 'sl-skip-back', label: 'Previous block', size: 'sm', onclick: () => step(-1) }} />
				<HostUi name="IconButton" props={{ icon: playing ? 'pause' : 'play', label: playing ? 'Pause' : 'Play', size: 'md', variant: 'secondary', onclick: toggle }} />
				<HostUi name="IconButton" props={{ icon: 'sl-skip-fwd', label: 'Next block', size: 'sm', onclick: () => step(1) }} />
				<span class="font-mono text-sm tabular-nums text-fg"
					>{formatDuration(time)} <span class="text-fg-subtle">/ {formatDuration(total)}</span></span
				>
				<span class="ml-auto hidden items-center gap-3 text-sm text-fg-muted md:flex">
					<span class="inline-flex items-center gap-1.5"><Glyph name="clip" size={12} />Clip</span>
					<span class="inline-flex items-center gap-1.5"><Glyph name="image" size={12} />Still, holds for the block's length</span>
					<span class="text-fg-subtle">Drag a block's edge to change its length</span>
				</span>
			</div>

			<div class="relative" style="height: 24px">
				{#each spans as s (s.clip.id)}
					{@const startMs = blocks.slice(0, s.first).reduce((n, b) => n + b.duration_ms, 0)}
					{@const lenMs = blocks.slice(s.first, s.last + 1).reduce((n, b) => n + b.duration_ms, 0)}
					<div
						class="absolute top-0 flex h-6 items-center gap-1.5 overflow-hidden rounded border px-1.5 text-sm whitespace-nowrap {s.clip.status === 'generating' ? 'border-signal text-signal' : 'border-line-strong text-fg-muted'}"
						style="left: {(startMs / Math.max(total, 1)) * 100}%; width: calc({(lenMs / Math.max(total, 1)) * 100}% - 2px)"
					>
						{#if s.clip.status === 'generating'}<Spin size={12} />{:else}<Glyph name="clip" size={12} />{/if}
						C{s.number} &middot; {s.clip.status === 'generating' ? 'generating' : s.clip.status === 'queued' ? 'queued' : s.clip.title}
					</div>
				{/each}
			</div>

			<div
				bind:this={strip}
				class="relative mt-1 flex h-[72px] cursor-pointer touch-none gap-px overflow-visible select-none"
				role="slider"
				tabindex="0"
				aria-label="Playhead"
				aria-valuemin="0"
				aria-valuemax={Math.round(total / 100) / 10}
				aria-valuenow={Math.round(time / 100) / 10}
				onpointerdown={startScrub}
				onpointermove={moveScrub}
				onpointerup={endScrub}
				onpointercancel={endScrub}
			>
				{#each blocks as block (block.id)}
					{@const cover = blockCover(block)}
					<div
						class="relative min-w-0 overflow-hidden rounded-sm bg-surface-1 outline-offset-0 {selectedId === block.id ? 'outline outline-2 outline-signal' : ''}"
						style="flex: {block.duration_ms} 1 0"
						role="presentation"
					>
						{#if cover}<img src={cover.thumbnail_url ?? cover.url} alt="" class="pointer-events-none h-full w-full object-cover opacity-80" loading="lazy" draggable="false" />{/if}
						<span class="absolute top-1 left-1 rounded bg-canvas/80 px-1 font-mono text-sm tabular-nums text-fg">{blockNumber(block, storyline.blocks)}</span>
						<span class="absolute right-2 bottom-1 rounded bg-canvas/80 px-1 font-mono text-sm tabular-nums text-fg">{formatSeconds(block.duration_ms)}</span>
						<span data-handle class="absolute inset-y-0 right-0 w-2 cursor-ew-resize bg-signal/0 hover:bg-signal/60" role="presentation" onpointerdown={(e) => startResize(block, e)}></span>
					</div>
				{/each}
				<span class="pointer-events-none absolute -top-5 -bottom-1 z-10 w-0.5 bg-fg" style="left: {playheadPercent(segments, time)}%"></span>
			</div>
		</div>
	</div>
</div>
