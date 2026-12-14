<script>
	import Host from './Host.svelte';
	import MediaStage from './MediaStage.svelte';
	import PinLayer from './PinLayer.svelte';
	import { relativeTime } from '../format.ts';
	let { a, b, currentId = null, mode = 'side', pinsA = [], ghostsB = [], selectedId = null, onMode, onClose, onSelect } = $props();
	let sizes = $state({ a: null, b: null });
	let sizeA = $state(null);
	let sizeB = $state(null);
	let position = $state(50);
	let stage = $state();
	let dragging = $state(false);
	let isVideo = $derived(a.media_type === 'video' || b.media_type === 'video');
	let effective = $derived(isVideo ? 'side' : mode);
	function label(revision) {
		return `${revision.id === currentId ? 'current · ' : ''}${relativeTime(revision.created_at)}`;
	}
	function move(event) {
		if (!dragging || !stage)
			return;
		const rect = stage.getBoundingClientRect();
		position = Math.min(100, Math.max(0, ((event.clientX - rect.left) / rect.width) * 100));
	}
	function down(event) {
		dragging = true;
		event.currentTarget.setPointerCapture(event.pointerId);
	}
	function up() {
		dragging = false;
	}
	function key(event) {
		const step = event.shiftKey ? 10 : 2;
		if (event.key === 'ArrowLeft')
			position = Math.max(0, position - step);
		else if (event.key === 'ArrowRight')
			position = Math.min(100, position + step);
		else
			return;
		event.preventDefault();
		event.stopPropagation();
	}
</script>

<div class="relative flex h-full min-h-0 w-full flex-col bg-black" data-compare-stage={effective}>
	<div class="absolute right-3 top-3 z-30 flex items-center gap-2">
		{#if !isVideo}
			<div class="flex items-center gap-0.5 rounded border border-line-strong bg-canvas/90 p-0.5" role="group" aria-label="Compare mode">
				<button type="button" class="inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-sm {effective === 'side' ? 'bg-surface-3 text-fg' : 'text-fg-muted hover:text-fg'}" aria-pressed={effective === 'side'} onclick={() => onMode?.('side')}>
					<Host name="Icon" props={{ name: 'editor-compare', className: 'h-3.5 w-3.5' }} />Side by side
				</button>
				<button type="button" class="inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-sm {effective === 'swipe' ? 'bg-surface-3 text-fg' : 'text-fg-muted hover:text-fg'}" aria-pressed={effective === 'swipe'} onclick={() => onMode?.('swipe')}>
					<Host name="Icon" props={{ name: 'swap', className: 'h-3.5 w-3.5' }} />Swipe
				</button>
			</div>
		{/if}
		<Host name="IconButton" props={{ icon: 'close', label: 'Close compare', size: 'sm', variant: 'overlay', onclick: onClose }} />
	</div>

	{#if effective === 'side'}
		<div class="grid min-h-0 flex-1 grid-cols-2 gap-4 px-6 pb-12 pt-14 max-md:gap-2 max-md:px-2">
			{#each [{ rev: a, pins: pinsA, ghosts: [], side: 'a' }, { rev: b, pins: [], ghosts: ghostsB, side: 'b' }] as item (item.side)}
				<div class="flex min-h-0 flex-col gap-2" data-compare-side={item.side}>
					<div class="flex items-center justify-center gap-2 text-sm">
						<span class="rounded border px-1.5 py-0.5 font-mono font-semibold tabular-nums {item.rev.id === b.id ? 'border-signal text-signal' : 'border-line-strong text-fg'}">V{item.rev.number}</span>
						<span class="text-fg-muted">{label(item.rev)}</span>
					</div>
					<div class="relative min-h-0 flex-1">
						{#if isVideo && item.rev.state === 'ready' && item.rev.url}
							<video class="absolute inset-0 h-full w-full bg-black object-contain" src={item.rev.url} controls loop muted playsinline></video>
						{:else}
							<MediaStage revision={item.rev} bind:media={sizes[item.side]}>
								<PinLayer pins={item.pins} ghosts={item.ghosts} media={item.rev.width && item.rev.height ? { w: item.rev.width, h: item.rev.height } : (sizes[item.side] ?? null)} {selectedId} {onSelect} />
							</MediaStage>
						{/if}
					</div>
				</div>
			{/each}
		</div>
		<p class="pointer-events-none absolute bottom-3 left-1/2 hidden -translate-x-1/2 whitespace-nowrap text-sm text-fg-muted md:block">
			<kbd class="rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-fg-muted">←</kbd>
			<kbd class="rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-fg-muted">→</kbd>
			step revisions
			<kbd class="ml-2 rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-fg-muted">S</kbd>
			swipe
		</p>
	{:else}
		<div class="relative min-h-0 flex-1 px-0 pb-10 pt-3">
			<div bind:this={stage} class="relative mx-auto h-full w-full" onpointermove={move} onpointerup={up} role="presentation">
				<div class="absolute inset-0">
					<MediaStage revision={b} bind:media={sizeB}>
						<div class="absolute inset-0" style={`clip-path:inset(0 0 0 ${position}%)`}>
							<PinLayer pins={[]} ghosts={ghostsB} media={b.width && b.height ? { w: b.width, h: b.height } : sizeB} {selectedId} {onSelect} />
						</div>
					</MediaStage>
				</div>
				<div class="absolute inset-0" style={`clip-path:inset(0 ${100 - position}% 0 0)`}>
					<MediaStage revision={a} bind:media={sizeA}>
						<PinLayer pins={pinsA} media={a.width && a.height ? { w: a.width, h: a.height } : sizeA} {selectedId} {onSelect} />
					</MediaStage>
				</div>
				<span class="pointer-events-none absolute left-3 top-3 z-20 rounded border border-line-strong bg-canvas/90 px-1.5 py-0.5 font-mono text-sm tabular-nums text-fg">v{a.number} · {relativeTime(a.created_at)}</span>
				<span class="pointer-events-none absolute right-3 top-3 z-20 rounded border border-signal bg-canvas/90 px-1.5 py-0.5 font-mono text-sm tabular-nums text-signal">v{b.number}{b.id === currentId ? ' · current' : ''}</span>
				<div class="pointer-events-none absolute inset-y-0 z-20 w-0.5 bg-white" style={`left:${position}%`}>
					<button
						type="button"
						class="pointer-events-auto absolute left-1/2 top-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 cursor-ew-resize touch-none items-center justify-center rounded border border-line-strong bg-white text-black shadow-raised"
						role="slider"
						aria-label="Swipe divider"
						aria-valuemin="0"
						aria-valuemax="100"
						aria-valuenow={Math.round(position)}
						data-swipe-handle
						onpointerdown={down}
						onkeydown={key}
					>
						<Host name="Icon" props={{ name: 'swap', className: 'h-4 w-4' }} />
					</button>
				</div>
			</div>
		</div>
		<p class="pointer-events-none absolute bottom-3 left-1/2 hidden -translate-x-1/2 whitespace-nowrap text-sm text-fg-muted md:block">Drag the handle · pins follow the side they were made on</p>
	{/if}
</div>
