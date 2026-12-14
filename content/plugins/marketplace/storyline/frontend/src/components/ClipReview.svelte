<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import Glyph from './Glyph.svelte';
	import Spin from './Spin.svelte';
	import CommentsPanel from '../review/CommentsPanel.svelte';
	import { clipRangeLabel } from '../board.ts';
	import { formatDuration, formatSeconds } from '../format.ts';
	import { readyVideoUrl } from '../animatic.ts';

	let { storyline, span, go, host, onapprove, onclose } = $props();

	const clip = $derived(span.clip);
	const blocks = $derived(storyline.blocks.filter((b) => clip.block_ids.includes(b.id)).sort((a, b) => a.position - b.position));
	const total = $derived(clip.duration_ms || blocks.reduce((s, b) => s + b.duration_ms, 0) || 1);
	const video = $derived(readyVideoUrl(clip));
	const rev = $derived(clip.revisions.find((r) => r.id === clip.current_revision_id) ?? null);
	const poster = $derived.by(() => {
		const f = blocks[0]?.frames[0];
		const r = f?.revisions.find((x) => x.id === f.current_revision_id);
		return r?.url ?? r?.thumbnail_url ?? null;
	});
	const comments = $derived(storyline.comments.filter((c) => c.subject_kind === 'clip' && c.subject_id === clip.id && c.time_start_ms !== null));
	const ticks = $derived(Array.from({ length: Math.floor(total / 3000) + 1 }, (_, i) => i * 3000));
	const segments = $derived(
		blocks.map((b, i) => {
			const start = blocks.slice(0, i).reduce((s, x) => s + x.duration_ms, 0);
			const f = b.frames[0];
			const r = f?.revisions.find((x) => x.id === f.current_revision_id);
			return { block: b, start, end: start + b.duration_ms, src: r?.thumbnail_url ?? r?.url ?? null, index: storyline.blocks.findIndex((x) => x.id === b.id) + 1 };
		})
	);
	const statusLabel = $derived({ queued: 'Queued', generating: 'Generating', changes_requested: 'Changes requested', approved: 'Approved', done: 'Done' }[clip.status]);
	const statusVariant = $derived(clip.status === 'done' || clip.status === 'approved' ? 'success' : clip.status === 'changes_requested' ? 'warning' : clip.status === 'generating' ? 'signal' : 'neutral');

	let videoEl = $state();
	let current = $state(0);

	const pct = (ms) => `${Math.min(100, Math.max(0, (ms / total) * 100))}%`;
	const seek = (ms) => {
		if (videoEl) videoEl.currentTime = ms / 1000;
	};
</script>

<section class="rounded-lg border border-line bg-surface-1" aria-label="Review clip {clip.title}">
	<div class="flex flex-wrap items-center gap-3 border-b border-line px-4 py-2.5">
		<h2 class="text-base font-semibold text-fg"><span class="mr-1.5 font-mono tabular-nums text-fg-subtle">C{span.number}</span>{clip.title}</h2>
		<HostUi name="Badge" props={{ variant: statusVariant, size: 'sm', class: 'font-mono uppercase tracking-wide' }}>{statusLabel}</HostUi>
		<span class="font-mono text-sm tabular-nums text-fg-muted">{formatSeconds(total)} &middot; blocks {clipRangeLabel(span)}{rev ? ` · v${rev.number}` : ''}</span>
		<span class="ml-auto flex items-center gap-2">
			<HostUi name="Button" props={{ variant: 'secondary', size: 'sm', icon: 'external-link', onclick: () => go({ clip: clip.id }) }}>Open clip</HostUi>
			{#if clip.approved_at}
				<HostUi name="Button" props={{ variant: 'secondary', size: 'sm', onclick: () => onapprove(clip, false) }}>Remove approval</HostUi>
			{:else}
				<HostUi name="Button" props={{ variant: 'primary', size: 'sm', icon: 'check', disabled: !rev || rev.state !== 'ready', onclick: () => onapprove(clip, true) }}>Approve clip</HostUi>
			{/if}
			<HostUi name="IconButton" props={{ icon: 'close', label: 'Close clip review', size: 'sm', onclick: onclose }} />
		</span>
	</div>

	<div class="grid gap-0 md:grid-cols-[160px_minmax(0,1fr)_minmax(280px,360px)]">
		<div class="flex items-start justify-center bg-canvas p-3">
			<div class="relative w-full max-w-[160px] overflow-hidden rounded bg-surface-2" style="aspect-ratio: 9 / 16">
				{#if video}
					<video bind:this={videoEl} src={video} {poster} class="h-full w-full object-contain" controls playsinline preload="metadata" ontimeupdate={() => (current = Math.round((videoEl?.currentTime ?? 0) * 1000))}></video>
				{:else}
					{#if poster}<img src={poster} alt="" class="h-full w-full object-cover opacity-60" draggable="false" />{/if}
					<span class="absolute inset-0 flex flex-col items-center justify-center gap-1.5 px-2 text-center text-sm text-fg-muted">
						{#if clip.status === 'generating'}<Spin size={18} />Generating{:else}<Glyph name="clip" size={18} />Not generated yet{/if}
					</span>
				{/if}
			</div>
		</div>

		<div class="min-w-0 border-line p-4 md:border-x">
			<p class="mb-2 font-mono text-sm tracking-wide text-fg-subtle uppercase">Timeline</p>
			<div class="relative h-14 select-none" role="presentation">
				{#each ticks as t}
					<span class="absolute top-0 font-mono text-sm tabular-nums text-fg-subtle" style="left: {pct(t)}">{formatDuration(t)}</span>
				{/each}
				<div class="absolute right-0 bottom-0 left-0 h-6 rounded bg-surface-2"></div>
				{#each comments as c (c.id)}
					{@const end = c.time_end_ms ?? c.time_start_ms}
					<button
						type="button"
						class="absolute bottom-0 flex h-6 min-w-[22px] items-center justify-center rounded border border-signal bg-signal/20 font-mono text-sm tabular-nums text-signal"
						style="left: {pct(c.time_start_ms)}; width: max(22px, calc({pct(end)} - {pct(c.time_start_ms)}))"
						aria-label="Comment {c.number} at {formatDuration(c.time_start_ms)}"
						onclick={() => seek(c.time_start_ms)}
					>
						{c.number}
					</button>
				{/each}
				{#if video}
					<span class="pointer-events-none absolute -top-0.5 bottom-0 w-px bg-fg" style="left: {pct(current)}"></span>
				{/if}
			</div>
			<div class="mt-3 flex gap-1.5">
				{#each segments as seg (seg.block.id)}
					<button
						type="button"
						class="flex min-w-0 items-center gap-2 rounded border border-line bg-surface-2 p-1.5 text-left hover:border-line-hover"
						style="flex: {seg.block.duration_ms} 1 0"
						onclick={() => seek(seg.start)}
					>
						<span class="flex h-9 w-6 shrink-0 items-center justify-center overflow-hidden rounded bg-canvas">
							{#if seg.src}<img src={seg.src} alt="" class="h-full w-full object-cover" loading="lazy" draggable="false" />{/if}
						</span>
						<span class="min-w-0">
							<span class="block truncate text-base text-fg">{String(seg.index).padStart(2, '0')}</span>
							<span class="block truncate font-mono text-sm tabular-nums text-fg-muted">{formatDuration(seg.start)}&ndash;{formatDuration(seg.end)}</span>
						</span>
					</button>
				{/each}
			</div>
		</div>

		<div class="min-h-[160px] min-w-0">
			<CommentsPanel {storyline} subjectKind="clip" subjectId={clip.id} revisionId={clip.current_revision_id} compact={true} {go} {host} />
		</div>
	</div>
</section>
