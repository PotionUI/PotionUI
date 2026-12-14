<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import Glyph from './Glyph.svelte';
	import Spin from './Spin.svelte';
	import { clipRangeLabel } from '../board.ts';
	import { formatSeconds } from '../format.ts';

	let { span, blocks, progress = null, selected = false, onselect } = $props();

	const clip = $derived(span.clip);
	const covers = $derived(
		blocks
			.filter((b) => clip.block_ids.includes(b.id))
			.map((b) => {
				const frame = b.frames[0];
				const rev = frame?.revisions.find((r) => r.id === frame.current_revision_id);
				return rev?.thumbnail_url ?? rev?.url ?? null;
			})
			.filter(Boolean)
			.slice(0, 3)
	);
	const duration = $derived(clip.duration_ms || blocks.filter((b) => clip.block_ids.includes(b.id)).reduce((s, b) => s + b.duration_ms, 0));
	const variant = $derived(clip.status === 'done' || clip.status === 'approved' ? 'success' : clip.status === 'changes_requested' ? 'warning' : clip.status === 'generating' ? 'signal' : 'neutral');
	const label = $derived({ queued: 'Queued', generating: 'Generating', changes_requested: 'Changes', approved: 'Approved', done: 'Done' }[clip.status]);
</script>

<button
	type="button"
	class="sl-clip flex h-full w-full min-w-0 items-center gap-3 overflow-hidden rounded-lg border bg-surface-1 px-2.5 py-2 text-left {selected ? 'border-signal shadow-raised' : 'border-line hover:border-line-hover'}"
	aria-pressed={selected}
	aria-label="Clip {span.number} {clip.title}"
	onclick={() => onselect?.(clip)}
>
	<span class="relative flex h-12 shrink-0 items-center overflow-hidden rounded bg-canvas">
		{#each covers as src}
			<img {src} alt="" class="h-full w-auto object-cover" loading="lazy" draggable="false" />
		{/each}
		{#if !covers.length}<span class="flex h-12 w-12 items-center justify-center text-fg-subtle"><Glyph name="clip" size={18} /></span>{/if}
		<span class="absolute inset-0 flex items-center justify-center text-fg"><Glyph name="play" size={14} /></span>
	</span>
	<span class="min-w-0 flex-1">
		<span class="block truncate text-base text-fg"><span class="mr-1.5 font-mono tabular-nums text-fg-subtle">C{span.number}</span>{clip.title}</span>
		<span class="block truncate font-mono text-sm tabular-nums text-fg-muted">{formatSeconds(duration)} &middot; {clipRangeLabel(span)}</span>
	</span>
	<span class="flex shrink-0 items-center gap-1.5">
		{#if clip.status === 'generating'}
			<span class="inline-flex items-center gap-1.5 rounded border border-signal/25 bg-signal/10 px-1.5 font-mono text-sm tabular-nums text-signal"><Spin size={12} />{progress !== null ? `${Math.round(progress * 100)}%` : label}</span>
		{:else}
			<HostUi name="Badge" props={{ variant, size: 'sm', class: 'font-mono uppercase tracking-wide' }}>{label}</HostUi>
		{/if}
		{#if clip.open_comments > 0}
			<span class="inline-flex items-center gap-1 rounded border border-warning/25 bg-warning/10 px-1.5 text-sm tabular-nums text-warning"><Glyph name="comment" size={12} />{clip.open_comments}</span>
		{/if}
	</span>
</button>
