<script>
	import Glyph from './Glyph.svelte';
	import { blockCover, blockNumber, sortedBlocks } from '../board.ts';
	import { relativeTime } from '../format.ts';

	let { storyline, go } = $props();

	let showResolved = $state(false);

	const groups = $derived.by(() => {
		const out = [];
		const keep = (c) => showResolved || c.status !== 'resolved';
		for (const block of sortedBlocks(storyline.blocks)) {
			const items = storyline.comments.filter((c) => keep(c) && ((c.subject_kind === 'block' && c.subject_id === block.id) || (c.subject_kind === 'frame' && block.frames.some((f) => f.id === c.subject_id))));
			if (items.length) out.push({ key: block.id, title: block.title, number: blockNumber(block, storyline.blocks), src: blockCover(block), items, open: () => go({ block: block.id }) });
		}
		storyline.clips.forEach((clip, i) => {
			const items = storyline.comments.filter((c) => keep(c) && c.subject_kind === 'clip' && c.subject_id === clip.id);
			if (items.length) out.push({ key: clip.id, title: clip.title, number: `C${i + 1}`, src: null, items, open: () => go({ clip: clip.id }) });
		});
		return out;
	});
	const resolvedCount = $derived(storyline.comments.filter((c) => c.status === 'resolved').length);
</script>

<div class="flex h-full min-h-0 flex-col">
	<div class="min-h-0 flex-1 overflow-y-auto">
		{#if groups.length === 0}
			<p class="px-4 py-6 text-base text-fg-subtle">No open comments. Pin one on a picture or clip to start a review.</p>
		{:else}
			{#each groups as group (group.key)}
				<section class="border-b border-line">
					<button type="button" class="flex w-full items-center gap-3 px-4 py-2.5 text-left hover:bg-surface-2" onclick={group.open}>
						<span class="flex h-10 w-8 shrink-0 items-center justify-center overflow-hidden rounded bg-canvas">
							{#if group.src}<img src={group.src.thumbnail_url ?? group.src.url} alt="" class="h-full w-full object-cover" loading="lazy" draggable="false" />{:else}<Glyph name="clip" size={14} />{/if}
						</span>
						<span class="min-w-0 flex-1 truncate text-base text-fg"><span class="mr-1.5 font-mono tabular-nums text-fg-subtle">{group.number}</span>{group.title}</span>
						<span class="font-mono text-sm tabular-nums text-fg-muted">{group.items.length}</span>
					</button>
					<ul class="px-4 pb-2">
						{#each group.items as c (c.id)}
							<li class="flex gap-2 py-1.5">
								<span class="mt-0.5 flex h-5 min-w-5 shrink-0 items-center justify-center rounded border border-line-strong px-1 font-mono text-sm tabular-nums text-fg-muted">{c.number}</span>
								<span class="min-w-0 flex-1">
									<span class="block text-base text-fg-muted">{c.text}</span>
									<span class="font-mono text-sm tabular-nums text-fg-subtle">{c.author.kind === 'agent' ? c.author.label : 'You'} &middot; {relativeTime(c.created_at)} &middot; {c.status}</span>
								</span>
							</li>
						{/each}
					</ul>
				</section>
			{/each}
		{/if}
	</div>
	{#if resolvedCount > 0}
		<div class="border-t border-line px-4 py-2">
			<button type="button" class="text-sm text-fg-muted hover:text-fg" aria-pressed={showResolved} onclick={() => (showResolved = !showResolved)}>{showResolved ? 'Hide' : 'Show'} {resolvedCount} resolved</button>
		</div>
	{/if}
</div>
