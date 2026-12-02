<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import { blockCover, blockNumber } from '../board.ts';

	let { storyline, onact } = $props();

	const rows = $derived(
		storyline.waiting.map((item) => {
			const block = item.block_id ? storyline.blocks.find((b) => b.id === item.block_id) : null;
			const clip = item.clip_id ? storyline.clips.find((c) => c.id === item.clip_id) : null;
			const cover = block ? blockCover(block) : null;
			const number = clip ? `C${storyline.clips.findIndex((c) => c.id === clip.id) + 1}` : block ? blockNumber(block, storyline.blocks) : '';
			return {
				item,
				title: clip ? clip.title : (block?.title ?? ''),
				number,
				src: cover?.thumbnail_url ?? cover?.url ?? null,
				action: item.kind === 'candidates' ? 'Pick' : item.kind === 'clip_review' ? 'Open' : 'Review'
			};
		})
	);
</script>

<section class="flex min-w-0 flex-col rounded-lg border border-line bg-surface-1" aria-label="Waiting on you">
	<div class="flex items-baseline gap-2 border-b border-line px-4 py-2.5">
		<h2 class="text-base font-semibold text-fg">Waiting on you</h2>
		<span class="font-mono text-sm tabular-nums text-fg-subtle">{rows.length}</span>
		<span class="ml-auto truncate text-sm text-fg-subtle">The agent only animates approved blocks</span>
	</div>
	{#if rows.length === 0}
		<p class="px-4 py-6 text-base text-fg-subtle">Nothing is waiting on you.</p>
	{:else}
		<ul class="divide-y divide-line">
			{#each rows as row (row.item.kind + (row.item.frame_id ?? '') + (row.item.clip_id ?? '') + (row.item.block_id ?? ''))}
				<li class="flex items-center gap-3 px-4 py-2">
					<span class="flex h-10 w-8 shrink-0 items-center justify-center overflow-hidden rounded bg-canvas">
						{#if row.src}<img src={row.src} alt="" class="h-full w-full object-cover" loading="lazy" draggable="false" />{/if}
					</span>
					<span class="min-w-0 flex-1">
						<span class="block truncate text-base text-fg"><span class="mr-1.5 font-mono tabular-nums text-fg-subtle">{row.number}</span>{row.title}</span>
						<span class="block truncate text-sm text-fg-muted">{row.item.summary}</span>
					</span>
					<HostUi name="Button" props={{ variant: 'secondary', size: 'sm', onclick: () => onact(row.item) }}>{row.action}</HostUi>
				</li>
			{/each}
		</ul>
	{/if}
</section>
