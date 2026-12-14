<script lang="ts">
	import type { StatTile } from './computeCost';

	let { tiles }: { tiles: StatTile[] } = $props();
</script>

{#if tiles.length > 0}
	<div
		class="grid gap-px overflow-hidden rounded-lg border border-line bg-line"
		style="grid-template-columns: repeat(auto-fit, minmax(8.5rem, 1fr));"
		data-testid="compute-stat-strip"
	>
		{#each tiles as tile (tile.key)}
			<div class="min-w-0 bg-surface-1 px-4 py-3">
				<p class="font-mono text-2xs uppercase tracking-[0.07em] text-fg-subtle">{tile.label}</p>
				<p class="mt-1 truncate font-mono text-base font-semibold tabular-nums text-fg">{tile.value}</p>
				{#if tile.sub}
					<p class="mt-0.5 truncate text-xs text-fg-subtle">{tile.sub}</p>
				{/if}
			</div>
		{/each}
	</div>
{/if}
