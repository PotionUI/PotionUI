<script lang="ts">
	import type { Snippet } from 'svelte';
	import { Alert } from '$lib/components/ui';
	import { formatMoney } from './offerTable';
	import type { RentalSummary } from './rentalSummary';

	let {
		summary,
		waiting = false,
		emptyText = 'Pick a GPU to see what it costs.',
		children
	}: {
		summary: RentalSummary | null;
		waiting?: boolean;
		emptyText?: string;
		children?: Snippet;
	} = $props();
</script>

<div class="space-y-4" data-testid="rental-summary">
	<p class="font-mono text-xs uppercase tracking-[0.06em] text-fg-subtle">Your rental</p>

	{#if summary?.offer}
		<div>
			{#if summary.pricePerHour !== null}
				<p class="font-mono tabular-nums text-fg">
					<span class="text-2xl font-semibold">{formatMoney(summary.pricePerHour)}</span><span class="text-sm text-fg-subtle">/hr{summary.priceNote ? ` ${summary.priceNote}` : ''}</span>
				</p>
			{/if}
			{#if summary.perDay !== null}
				<p class="mt-1 font-mono text-sm tabular-nums text-fg-muted">≈ {formatMoney(summary.perDay)} per day if left running</p>
			{/if}
		</div>

		<dl class="divide-y divide-line text-sm">
			{#each summary.lines as line (line.label)}
				<div class="flex items-baseline justify-between gap-4 py-2">
					<dt class="text-fg-muted">{line.label}</dt>
					<dd class="text-right font-mono tabular-nums text-fg">{line.value}</dd>
				</div>
			{/each}
		</dl>

		{#if summary.outOfStock}
			<Alert variant="warning" density="compact" icon>
				{#if waiting}
					Out of stock right now. Renting waits for capacity, and billing starts when the GPU does.
				{:else}
					Out of stock right now. Turn on "Keep trying" under Advanced to wait for capacity, or renting will fail.
				{/if}
			</Alert>
		{/if}
	{:else}
		<p class="text-sm text-fg-muted">{emptyText}</p>
	{/if}

	{@render children?.()}
</div>
