<script lang="ts">
	import { formatMoney, formatRate, type SpendStrip } from './computeCost';

	let { strip }: { strip: SpendStrip } = $props();
</script>

<div
	class="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line sm:grid-cols-4"
	data-testid="compute-spend-strip"
>
	<div class="bg-surface-1 px-4 py-3">
		<p class="font-mono text-2xs uppercase tracking-[0.07em] text-fg-subtle">Rented</p>
		<p class="mt-1 font-mono text-base font-semibold tabular-nums text-fg">
			{strip.rented}
			<span class="text-xs font-normal text-fg-subtle">{strip.rented === 1 ? 'GPU' : 'GPUs'}</span>
		</p>
	</div>
	<div class="bg-surface-1 px-4 py-3">
		<p class="font-mono text-2xs uppercase tracking-[0.07em] text-fg-subtle">Billing now</p>
		<p class="mt-1 font-mono text-base font-semibold tabular-nums text-fg">{formatRate(strip.billingNow)}</p>
	</div>
	<div class="bg-surface-1 px-4 py-3">
		<p class="font-mono text-2xs uppercase tracking-[0.07em] text-fg-subtle">Today</p>
		<p class="mt-1 font-mono text-base font-semibold tabular-nums text-fg">
			{strip.today === null ? '—' : formatMoney(strip.today)}
		</p>
	</div>
	<div class="bg-surface-1 px-4 py-3">
		<p class="font-mono text-2xs uppercase tracking-[0.07em] text-fg-subtle">This month</p>
		<p class="mt-1 font-mono text-base font-semibold tabular-nums text-fg">
			{strip.month === null ? '—' : formatMoney(strip.month)}
		</p>
	</div>
</div>
