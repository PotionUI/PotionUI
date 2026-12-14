<script lang="ts">
	import { Input } from '$lib/components/ui';
	import ConfirmDialog from '$lib/components/modals/ConfirmDialog.svelte';
	import type { ProvisionedCompute } from '$lib/services/admin-api';
	import { CHANGE_BID_TITLE, formatBid, parseBidInput } from './provisionedComputeView';

	let {
		row,
		busy = false,
		onConfirm,
		onCancel
	}: {
		row: ProvisionedCompute;
		busy?: boolean;
		onConfirm: (price: number) => void;
		onCancel: () => void;
	} = $props();

	let text = $state(typeof row.bid_price === 'number' ? String(row.bid_price) : '');
	let price = $derived(parseBidInput(text));
</script>

<ConfirmDialog
	isOpen={true}
	title={CHANGE_BID_TITLE}
	subtitle={`"${row.profile_name}"`}
	sizeClass="md:max-w-md md:w-full"
	{busy}
	submitOnInputEnter
	confirmLabel="Change bid"
	confirmDisabled={price === null}
	onConfirm={() => price !== null && onConfirm(price)}
	{onCancel}
>
	<div class="space-y-2 px-6 py-4">
		<label for="change-bid-price" class="label">Bid ($/hr)</label>
		<Input
			id="change-bid-price"
			bind:value={text}
			type="number"
			min="0.001"
			step="0.001"
			inputmode="decimal"
			class="font-mono tabular-nums"
		/>
		<p class="text-sm text-fg-muted">
			{#if typeof row.bid_price === 'number'}
				Currently {formatBid(row.bid_price)}.
			{/if}
			A higher bid is harder to outbid. It applies to the running machine, and to a paused one as soon as it outranks the others.
		</p>
	</div>
</ConfirmDialog>
