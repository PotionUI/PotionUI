<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import Dialog from './Dialog.svelte';
	import { nextFrameLetters, blockNumber, rolesForAdd } from '../board.ts';

	let { block, blocks, items, onsubmit, onclose } = $props();

	let mode = $state('angles');
	let busy = $state(false);
	let error = $state('');

	const MODES = [
		{ id: 'angles', label: 'Angles' },
		{ id: 'first_last', label: 'First → last' },
		{ id: 'reference', label: 'Reference' }
	];
	const number = $derived(blockNumber(block, blocks));
	const roles = $derived(rolesForAdd(mode, items.length));
	const preview = $derived(
		mode === 'angles'
			? nextFrameLetters(block.frames.length, items.length).map((l) => `${number}·${l}`).join(' and ')
			: roles.map((r) => `${number}·${r === 'first' ? 'FIRST' : r === 'last' ? 'LAST' : r === 'reference' ? 'REF' : 'A'}`).join(' and ')
	);

	async function submit() {
		busy = true;
		error = '';
		try {
			await onsubmit({ roles, items });
		} catch (e) {
			error = e?.message || 'Could not add the frames';
			busy = false;
		}
	}
</script>

<Dialog title="Add {items.length} {items.length === 1 ? 'frame' : 'frames'} to {number} · {block.title}" {onclose} width={480}>
	<div class="flex flex-col gap-4">
		<div class="flex flex-wrap gap-2 rounded-lg bg-canvas p-3">
			{#each items as item, i}
				<span class="relative h-20 w-14 overflow-hidden rounded bg-surface-2">
					{#if item.thumb}<img src={item.thumb} alt="" class="h-full w-full object-cover" draggable="false" />{/if}
					<span class="absolute top-1 right-1 rounded bg-canvas/80 px-1 font-mono text-sm tabular-nums text-fg">{i + 1}</span>
				</span>
			{/each}
		</div>
		<div class="flex flex-col gap-1.5">
			<span class="text-sm text-fg-muted">Add as</span>
			<HostUi name="SegmentedControl" props={{ items: MODES, selected: mode, onSelect: (id) => (mode = id), ariaLabel: 'Add frames as', variant: 'toggle', size: 'sm' }} />
			<p class="text-sm text-fg-subtle">Becomes {preview}</p>
		</div>
		{#if error}<p class="text-sm text-danger" role="alert">{error}</p>{/if}
	</div>
	{#snippet footer()}
		<HostUi name="Button" props={{ variant: 'ghost', onclick: onclose }}>Cancel</HostUi>
		<HostUi name="Button" props={{ variant: 'primary', icon: 'plus', loading: busy, onclick: submit }}>Add {items.length} {items.length === 1 ? 'frame' : 'frames'}</HostUi>
	{/snippet}
</Dialog>
