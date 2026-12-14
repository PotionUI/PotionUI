<script lang="ts">
	import { IconButton, Menu } from '$lib/components/ui';
	import type { MenuItem } from '$lib/components/ui/Menu.svelte';
	import Tooltip from '$lib/components/Tooltip.svelte';
	import { INDEX_MODELS_ICON, stopRowEvent } from './backendIndexing';

	let {
		testing = false,
		indexing = false,
		showMakeDefault = false,
		size = 'md',
		onTest,
		onIndex,
		onMakeDefault,
		compute = null,
		onComputeStart,
		onComputeStop,
		onComputeClone,
		onComputeChangeBid,
		onComputeTerminate
	}: {
		testing?: boolean;
		indexing?: boolean;
		showMakeDefault?: boolean;
		size?: 'sm' | 'md';
		onTest: () => void;
		onIndex: () => void;
		onMakeDefault?: () => void;
		compute?: { primary: 'start' | 'stop' | null; primaryEnabled: boolean; busy: boolean; canClone?: boolean; canChangeBid?: boolean } | null;
		onComputeStart?: () => void;
		onComputeStop?: () => void;
		onComputeClone?: () => void;
		onComputeChangeBid?: () => void;
		onComputeTerminate?: () => void;
	} = $props();

	const items = $derived.by((): MenuItem[] => {
		if (!compute) return [];
		const list: MenuItem[] = [];
		if (compute.primary === 'start') {
			list.push({ id: 'start', label: 'Start compute', icon: 'play', disabled: compute.busy });
		} else if (compute.primary === 'stop') {
			list.push({ id: 'stop', label: 'Stop compute', icon: 'pause', disabled: !compute.primaryEnabled || compute.busy });
		}
		if (compute.canClone) {
			list.push({ id: 'clone', label: 'Rent another GPU', icon: 'copy', disabled: compute.busy });
		}
		if (compute.canChangeBid) {
			list.push({ id: 'bid', label: 'Change bid', icon: 'edit', disabled: compute.busy });
		}
		if (list.length) list.push({ id: 'divider', label: '', separator: true });
		list.push({ id: 'terminate', label: 'Terminate compute', icon: 'trash', danger: true, disabled: compute.busy });
		return list;
	});

	function handleSelect(id: string) {
		if (id === 'start') onComputeStart?.();
		else if (id === 'stop') onComputeStop?.();
		else if (id === 'clone') onComputeClone?.();
		else if (id === 'bid') onComputeChangeBid?.();
		else if (id === 'terminate') onComputeTerminate?.();
	}
</script>

<div
	class="flex items-center gap-1"
	role="presentation"
	data-testid="backend-row-actions"
	onclick={stopRowEvent}
	onkeydown={stopRowEvent}
>
	<Tooltip text={testing ? 'Testing…' : 'Test connection'}>
		<IconButton icon="check" label="Test connection" {size} loading={testing} onclick={onTest} />
	</Tooltip>
	<Tooltip text={indexing ? 'Indexing…' : 'Index models'}>
		<IconButton icon={INDEX_MODELS_ICON} label="Index models" {size} loading={indexing} onclick={onIndex} />
	</Tooltip>
	{#if showMakeDefault && onMakeDefault}
		<Tooltip text="Make default">
			<IconButton icon="star" label="Make default" {size} onclick={onMakeDefault} />
		</Tooltip>
	{/if}
	{#if compute}
		<Menu
			label="Compute actions"
			tooltip="Compute actions"
			icon="cpu"
			{size}
			{items}
			onselect={handleSelect}
			width={208}
		>
			{#snippet trigger({ open, toggle })}
				<IconButton icon="cpu" label="Compute actions" {size} loading={compute.busy} ariaExpanded={open} onclick={toggle} />
			{/snippet}
		</Menu>
	{/if}
</div>
