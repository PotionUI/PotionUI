<script lang="ts">
	import { IconButton } from '$lib/components/ui';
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
		onComputeTerminate
	}: {
		testing?: boolean;
		indexing?: boolean;
		showMakeDefault?: boolean;
		size?: 'sm' | 'md';
		onTest: () => void;
		onIndex: () => void;
		onMakeDefault?: () => void;
		compute?: { primary: 'start' | 'stop' | null; primaryEnabled: boolean; busy: boolean; canClone?: boolean } | null;
		onComputeStart?: () => void;
		onComputeStop?: () => void;
		onComputeClone?: () => void;
		onComputeTerminate?: () => void;
	} = $props();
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
		{#if compute.primary === 'start'}
			<Tooltip text="Start compute">
				<IconButton icon="play" label="Start compute" {size} loading={compute.busy} onclick={onComputeStart} />
			</Tooltip>
		{:else if compute.primary === 'stop'}
			<Tooltip text="Stop compute">
				<IconButton
					icon="pause"
					label="Stop compute"
					{size}
					disabled={!compute.primaryEnabled || compute.busy}
					onclick={onComputeStop}
				/>
			</Tooltip>
		{/if}
		{#if compute.canClone}
			<Tooltip text="Rent another GPU">
				<IconButton icon="copy" label="Rent another GPU" {size} disabled={compute.busy} onclick={onComputeClone} />
			</Tooltip>
		{/if}
		<Tooltip text="Terminate compute">
			<IconButton icon="trash" label="Terminate compute" {size} disabled={compute.busy} onclick={onComputeTerminate} />
		</Tooltip>
	{/if}
</div>
