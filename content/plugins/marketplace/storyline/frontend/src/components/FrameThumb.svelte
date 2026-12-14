<script>
	import Spin from './Spin.svelte';

	let { revision, tag = '', version = 0, height = 245, ratio = 0.5625, pending = false, ring = false, onclick, label = '' } = $props();

	const src = $derived(revision ? (revision.thumbnail_url ?? revision.url) : null);
	const w = $derived(Math.round(height * ratio));
	let failed = $state(false);

	$effect(() => {
		src;
		failed = false;
	});
</script>

<button
	type="button"
	class="relative shrink-0 overflow-hidden rounded bg-surface-2 outline-offset-2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-signal {ring ? 'ring-1 ring-warning' : ''}"
	style="height: {height}px; width: {w}px"
	aria-label={label || `Open frame ${tag}`}
	{onclick}
>
	{#if src && !failed}
		<img {src} alt="" class="h-full w-full object-contain" loading="lazy" draggable="false" onerror={() => (failed = true)} />
	{/if}
	{#if pending || (!src && revision?.state === 'pending')}
		<span class="absolute inset-0 flex items-center justify-center bg-canvas/60 text-signal"><Spin size={18} /></span>
	{:else if !src || failed}
		<span class="absolute inset-0 flex items-center justify-center text-sm text-fg-subtle">{revision?.state === 'failed' ? 'Failed' : 'No image'}</span>
	{/if}
	{#if version > 1}
		<span class="absolute top-1 right-1 rounded bg-canvas/80 px-1 font-mono text-sm tabular-nums text-fg">v{version}</span>
	{/if}
	{#if tag}
		<span class="absolute bottom-1 left-1 rounded bg-canvas/80 px-1 font-mono text-sm tracking-wide text-fg">{tag}</span>
	{/if}
</button>
