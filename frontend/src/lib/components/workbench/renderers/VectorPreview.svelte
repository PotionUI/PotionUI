<script lang="ts">
	import Icon from '$lib/components/Icon.svelte';
	import { resolveVectorName, resolveVectorUrl, type VectorFileLike } from './vectorUrl';

	export let file: VectorFileLike | null | undefined = null;

	let failedUrl: string | null = null;

	$: url = resolveVectorUrl(file);
	$: failed = !!url && failedUrl === url;
</script>

<div class="relative flex h-full w-full items-center justify-center" data-testid="vector-preview">
	{#if url && !failed}
		<img
			src={url}
			alt={resolveVectorName(file) ?? 'SVG output'}
			class="h-full w-full object-contain"
			draggable="false"
			decoding="async"
			data-testid="vector-preview-image"
			on:error={() => (failedUrl = url)}
		/>
	{:else}
		<div class="flex flex-col items-center gap-2 text-fg-subtle" data-testid="vector-preview-empty">
			<Icon name="pencil" className="h-10 w-10" strokeWidth={1.5} />
			<span class="text-sm">{url ? 'This SVG could not be displayed' : 'No SVG to show'}</span>
		</div>
	{/if}
</div>
