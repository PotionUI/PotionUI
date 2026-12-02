<script>
	import Host from './Host.svelte';
	import { progressOf, subscribeGeneration } from './host.ts';
	let { revision, compact = false } = $props();
	let progress = $state(null);
	let step = $state('');
	let failed = $derived(revision.state === 'failed');
	$effect(() => {
		const id = revision.generation_id;
		if (!id || revision.state !== 'pending')
			return;
		return subscribeGeneration(id, (event) => {
			if (event.type !== 'generation_status')
				return;
			const next = progressOf(event);
			if (next !== null)
				progress = next;
			if (typeof event.current_step === 'string')
				step = event.current_step.replace(/<<[^>]*>>/g, '').trim();
		});
	});
</script>

<div class="flex h-full w-full flex-col items-center justify-center gap-3 bg-surface-1 px-4 text-center" data-revision-state={revision.state}>
	{#if failed}
		<Host name="Icon" props={{ name: 'warning', className: 'h-6 w-6 text-danger' }} />
		<p class="text-sm text-danger">Generation failed</p>
	{:else}
		<Host name="Spinner" props={{ size: compact ? 'sm' : 'md' }} />
		<p class="font-mono text-sm uppercase tracking-[0.06em] text-fg-subtle">Generating</p>
		{#if progress !== null}
			<div class="h-1 w-32 overflow-hidden rounded bg-surface-3" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow={Math.round(progress * 100)}>
				<div class="h-full bg-signal" style={`width:${Math.round(progress * 100)}%`}></div>
			</div>
			<p class="font-mono text-sm tabular-nums text-fg-muted">{Math.round(progress * 100)}%</p>
		{:else}
			<div class="h-1 w-32 overflow-hidden rounded bg-surface-3"><div class="h-full w-1/3 animate-pulse bg-signal"></div></div>
		{/if}
		{#if step && !compact}<p class="max-w-xs truncate text-sm text-fg-muted">{step}</p>{/if}
	{/if}
</div>
