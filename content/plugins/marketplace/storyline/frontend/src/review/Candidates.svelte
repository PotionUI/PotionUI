<script>
	import Host from './Host.svelte';
	import PendingState from './PendingState.svelte';
	import { generationHref, isTypingTarget, shortId } from './host.ts';
	import { relativeTime } from '../format.ts';
	let { title, candidates, agentLabel = '', busy = false, onPick, onBack, backLabel = '', setLabel = '', moreSets = false, onReject } = $props();
	function focusNode(node) {
		node.focus();
	}

	let rejecting = $state(false);
	let reason = $state('');

	function submitReject(all) {
		const text = reason.trim();
		rejecting = false;
		reason = '';
		onReject?.(text, all);
	}
	let newest = $derived(candidates.reduce((a, b) => (!a || Date.parse(b.created_at) > Date.parse(a.created_at) ? b : a), null));
	let who = $derived(agentLabel || newest?.created_by.label || 'The agent');
	function onKey(event) {
		if (isTypingTarget(event.target) || busy || event.metaKey || event.ctrlKey || event.altKey)
			return;
		const index = Number(event.key) - 1;
		if (!Number.isInteger(index) || index < 0 || index >= candidates.length)
			return;
		const target = candidates[index];
		if (target.state === 'ready') {
			event.preventDefault();
			onPick(target);
		}
	}
</script>

<svelte:window onkeydown={onKey} />

<div class="flex h-full min-h-0 flex-col bg-black" data-candidates>
	<div class="flex flex-wrap items-baseline gap-x-3 gap-y-1 px-5 pt-4">
		<h3 class="text-base font-semibold text-fg">{title} · {candidates.length} candidates{setLabel ? ` · ${setLabel}` : ''}</h3>
		<p class="text-sm text-fg-muted">
			{who} added these {newest ? relativeTime(newest.created_at) : ''}. Pick one; the others move to this frame's history.
		</p>
		{#if onBack}
			<span class="ml-auto"><Host name="Button" props={{ variant: 'ghost', size: 'xs', onclick: onBack, children: backLabel || 'Back' }} /></span>
		{/if}
	</div>
	<div class="flex min-h-0 flex-1 items-center justify-center overflow-auto px-5 py-4">
		<div class="grid w-full max-w-5xl gap-4 max-md:grid-cols-1" style={`grid-template-columns:repeat(${Math.min(candidates.length, 4)}, minmax(0, 1fr))`}>
			{#each candidates as candidate, index (candidate.id)}
				<div class="flex min-w-0 flex-col gap-2" data-candidate={candidate.id}>
					<div class="relative overflow-hidden rounded-lg border border-line-strong bg-surface-1" style={`aspect-ratio:${candidate.width && candidate.height ? `${candidate.width}/${candidate.height}` : '9/16'}`}>
						{#if candidate.state === 'ready' && candidate.url}
							<img class="absolute inset-0 h-full w-full object-cover" src={candidate.url} alt={`Candidate ${index + 1}`} />
						{:else}
							<PendingState revision={candidate} compact />
						{/if}
						<span class="absolute bottom-2 left-2 flex h-6 w-6 items-center justify-center rounded border border-white/70 bg-black/75 font-mono text-sm font-semibold tabular-nums text-white">{index + 1}</span>
					</div>
					<div class="flex items-center justify-between font-mono text-sm tabular-nums text-fg-subtle">
						<span>{candidate.seed !== null ? `seed ${candidate.seed}` : `v${candidate.number}`}</span>
						{#if candidate.generation_id}
							<a class="inline-flex items-center gap-1 hover:text-fg" href={generationHref(candidate.generation_id)} target="_blank" rel="noopener noreferrer" aria-label={`Open generation ${shortId(candidate.generation_id)}`}>
								gen {shortId(candidate.generation_id)} <Host name="Icon" props={{ name: 'external-link', className: 'h-3 w-3' }} />
							</a>
						{/if}
					</div>
					<Host name="Button" props={{ variant: 'secondary', size: 'md', icon: 'check', disabled: busy || candidate.state !== 'ready', onclick: () => onPick(candidate), children: `Pick ${index + 1}` }} />
				</div>
			{/each}
		</div>
	</div>
	{#if onReject}
		<div class="flex flex-wrap items-center justify-center gap-2 px-5 pb-3">
			{#if rejecting}
				<input
					class="h-8 w-80 max-w-full rounded border border-line-strong bg-surface-1 px-2.5 text-base text-fg placeholder:text-fg-subtle focus:border-line-hover focus:outline-none"
					placeholder="What's wrong? The agent will see this"
					aria-label="Reason for rejecting"
					use:focusNode
					bind:value={reason}
					onkeydown={(event) => {
						if (event.key === 'Enter') submitReject(false);
						else if (event.key === 'Escape') {
							event.stopPropagation();
							rejecting = false;
							reason = '';
						}
					}}
				/>
				<Host name="Button" props={{ variant: 'secondary', size: 'sm', disabled: busy, onclick: () => submitReject(false), children: 'Reject set' }} />
				{#if moreSets}<Host name="Button" props={{ variant: 'ghost', size: 'sm', disabled: busy, onclick: () => submitReject(true), children: 'Reject all sets' }} />{/if}
				<Host name="Button" props={{ variant: 'ghost', size: 'sm', onclick: () => ((rejecting = false), (reason = '')), children: 'Cancel' }} />
			{:else}
				<Host name="Button" props={{ variant: 'ghost', size: 'sm', icon: 'close', disabled: busy, onclick: () => (rejecting = true), children: 'Reject all' }} />
			{/if}
		</div>
	{/if}
	<p class="pb-4 text-center text-sm text-fg-muted">
		{#each candidates as _, index (index)}
			<kbd class="mr-1 rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-fg-muted">{index + 1}</kbd>
		{/each}
		pick · you can switch back later
	</p>
</div>
