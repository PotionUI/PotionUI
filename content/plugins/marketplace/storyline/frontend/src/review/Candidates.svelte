<script>
	import Host from './Host.svelte';
	import MediaStage from './MediaStage.svelte';
	import PendingState from './PendingState.svelte';
	import { generationHref, isTypingTarget, shortId } from './host.ts';
	import { candidateAspect, stepIndex } from './comments.ts';
	import { relativeTime } from '../format.ts';
	let { title, candidates, agentLabel = '', busy = false, onPick, onBack, backLabel = '', setLabel = '', moreSets = false, onReject } = $props();
	function focusNode(node) {
		node.focus();
	}

	let rejecting = $state(false);
	let reason = $state('');
	let focusedId = $state(null);

	let focusedIndex = $derived(candidates.findIndex((c) => c.id === focusedId));
	let focused = $derived(focusedIndex >= 0 ? candidates[focusedIndex] : null);
	let aspect = $derived(candidateAspect(candidates));
	let newest = $derived(candidates.reduce((a, b) => (!a || Date.parse(b.created_at) > Date.parse(a.created_at) ? b : a), null));
	let who = $derived(agentLabel || newest?.created_by.label || 'The agent');

	function submitReject(all) {
		const text = reason.trim();
		rejecting = false;
		reason = '';
		onReject?.(text, all);
	}
	function open(candidate) {
		focusedId = candidate.id;
	}
	function step(by) {
		const next = stepIndex(candidates.length, focusedIndex, by);
		if (next !== focusedIndex)
			focusedId = candidates[next].id;
	}
	function accept() {
		if (focused && focused.state === 'ready' && !busy)
			onPick(focused);
	}
	function onKey(event) {
		if (isTypingTarget(event.target) || event.metaKey || event.ctrlKey || event.altKey)
			return;
		if (focused) {
			if (event.key === 'ArrowLeft') {
				event.preventDefault();
				step(-1);
			}
			else if (event.key === 'ArrowRight') {
				event.preventDefault();
				step(1);
			}
			else if (event.key === 'Escape' && !busy) {
				event.preventDefault();
				focusedId = null;
			}
			else if (event.key === 'Enter' && !(event.target instanceof HTMLButtonElement || event.target instanceof HTMLAnchorElement)) {
				event.preventDefault();
				accept();
			}
			return;
		}
		if (event.key === 'Escape' && onBack && !rejecting) {
			event.preventDefault();
			onBack();
			return;
		}
		const index = Number(event.key) - 1;
		if (!Number.isInteger(index) || index < 0 || index >= candidates.length)
			return;
		event.preventDefault();
		open(candidates[index]);
	}
</script>

<svelte:window onkeydown={onKey} />

{#if focused}
	<div class="flex h-full min-h-0 flex-col bg-black" data-candidate-viewer={focused.id}>
		<div class="flex flex-wrap items-center gap-x-3 gap-y-2 px-4 py-3">
			<Host name="Button" props={{ variant: 'ghost', size: 'sm', icon: 'chevron-left', disabled: busy, onclick: () => (focusedId = null), children: 'All candidates' }} />
			<span class="font-mono text-sm tabular-nums text-fg-muted">Candidate {focusedIndex + 1} of {candidates.length}</span>
			<span class="font-mono text-sm tabular-nums text-fg-subtle">{focused.seed !== null ? `seed ${focused.seed}` : `v${focused.number}`}</span>
			{#if focused.generation_id}
				<a class="inline-flex items-center gap-1 font-mono text-sm tabular-nums text-fg-subtle hover:text-fg" href={generationHref(focused.generation_id)} target="_blank" rel="noopener noreferrer" aria-label={`Open generation ${shortId(focused.generation_id)}`}>
					gen {shortId(focused.generation_id)} <Host name="Icon" props={{ name: 'external-link', className: 'h-3 w-3' }} />
				</a>
			{/if}
			<div class="ml-auto flex items-center gap-2">
				<Host name="IconButton" props={{ icon: 'chevron-left', label: 'Previous candidate', size: 'sm', disabled: busy || candidates.length < 2, onclick: () => step(-1) }} />
				<Host name="IconButton" props={{ icon: 'chevron-right', label: 'Next candidate', size: 'sm', disabled: busy || candidates.length < 2, onclick: () => step(1) }} />
				<Host name="Button" props={{ variant: 'primary', size: 'md', icon: 'check', loading: busy, disabled: busy || focused.state !== 'ready', onclick: accept, children: 'Accept' }} />
			</div>
		</div>
		<div class="relative min-h-0 flex-1">
			{#key focused.id}
				<MediaStage revision={focused} />
			{/key}
		</div>
		<p class="px-4 py-2 text-center text-sm text-fg-muted">
			<kbd class="mr-1 rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-fg-muted">←</kbd><kbd class="mr-1 rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-fg-muted">→</kbd>
			step · <kbd class="mx-1 rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-fg-muted">Enter</kbd> accept · <kbd class="mx-1 rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-fg-muted">Esc</kbd> back to all candidates
		</p>
	</div>
{:else}
	<div class="flex h-full min-h-0 flex-col bg-black" data-candidates>
		<div class="flex flex-wrap items-baseline gap-x-3 gap-y-1 px-5 pt-4">
			<h3 class="text-base font-semibold text-fg">{title} · {candidates.length} candidates{setLabel ? ` · ${setLabel}` : ''}</h3>
			<p class="text-sm text-fg-muted">
				{who} added these {newest ? relativeTime(newest.created_at) : ''}. Open one to see it larger and accept it; the rest are set aside.
			</p>
			{#if onBack}
				<span class="ml-auto"><Host name="Button" props={{ variant: 'ghost', size: 'xs', onclick: onBack, children: backLabel || 'Back' }} /></span>
			{/if}
		</div>
		<div class="flex min-h-0 flex-1 items-center justify-center overflow-auto px-5 py-4">
			<div class="grid w-full max-w-5xl gap-4 max-md:grid-cols-1" style={`grid-template-columns:repeat(${Math.min(candidates.length, 4)}, minmax(0, 1fr))`}>
				{#each candidates as candidate, index (candidate.id)}
					<div class="flex min-w-0 flex-col gap-2" data-candidate={candidate.id}>
						<button
							type="button"
							class="group relative block w-full overflow-hidden rounded-lg border border-line-strong bg-surface-1 hover:border-line-hover focus-visible:border-signal focus-visible:outline-none"
							style={`aspect-ratio:${aspect}`}
							aria-label={`Open candidate ${index + 1} larger`}
							onclick={() => open(candidate)}
						>
							{#if candidate.state === 'ready' && candidate.thumbnail_url}
								<img class="absolute inset-0 h-full w-full object-contain" src={candidate.thumbnail_url} alt="" />
							{:else if candidate.state === 'ready' && candidate.url && candidate.media_type !== 'video'}
								<img class="absolute inset-0 h-full w-full object-contain" src={candidate.url} alt="" />
							{:else if candidate.state === 'ready'}
								<span class="absolute inset-0 flex items-center justify-center bg-surface-2"><Host name="Icon" props={{ name: 'image', className: 'h-6 w-6 text-fg-subtle' }} /></span>
							{:else}
								<PendingState revision={candidate} compact />
							{/if}
							<span class="absolute bottom-2 left-2 flex h-6 w-6 items-center justify-center rounded border border-white/70 bg-black/75 font-mono text-sm font-semibold tabular-nums text-white">{index + 1}</span>
							<span class="absolute right-2 top-2 flex h-6 w-6 items-center justify-center rounded bg-black/75 text-white opacity-0 group-hover:opacity-100 group-focus-visible:opacity-100">
								<Host name="Icon" props={{ name: 'expand', className: 'h-3.5 w-3.5' }} />
							</span>
						</button>
						<div class="flex items-center justify-between font-mono text-sm tabular-nums text-fg-subtle">
							<span>{candidate.seed !== null ? `seed ${candidate.seed}` : `v${candidate.number}`}</span>
							{#if candidate.generation_id}
								<a class="inline-flex items-center gap-1 hover:text-fg" href={generationHref(candidate.generation_id)} target="_blank" rel="noopener noreferrer" aria-label={`Open generation ${shortId(candidate.generation_id)}`}>
									gen {shortId(candidate.generation_id)} <Host name="Icon" props={{ name: 'external-link', className: 'h-3 w-3' }} />
								</a>
							{/if}
						</div>
					</div>
				{/each}
			</div>
		</div>
		{#if onReject}
			<div class="flex min-h-[40px] flex-wrap items-center justify-center gap-2 px-5 pb-3">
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
					<Host name="Button" props={{ variant: 'secondary', size: 'sm', disabled: busy, onclick: () => submitReject(false), children: moreSets ? 'Reject this set' : 'Reject' }} />
					{#if moreSets}<Host name="Button" props={{ variant: 'ghost', size: 'sm', disabled: busy, onclick: () => submitReject(true), children: 'Reject every set' }} />{/if}
					<Host name="Button" props={{ variant: 'ghost', size: 'sm', onclick: () => ((rejecting = false), (reason = '')), children: 'Cancel' }} />
				{:else}
					<Host name="Button" props={{ variant: 'ghost', size: 'sm', icon: 'close', disabled: busy, onclick: () => (rejecting = true), children: 'Reject these…' }} />
				{/if}
			</div>
		{/if}
		<p class="pb-4 text-center text-sm text-fg-muted">
			{#each candidates as _, index (index)}
				<kbd class="mr-1 rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-fg-muted">{index + 1}</kbd>
			{/each}
			open larger
		</p>
	</div>
{/if}
