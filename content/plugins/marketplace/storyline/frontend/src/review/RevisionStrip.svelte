<script>
	import Host from './Host.svelte';
	import { generationHref, shortId } from './host.ts';
	import { relativeTime } from '../format.ts';
	import { canMakeCurrent } from './comments.ts';
	let { revisions, viewedId, currentId, comparing = false, compareIds = [], onSelect, onSetCurrent, onCompare, busy = false } = $props();
	let viewed = $derived(revisions.find((r) => r.id === viewedId) ?? null);
	let canCompare = $derived(revisions.filter((r) => r.state === 'ready').length > 1);
</script>

<div class="flex min-h-[72px] items-center gap-3 border-t border-line bg-surface-1 px-4 py-2 max-md:hidden" data-revision-strip>
	<span class="font-mono text-sm uppercase tracking-[0.06em] text-fg-subtle">Revisions</span>
	<div class="flex min-w-0 items-center gap-1.5 overflow-x-auto" role="listbox" aria-label="Revisions">
		{#each revisions as revision (revision.id)}
			{@const isViewed = revision.id === viewedId}
			{@const isCurrent = revision.id === currentId}
			{@const inCompare = comparing && compareIds.includes(revision.id)}
			<button
				type="button"
				role="option"
				aria-selected={isViewed}
				class="flex shrink-0 items-center gap-2 rounded border p-1 pr-2.5 text-left {revision.candidate_state === 'rejected' ? 'opacity-50' : ''} {isViewed ? 'border-signal bg-signal/5' : inCompare ? 'border-dashed border-signal' : 'border-line-strong bg-surface-2 hover:border-line-hover'}"
				data-revision={revision.id}
				onclick={() => onSelect?.(revision)}
			>
				{#if revision.thumbnail_url}
					<img class="h-10 w-8 rounded-sm object-cover" src={revision.thumbnail_url} alt="" />
				{:else}
					<span class="flex h-10 w-8 items-center justify-center rounded-sm bg-surface-3">
						{#if revision.state === 'pending'}<Host name="Spinner" props={{ size: 'sm' }} />{:else}<Host name="Icon" props={{ name: 'image', className: 'h-4 w-4 text-fg-subtle' }} />{/if}
					</span>
				{/if}
				<span class="flex flex-col leading-tight">
					<span class="font-mono text-sm font-semibold tabular-nums {isViewed ? 'text-signal' : 'text-fg'}">v{revision.number}</span>
					<span class="text-sm text-fg-subtle">{revision.state === 'pending' ? 'generating' : revision.state === 'failed' ? 'failed' : revision.candidate_state === 'rejected' ? 'Rejected' : isCurrent ? 'current' : relativeTime(revision.created_at)}</span>
				</span>
			</button>
		{/each}
	</div>
	{#if canCompare && onCompare}
		<Host name="Button" props={{ variant: comparing ? 'secondary' : 'ghost', size: 'sm', icon: 'editor-compare', pressed: comparing, onclick: onCompare, children: 'Compare' }} />
	{/if}
	{#if viewed && viewed.id !== currentId && canMakeCurrent(viewed) && onSetCurrent}
		<Host name="Button" props={{ variant: 'secondary', size: 'sm', disabled: busy, onclick: () => onSetCurrent?.(viewed), children: 'Make current' }} />
	{/if}
	<span class="ml-auto flex shrink-0 items-center gap-3 font-mono text-sm tabular-nums text-fg-subtle">
		{#if viewed?.generation_id}<span>gen {shortId(viewed.generation_id)}</span>{/if}
		{#if viewed?.seed !== null && viewed?.seed !== undefined}<span>seed {viewed.seed}</span>{/if}
		{#if viewed?.generation_id}
			<a class="inline-flex items-center gap-1 font-sans text-signal hover:underline" href={generationHref(viewed.generation_id)} target="_blank" rel="noopener noreferrer">
				Open generation <Host name="Icon" props={{ name: 'external-link', className: 'h-3 w-3' }} />
			</a>
		{/if}
	</span>
</div>
