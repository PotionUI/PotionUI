<script>
	import Host from './Host.svelte';
	import { frameTitle, pendingCandidateGroup } from './comments.ts';
	let { frames, activeId, comments = [], onSelect, onAdd } = $props();
	function current(frame) {
		return frame.revisions.find((r) => r.id === frame.current_revision_id) ?? null;
	}
	function isNew(frame) {
		const revision = current(frame);
		if (!revision || revision.created_by.kind !== 'agent')
			return false;
		return comments.some((c) => c.status === 'addressed' && c.addressed_revision_id === revision.id);
	}
	function split(frame, index) {
		const [letter, ...rest] = frameTitle(frame, index).split(' · ');
		return { letter, name: rest.join(' · ') };
	}
</script>

<aside class="flex w-[132px] shrink-0 flex-col gap-3 overflow-y-auto border-r border-line bg-surface-1 p-2 max-md:hidden" aria-label="Frames" data-frames-rail>
	<p class="font-mono text-sm uppercase tracking-[0.06em] text-fg-subtle">Frames</p>
	{#each frames as frame, index (frame.id)}
		{@const revision = current(frame)}
		{@const candidates = pendingCandidateGroup(frame)}
		{@const label = split(frame, index)}
		<button
			type="button"
			class="group flex flex-col gap-1.5 rounded border p-1.5 text-left {frame.id === activeId ? 'border-signal bg-signal/5' : 'border-transparent hover:border-line-strong'}"
			aria-pressed={frame.id === activeId}
			data-frame={frame.id}
			onclick={() => onSelect?.(frame)}
		>
			<span class="relative block overflow-hidden rounded-sm bg-surface-2" style={`aspect-ratio:${revision?.width && revision?.height ? `${revision.width}/${revision.height}` : '9/16'}`}>
				{#if revision?.thumbnail_url ?? revision?.url}
					<img class="h-full w-full object-cover" src={revision?.thumbnail_url ?? revision?.url} alt="" />
				{:else if candidates.length > 0 && (candidates[0].thumbnail_url ?? candidates[0].url)}
					<img class="h-full w-full object-cover" src={candidates[0].thumbnail_url ?? candidates[0].url} alt="" />
				{:else}
					<span class="flex h-full w-full items-center justify-center">
						{#if revision?.state === 'pending'}<Host name="Spinner" props={{ size: 'sm' }} />{:else}<Host name="Icon" props={{ name: 'image', className: 'h-5 w-5 text-fg-subtle' }} />{/if}
					</span>
				{/if}
				{#if isNew(frame)}
					<span class="absolute right-1 top-1 rounded border border-line-strong bg-canvas/90 px-1 font-mono text-sm text-fg" data-frame-new>new</span>
				{/if}
				{#if candidates.length > 0}
					<span class="absolute bottom-1 left-1 inline-flex items-center gap-1 rounded bg-canvas/90 px-1 font-mono text-sm tabular-nums text-fg" data-frame-candidates>
						<Host name="Icon" props={{ name: 'copy', className: 'h-3 w-3' }} />{candidates.length}
					</span>
				{/if}
			</span>
			<span class="flex items-baseline justify-between gap-1 text-sm">
				<span class="truncate {frame.id === activeId ? 'text-signal' : 'text-fg-muted'}"><span class="font-semibold">{label.letter}</span>{label.name ? ` · ${label.name}` : ''}</span>
				<span class="shrink-0 font-mono tabular-nums text-fg-subtle">{candidates.length > 0 && !revision ? `${candidates.length} cand.` : revision ? `v${revision.number}` : ''}</span>
			</span>
		</button>
	{/each}
	{#if onAdd}
		<button type="button" class="flex items-center justify-center gap-1.5 rounded border border-dashed border-line-strong px-2 py-2.5 text-sm text-fg-muted hover:border-line-hover hover:text-fg" onclick={onAdd}>
			<Host name="Icon" props={{ name: 'plus', className: 'h-3.5 w-3.5' }} />Add frame
		</button>
	{/if}
</aside>
