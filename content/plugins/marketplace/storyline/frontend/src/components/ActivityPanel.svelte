<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import Glyph from './Glyph.svelte';
	import { dayBucket } from '../board.ts';
	import { relativeTime } from '../format.ts';

	let { items, loading = false, seen = 0, error = '' } = $props();

	let filter = $state('all');

	const FILTERS = $derived([
		{ id: 'all', label: 'All' },
		{ id: 'agent', label: 'Agent' },
		{ id: 'user', label: 'You' }
	]);
	const visible = $derived(items.filter((a) => filter === 'all' || a.actor.kind === filter));
	const newCount = $derived(items.filter((a) => Date.parse(a.created_at) > seen).length);
	const groups = $derived.by(() => {
		const out = [];
		for (const item of visible) {
			const day = dayBucket(item.created_at);
			const last = out[out.length - 1];
			if (last && last.day === day) last.items.push(item);
			else out.push({ day, items: [item] });
		}
		return out;
	});
</script>

<div class="flex h-full min-h-0 flex-col">
	<div class="flex items-center gap-2 border-b border-line px-4 py-2.5">
		<HostUi name="SegmentedControl" props={{ items: FILTERS, selected: filter, onSelect: (id) => (filter = id), ariaLabel: 'Filter activity', variant: 'toggle', size: 'sm' }} />
		{#if newCount > 0}<span class="ml-auto font-mono text-sm tabular-nums text-signal">{newCount} new</span>{/if}
	</div>
	<div class="min-h-0 flex-1 overflow-y-auto">
		{#if error}
			<p class="px-4 py-6 text-base text-danger">{error}</p>
		{:else if loading && !items.length}
			<p class="px-4 py-6 text-base text-fg-subtle">Loading activity</p>
		{:else if !visible.length}
			<p class="px-4 py-6 text-base text-fg-subtle">No activity yet.</p>
		{:else}
			{#each groups as group (group.day)}
				<h3 class="px-4 pt-3 pb-1 font-mono text-sm tracking-wide text-fg-subtle uppercase">{group.day}</h3>
				<ul>
					{#each group.items as item (item.id)}
						{@const fresh = Date.parse(item.created_at) > seen}
						<li class="flex gap-3 border-l-2 px-4 py-2.5 {fresh ? 'border-signal' : 'border-transparent'}">
							<span class="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded bg-surface-3 text-fg-muted"><Glyph name={item.actor.kind === 'agent' ? 'plug' : 'user'} size={14} /></span>
							<span class="min-w-0">
								<span class="block text-base text-fg">{item.summary}</span>
								<span class="mt-0.5 flex items-center gap-1.5 text-sm text-fg-muted">
									{item.actor.kind === 'agent' ? `${item.actor.label} · MCP` : 'You'}
									<span class="font-mono tabular-nums text-fg-subtle">{relativeTime(item.created_at)}</span>
								</span>
							</span>
						</li>
					{/each}
				</ul>
			{/each}
		{/if}
	</div>
</div>
