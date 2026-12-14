<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import StatusBadge from './StatusBadge.svelte';
	import Glyph from './Glyph.svelte';
	import Spin from './Spin.svelte';
	import { FILTER_CHIPS, blockCover, blockNumber, frameRevision } from '../board.ts';
	import { formatSeconds } from '../format.ts';

	let { storyline, blocks, spans, counts, filter, onfilter, progress, ongo, onmenu, onclip, onadd } = $props();

	const STATUS_COLOR = { draft: 'bg-fg-subtle', changes_requested: 'bg-warning', approved: 'bg-success', in_clip: 'bg-fg', clip_ready: 'bg-fg' };
	const BAR = { queued: 'bg-line-strong', generating: 'bg-signal', changes_requested: 'bg-warning', approved: 'bg-success', done: 'bg-fg-subtle' };

	const rows = $derived.by(() => {
		const out = [];
		let current = null;
		for (const block of blocks) {
			const span = spans.find((s) => s.clip.block_ids.includes(block.id)) ?? null;
			if (span && span.clip.id !== current?.id) out.push({ kind: 'clip', span });
			current = span ? span.clip : null;
			out.push({ kind: 'block', block, span });
		}
		return out;
	});

	function menuFor(block) {
		return [
			{ id: 'open', label: 'Open', icon: 'external-link' },
			{ id: 'frames', label: 'Add frames', icon: 'image' },
			{ id: 'edit', label: 'Edit block', icon: 'edit' },
			{ id: 'toggle', label: block.approved_at ? 'Remove approval' : 'Approve', icon: 'check' },
			{ id: 'left', label: 'Move up', icon: 'arrow-up' },
			{ id: 'right', label: 'Move down', icon: 'arrow-down' },
			{ id: 'sep', label: '', separator: true },
			{ id: 'delete', label: 'Delete block', icon: 'trash', danger: true }
		];
	}
</script>

<div class="flex flex-col">
	<div class="flex gap-1.5 overflow-x-auto px-4 py-2.5" role="group" aria-label="Filter blocks by status">
		{#each FILTER_CHIPS as chip (chip.id)}
			{@const n = chip.id === 'all' ? storyline.blocks.length : counts[chip.id]}
			{#if chip.id !== 'in_clip' || n > 0}
				<button type="button" aria-pressed={filter === chip.id} class="inline-flex shrink-0 items-center gap-1.5 rounded border px-2 py-1 text-sm {filter === chip.id ? 'border-signal bg-signal/10 text-signal' : 'border-line-strong text-fg-muted'}" onclick={() => onfilter(chip.id)}>
					{#if chip.id !== 'all'}<span class="h-1.5 w-1.5 rounded-sm {STATUS_COLOR[chip.id]}"></span>{/if}
					{chip.label}<span class="font-mono tabular-nums opacity-80">{n}</span>
				</button>
			{/if}
		{/each}
	</div>

	{#if blocks.length === 0}
		<div class="px-4 py-8 text-center">
			<p class="mb-3 text-base text-fg-subtle">{storyline.blocks.length ? 'No blocks match this filter.' : 'No blocks yet.'}</p>
			<HostUi name="Button" props={{ variant: 'primary', size: 'sm', icon: 'plus', onclick: onadd }}>Add block</HostUi>
		</div>
	{:else}
		<ul class="flex flex-col">
			{#each rows as row (row.kind === 'clip' ? `c${row.span.clip.id}` : row.block.id)}
				{#if row.kind === 'clip'}
					{@const clip = row.span.clip}
					<li class="flex items-center gap-2 border-y border-line bg-surface-1 px-4 py-2">
						<button type="button" class="flex min-w-0 flex-1 items-center gap-2 text-left" onclick={() => onclip(clip)}>
							<span class="text-fg-muted"><Glyph name="clip" size={14} /></span>
							<span class="min-w-0 truncate text-base text-fg"><span class="mr-1.5 font-mono tabular-nums text-fg-subtle">C{row.span.number}</span>{clip.title}</span>
						</button>
						<span class="font-mono text-sm tabular-nums text-fg-muted">{formatSeconds(clip.duration_ms || 0)}</span>
						{#if clip.status === 'generating'}
							{@const pending = progress[clip.revisions.find((r) => r.state === 'pending')?.generation_id]}
							<span class="inline-flex items-center gap-1.5 rounded border border-signal/25 bg-signal/10 px-1.5 font-mono text-sm tabular-nums text-signal"><Spin size={12} />{pending != null ? `${Math.round(pending * 100)}%` : 'Generating'}</span>
						{:else}
							<HostUi name="Badge" props={{ variant: clip.status === 'done' || clip.status === 'approved' ? 'success' : clip.status === 'changes_requested' ? 'warning' : 'neutral', size: 'sm', class: 'font-mono uppercase tracking-wide' }}>{{ queued: 'Queued', changes_requested: 'Changes', approved: 'Approved', done: 'Done' }[clip.status]}</HostUi>
						{/if}
						{#if clip.open_comments > 0}
							<span class="inline-flex items-center gap-1 rounded border border-warning/25 bg-warning/10 px-1.5 text-sm tabular-nums text-warning"><Glyph name="comment" size={12} />{clip.open_comments}</span>
						{/if}
					</li>
				{:else}
					{@const block = row.block}
					<li class="flex border-b border-line">
						<span class="w-1 shrink-0 {row.span ? BAR[row.span.clip.status] : 'bg-transparent'}" aria-hidden="true"></span>
						<div class="flex min-w-0 flex-1 items-start gap-3 px-3 py-3">
							<button type="button" class="flex shrink-0 gap-1" aria-label="Open block {blockNumber(block, storyline.blocks)}" onclick={() => ongo(block)}>
								{#each block.frames.slice(0, 3) as frame (frame.id)}
									{@const rev = frameRevision(frame)}
									<span class="h-[84px] w-[48px] overflow-hidden rounded bg-surface-2">
										{#if rev}<img src={rev.thumbnail_url ?? rev.url} alt="" class="h-full w-full object-cover" loading="lazy" draggable="false" />{/if}
									</span>
								{/each}
								{#if block.frames.length === 0}<span class="flex h-[84px] w-[48px] items-center justify-center rounded border border-dashed border-line-strong text-fg-subtle"><Glyph name="image" size={16} /></span>{/if}
							</button>
							<button type="button" class="min-w-0 flex-1 text-left" onclick={() => ongo(block)}>
								<span class="block text-base text-fg"><span class="mr-1.5 font-mono tabular-nums text-fg-subtle">{blockNumber(block, storyline.blocks)}</span>{block.title}</span>
								<span class="mt-1.5 flex items-center gap-2">
									<StatusBadge status={block.status} />
									<span class="font-mono text-sm tabular-nums text-fg-muted">{formatSeconds(block.duration_ms)}</span>
								</span>
							</button>
							<HostUi name="Menu" props={{ label: `Block ${blockNumber(block, storyline.blocks)} actions`, items: menuFor(block), onselect: (id) => onmenu(block, id), size: 'sm' }} />
						</div>
					</li>
				{/if}
			{/each}
		</ul>
		<div class="px-4 py-4">
			<HostUi name="Button" props={{ variant: 'secondary', size: 'sm', icon: 'plus', onclick: onadd }}>Add block</HostUi>
		</div>
	{/if}
</div>
