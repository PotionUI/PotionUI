<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import FrameThumb from './FrameThumb.svelte';
	import StatusBadge from './StatusBadge.svelte';
	import Glyph from './Glyph.svelte';
	import { frameRevision, frameTag, frameVersion, pendingCandidates, pendingRevision, blockNumber } from '../board.ts';
	import { formatSeconds } from '../format.ts';
	import * as api from '../api.ts';
	import { refresh } from '../store.svelte.ts';
	import { toast } from '../review/host.ts';

	let { block, blocks, height, ratio, selected = false, selecting = false, dragging = false, dropSide = null, ongo, onselect, onmenu, ondragstart, ondragover, ondrop, ondragend, oncandidates } = $props();

	const number = $derived(blockNumber(block, blocks));
	const candidateFrame = $derived(block.frames.find((f) => pendingCandidates(f).length > 0) ?? null);
	let rejecting = $state(false);
	async function rejectSet(frame) {
		if (rejecting) return;
		rejecting = true;
		try {
			await api.rejectCandidates(frame.id, { candidate_group: pendingCandidates(frame)[0]?.candidate_group });
			await refresh();
		} catch (error) {
			toast('error', api.errorMessage(error, 'Could not reject the candidates'));
			await refresh();
		} finally {
			rejecting = false;
		}
	}
	const candidateCount = $derived(candidateFrame ? pendingCandidates(candidateFrame).length : 0);
	const comments = $derived(block.open_comments + block.addressed_comments);

	const MENU = $derived([
		{ id: 'open', label: 'Open', icon: 'external-link' },
		{ id: 'frames', label: 'Add frames', icon: 'image' },
		{ id: 'edit', label: 'Edit block', icon: 'edit' },
		{ id: 'toggle', label: block.approved_at ? 'Remove approval' : 'Approve', icon: 'check' },
		{ id: 'left', label: 'Move left', icon: 'arrow-left' },
		{ id: 'right', label: 'Move right', icon: 'arrow-right' },
		{ id: 'sep', label: '', separator: true },
		{ id: 'delete', label: 'Delete block', icon: 'trash', danger: true }
	]);

	function keydown(event) {
		if (event.target !== event.currentTarget) return;
		if (event.key === 'Enter') ongo?.(block);
		if (event.key === ' ') {
			event.preventDefault();
			onselect?.(block, event);
		}
	}
</script>

<div
	class="sl-card group relative flex min-w-[176px] flex-col rounded-lg border bg-surface-1 {selected ? 'border-signal' : 'border-line'} {dragging ? 'opacity-40' : ''}"
	class:sl-drop-before={dropSide === 'before'}
	class:sl-drop-after={dropSide === 'after'}
	role="group"
	aria-label="Block {number} {block.title}"
	data-block={block.id}
	draggable="true"
	{ondragstart}
	{ondragover}
	{ondrop}
	{ondragend}
>
	<div class="flex items-center gap-2 border-b border-line px-2 py-1.5">
		<input
			type="checkbox"
			class="sl-check {selecting || selected ? '' : 'opacity-0 group-hover:opacity-100 focus:opacity-100'}"
			checked={selected}
			aria-label="Select block {number}"
			onclick={(e) => onselect?.(block, e)}
		/>
		<button type="button" class="min-w-0 flex-1 truncate text-left text-base text-fg hover:text-signal" onclick={() => ongo?.(block)}>
			<span class="mr-1.5 font-mono tabular-nums text-fg-subtle">{number}</span>{block.title}
		</button>
		<HostUi name="Menu" props={{ label: `Block ${number} actions`, items: MENU, onselect: (id) => onmenu?.(block, id), size: 'xs' }} />
	</div>

	<div class="relative flex flex-1 items-center justify-center gap-1.5 bg-canvas p-2" role="presentation" onkeydown={keydown}>
		{#if block.frames.length === 0}
			<button type="button" class="flex flex-col items-center justify-center gap-1.5 rounded border border-dashed border-line-strong text-sm text-fg-muted hover:border-line-hover hover:text-fg" style="height: {height}px; width: {Math.round(height * ratio)}px" onclick={() => onmenu?.(block, 'frames')}>
				<Glyph name="image" size={18} />
				Add frames
			</button>
		{:else}
			{#each block.frames as frame, i (frame.id)}
				{#if i > 0}
					<span class="text-fg-subtle"><Glyph name="arrowRight" size={12} /></span>
				{/if}
				<FrameThumb
					revision={frameRevision(frame) ?? pendingRevision(frame)}
					tag={frameTag(frame, i, block.frames)}
					version={frameVersion(frame)}
					{height}
					{ratio}
					pending={Boolean(pendingRevision(frame)) && !frameRevision(frame)}
					ring={frame.open_comments > 0}
					onclick={() => ongo?.(block, frame)}
				/>
			{/each}
		{/if}
		{#if candidateFrame}
			<div class="absolute right-2 bottom-2 left-2 flex items-center gap-1">
				<button type="button" class="flex min-w-0 flex-1 items-center gap-1.5 rounded border border-signal bg-canvas/90 px-2 py-1 text-sm text-signal" onclick={() => oncandidates?.(block, candidateFrame)}>
					<Glyph name="image" size={12} />
					<span class="truncate">{candidateCount} candidates to pick</span>
				</button>
				<button type="button" class="rounded border border-line-strong bg-canvas/90 px-2 py-1 text-sm text-fg-muted hover:text-fg" aria-label="Reject these candidates" disabled={rejecting} onclick={() => rejectSet(candidateFrame)}>Reject</button>
			</div>
		{/if}
	</div>

	<div class="flex items-center gap-2 border-t border-line px-2 py-1.5">
		<StatusBadge status={block.status} />
		{#if comments > 0}
			<span class="inline-flex items-center gap-1 rounded border border-warning/25 bg-warning/10 px-1.5 text-sm tabular-nums text-warning" aria-label="{comments} comments">
				<Glyph name="comment" size={12} />{comments}
			</span>
		{/if}
		<span class="ml-auto font-mono text-sm tabular-nums text-fg-muted">{formatSeconds(block.duration_ms)}</span>
	</div>
</div>

<style>
	.sl-card {
		scroll-margin: 16px;
	}
	.sl-drop-before::before,
	.sl-drop-after::after {
		content: '';
		position: absolute;
		top: 0;
		bottom: 0;
		width: 3px;
		border-radius: 2px;
		background: rgb(var(--signal));
	}
	.sl-drop-before::before {
		left: -9px;
	}
	.sl-drop-after::after {
		right: -9px;
	}
	.sl-check {
		width: 14px;
		height: 14px;
		accent-color: rgb(var(--signal-solid));
		cursor: pointer;
	}
</style>
