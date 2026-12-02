<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import { checkGroup } from '../board.ts';
	import { formatSeconds } from '../format.ts';

	let { storyline, ids, ongroup, onapprove, ondelete, onclear } = $props();

	const check = $derived(checkGroup(storyline.blocks, storyline.clips, ids));
	const total = $derived(storyline.blocks.filter((b) => ids.includes(b.id)).reduce((s, b) => s + b.duration_ms, 0));
</script>

<div class="fixed bottom-4 left-1/2 z-30 flex -translate-x-1/2 items-center gap-2 rounded-xl border border-line-strong bg-surface-2 py-2 pr-2 pl-4 shadow-floating" role="toolbar" aria-label="Selected blocks">
	<span class="mr-2 font-mono text-sm tabular-nums text-fg">{ids.length} selected &middot; {formatSeconds(total)}</span>
	<HostUi name="Button" props={{ variant: 'primary', size: 'sm', icon: 'film', disabled: !check.ok, onclick: ongroup }}>Group into clip</HostUi>
	<HostUi name="Button" props={{ variant: 'ghost', size: 'sm', icon: 'check', onclick: onapprove }}>Approve</HostUi>
	<HostUi name="Button" props={{ variant: 'ghost', size: 'sm', icon: 'trash', onclick: ondelete }}>Delete</HostUi>
	<HostUi name="IconButton" props={{ icon: 'close', label: 'Clear selection', size: 'sm', onclick: onclear }} />
</div>
