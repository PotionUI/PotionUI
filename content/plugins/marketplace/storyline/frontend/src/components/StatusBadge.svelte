<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import Glyph from './Glyph.svelte';
	import { STATUS_SHORT } from '../board.ts';

	let { status } = $props();

	const variant = $derived(status === 'approved' ? 'success' : status === 'changes_requested' ? 'warning' : 'neutral');
	const clipped = $derived(status === 'in_clip' || status === 'clip_ready');
</script>

<HostUi name="Badge" props={{ variant, size: 'sm', dot: status === 'draft' || status === 'changes_requested', class: 'font-mono uppercase tracking-wide' }}>
	<span class="inline-flex items-center gap-1">
		{#if status === 'approved'}<Glyph name="check" size={12} />{/if}
		{#if clipped}<Glyph name="clip" size={12} />{/if}
		{STATUS_SHORT[status]}
	</span>
</HostUi>
