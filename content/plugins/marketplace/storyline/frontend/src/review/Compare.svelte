<script>
	import BlockFocus from './BlockFocus.svelte';
	import Host from './Host.svelte';
	import { bindHost } from './host.ts';
	let { storyline, blockId, frameId = null, revA, revB, go, back, host = null } = $props();
	$effect.pre(() => {
		bindHost(host);
	});
	let block = $derived(storyline.blocks.find((b) => b.id === blockId) ?? null);
</script>

{#if block}
	<BlockFocus {storyline} {blockId} {frameId} {go} back={() => go({ compare: null })} {host} compare={[revA, revB]} />
{:else}
	<Host name="EmptyState" props={{ page: true, icon: 'image', title: 'Nothing to compare', description: 'This block no longer exists.' }} />
{/if}
