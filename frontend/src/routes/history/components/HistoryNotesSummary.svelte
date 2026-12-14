<script lang="ts">
	import { historyStore } from '$lib/stores/history';

	let active = $derived(!!$historyStore.filters.hasOpenNotes);

	function clear() {
		historyStore.setFilter('hasOpenNotes', false);
		void historyStore.loadGenerations();
	}
</script>

{#if active}
	<div class="flex items-center gap-3 px-4 py-2 text-sm text-fg-muted" data-history-notes-summary>
		<span>Showing generations with open notes</span>
		<button type="button" class="text-signal hover:underline" onclick={clear}>Clear filter</button>
	</div>
{/if}
