<script lang="ts">
	import { libraryStore } from '$lib/stores/library';

	let active = $derived(!!$libraryStore.filters.hasOpenNotes);

	function clear() {
		libraryStore.setFilter('hasOpenNotes', false);
		void libraryStore.load();
	}
</script>

{#if active}
	<div class="flex items-center gap-3 bg-canvas px-4 py-2 text-sm text-fg-muted" data-library-notes-summary>
		<span>Showing library items with open notes</span>
		<button type="button" class="text-signal hover:underline" onclick={clear}>Clear filter</button>
	</div>
{/if}
