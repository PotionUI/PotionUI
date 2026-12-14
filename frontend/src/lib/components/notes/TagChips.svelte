<script lang="ts">
	import Icon from '$lib/components/Icon.svelte';
	import type { NoteTag } from '$lib/types/notes';

	let {
		tags,
		selected,
		onToggle,
		onEdit,
		ariaLabel = 'Tags'
	}: {
		tags: NoteTag[];
		selected: string[];
		onToggle: (key: string) => void;
		onEdit?: () => void;
		ariaLabel?: string;
	} = $props();
</script>

<div class="flex flex-wrap gap-1.5" role="group" aria-label={ariaLabel}>
	{#each tags as tag (tag.key)}
		{@const on = selected.includes(tag.key)}
		<button
			type="button"
			class="inline-flex items-center gap-1 rounded border px-2 py-0.5 text-sm transition-colors {on
				? 'border-signal/50 bg-signal/10 text-signal'
				: 'border-line bg-surface-2 text-fg-muted hover:border-line-hover hover:text-fg'}"
			aria-pressed={on}
			data-note-tag={tag.key}
			onclick={() => onToggle(tag.key)}
		>
			{#if on}<Icon name="check" className="h-3 w-3" strokeWidth={2.5} />{/if}
			{tag.label}
		</button>
	{/each}
	{#if onEdit}
		<button
			type="button"
			class="inline-flex items-center gap-1 rounded border border-dashed border-line-strong px-2 py-0.5 text-sm text-fg-subtle transition-colors hover:text-fg"
			data-note-edit-tags
			onclick={onEdit}
		>
			<Icon name="tag" className="h-3 w-3" />
			Edit list
		</button>
	{/if}
</div>
