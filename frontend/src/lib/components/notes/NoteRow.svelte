<script lang="ts">
	import Icon from '$lib/components/Icon.svelte';
	import { Badge } from '$lib/components/ui';
	import { timeAgo } from '$lib/utils/relativeTime';
	import { formatRange } from '$lib/notes/time';
	import { markerLabel, newFromClaude, shortId, sourceLabel, tagLabel } from '$lib/notes/model';
	import type { Note, NoteTag } from '$lib/types/notes';

	let {
		note,
		tags,
		selected = false,
		dimmed = false,
		onSelect,
		onOpen
	}: {
		note: Note;
		tags: NoteTag[];
		selected?: boolean;
		dimmed?: boolean;
		onSelect: (note: Note) => void;
		onOpen: (note: Note) => void;
	} = $props();

	let resolved = $derived(note.status === 'resolved');
	let fresh = $derived(newFromClaude(note));
	let rerun = $derived(note.linked_generation_ids[0] ?? null);
	let when = $derived(formatRange(note.time));
</script>

<div
	class="relative flex gap-2.5 border-b border-line px-3 py-2.5 transition-colors {selected ? 'bg-surface-2 shadow-[inset_2px_0_0_rgb(var(--signal))]' : 'hover:bg-surface-2/50'} {dimmed ? 'opacity-60' : ''}"
	data-note-row={note.id}
	data-selected={selected ? 'true' : undefined}
	role="listitem"
>
	<button
		type="button"
		class="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded border font-mono text-sm font-semibold tabular-nums {selected
			? 'border-signal bg-signal-solid text-white'
			: 'border-line-strong bg-surface-2 text-fg-muted'}"
		aria-label={markerLabel(note)}
		aria-pressed={selected}
		onclick={() => onSelect(note)}
	>
		{note.number}
	</button>

	<div class="min-w-0 flex-1">
		<button type="button" class="block w-full text-left" onclick={() => (selected ? onOpen(note) : onSelect(note))}>
			<span class="flex items-start gap-1.5">
				<span class="flex min-w-0 flex-1 flex-wrap items-center gap-1.5">
				{#each note.tags as key (key)}
					<span class="rounded border border-line bg-surface-2 px-1.5 text-sm text-fg-muted">{tagLabel(key, tags)}</span>
				{/each}
				{#if when}
					<span class="inline-flex items-center gap-1 rounded border border-line bg-surface-2 px-1.5 font-mono text-sm font-semibold tabular-nums text-fg" data-note-time>
						<Icon name="clock" className="h-3 w-3 text-fg-subtle" />
						{when}
					</span>
				{/if}
				</span>
				<span class="shrink-0">
					<Badge variant={resolved ? 'success' : 'signal'} size="sm" class="uppercase tracking-wide">
						{#if resolved}<Icon name="check" className="h-3 w-3" strokeWidth={2.5} />{/if}
						{resolved ? 'Resolved' : 'Open'}
					</Badge>
				</span>
			</span>
			<span class="mt-1 block break-words text-base leading-5 {resolved ? 'text-fg-muted' : 'text-fg'}">{note.text}</span>
		</button>

		<div class="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-sm text-fg-subtle">
			{#if note.origin === 'mcp'}
				<span class="inline-flex items-center gap-1 text-fg-muted"><Icon name="plug" className="h-3 w-3" />{sourceLabel(note)}</span>
			{:else}
				<span class="text-fg-muted">You</span>
			{/if}
			<span class="font-mono tabular-nums">{timeAgo(note.created_at)}</span>
			{#if fresh}
				<button type="button" class="inline-flex items-center gap-1 text-signal hover:underline" data-note-new onclick={() => onOpen(note)}>
					<span class="h-1.5 w-1.5 rounded-full bg-signal" aria-hidden="true"></span>
					<Icon name="chat" className="h-3 w-3" />
					{fresh}
				</button>
			{:else if note.message_count > 0}
				<button type="button" class="inline-flex items-center gap-1 hover:text-fg" onclick={() => onOpen(note)}>
					<Icon name="chat" className="h-3 w-3" />
					<span class="font-mono tabular-nums">{note.message_count}</span>
				</button>
			{/if}
			{#if rerun}
				<span class="inline-flex items-center gap-1"><Icon name="refresh" className="h-3 w-3" />rerun <span class="font-mono tabular-nums">{shortId(rerun)}</span></span>
			{/if}
		</div>
	</div>
</div>
