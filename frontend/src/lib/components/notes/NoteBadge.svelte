<script lang="ts">
	import Icon from '$lib/components/Icon.svelte';
	import { formatSeconds } from '$lib/notes/time';

	let {
		open,
		reply = false,
		durationSeconds = null,
		class: className = ''
	}: {
		open: number;
		reply?: boolean;
		durationSeconds?: number | null;
		class?: string;
	} = $props();
</script>

{#if open > 0 || reply || durationSeconds}
	<div class="pointer-events-none flex items-center gap-1 {className}" data-note-badges>
		{#if open > 0}
			<span
				class="inline-flex items-center gap-1 rounded bg-black/70 px-1.5 py-0.5 font-mono text-sm tabular-nums text-white backdrop-blur-sm"
				data-note-badge
				aria-label={`${open} open ${open === 1 ? 'note' : 'notes'}`}
			>
				<Icon name="chat" className="h-3 w-3" />
				{open}
			</span>
		{/if}
		{#if reply}
			<span
				class="inline-flex items-center gap-1 rounded bg-black/70 px-1.5 py-0.5 text-sm font-medium text-white backdrop-blur-sm"
				data-note-reply-badge
			>
				<span class="h-1.5 w-1.5 rounded-full bg-signal" aria-hidden="true"></span>
				Reply
			</span>
		{/if}
		{#if durationSeconds}
			<span class="rounded bg-black/70 px-1.5 py-0.5 font-mono text-sm tabular-nums text-white backdrop-blur-sm" data-note-duration>
				{formatSeconds(durationSeconds * 1000)}
			</span>
		{/if}
	</div>
{/if}
