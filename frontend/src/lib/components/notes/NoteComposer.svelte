<script lang="ts">
	import Icon from '$lib/components/Icon.svelte';
	import { Button, Kbd } from '$lib/components/ui';
	import { describePin } from '$lib/notes/pin';
	import { formatRange } from '$lib/notes/time';
	import { tagsFor } from '$lib/notes/model';
	import type { Composer } from '$lib/notes/session';
	import type { NoteTag } from '$lib/types/notes';
	import TagChips from './TagChips.svelte';
	import TagListEditor from './TagListEditor.svelte';

	const MAX_TEXT = 4000;

	let {
		composer,
		tags,
		isVideo,
		outputLabel,
		onChange,
		onSubmit,
		onCancel
	}: {
		composer: Composer;
		tags: NoteTag[];
		isVideo: boolean;
		outputLabel?: string;
		onChange: (next: Partial<Composer>) => void;
		onSubmit: () => void;
		onCancel: () => void;
	} = $props();

	let editing = $state(false);
	let offered = $derived(tagsFor(isVideo, tags));
	let pinText = $derived(composer.mode === 'none' ? 'No pin' : composer.pin ? describePin(composer.pin) : composer.mode === 'box' ? 'Drag on the image to draw a box' : 'Click the image to drop a point');
	let timeText = $derived(composer.time ? formatRange(composer.time) : 'Whole clip');

	function toggle(key: string) {
		onChange({ tags: composer.tags.includes(key) ? composer.tags.filter((k) => k !== key) : [...composer.tags, key] });
	}

	function keydown(event: KeyboardEvent) {
		if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
			event.preventDefault();
			onSubmit();
		}
	}
</script>

<section class="rounded-lg border border-signal bg-surface-1 shadow-[0_0_0_1px_rgb(var(--signal)/0.35)]" data-note-composer aria-label="New note">
	<header class="flex items-center gap-2 rounded-t-lg border-b border-line px-3 py-2">
		<span class="flex h-6 w-6 items-center justify-center rounded bg-signal-solid text-white"><Icon name="plus" className="h-3.5 w-3.5" strokeWidth={2.5} /></span>
		<h3 class="text-base font-semibold text-fg">New note</h3>
		{#if outputLabel}<span class="ml-auto font-mono text-sm uppercase tabular-nums text-fg-subtle">{outputLabel}</span>{/if}
	</header>

	<div class="flex flex-col gap-3 p-3">
		<div class="flex items-center gap-2 rounded border border-line bg-surface-2 px-2.5 py-1.5 text-sm text-fg-muted" data-note-pin-summary>
			<Icon name={composer.mode === 'none' ? 'ban' : composer.mode === 'box' ? 'expand' : 'pin'} className="h-3.5 w-3.5 shrink-0" />
			<span class="min-w-0 flex-1 truncate font-mono tabular-nums {composer.pin ? 'text-fg' : ''}">{pinText}</span>
			{#if composer.pin}
				<button type="button" class="shrink-0 text-fg-muted hover:text-fg" onclick={() => onChange({ pin: null })}>Remove</button>
			{/if}
		</div>

		{#if isVideo}
			<div class="flex items-center gap-2 rounded border border-line bg-surface-2 px-2.5 py-1.5 text-sm text-fg-muted" data-note-time-summary>
				<Icon name="clock" className="h-3.5 w-3.5 shrink-0" />
				<span class="min-w-0 flex-1 truncate font-mono tabular-nums {composer.time ? 'text-fg' : ''}">{timeText}</span>
				{#if composer.time}
					<button type="button" class="shrink-0 text-fg-muted hover:text-fg" onclick={() => onChange({ time: null })}>Whole clip</button>
				{/if}
			</div>
		{/if}

		<div class="flex flex-col gap-1.5">
			<span class="font-mono text-sm uppercase tracking-wide text-fg-subtle">What is wrong</span>
			{#if editing}
				<TagListEditor onDone={() => (editing = false)} />
			{:else}
				<TagChips tags={offered} selected={composer.tags} onToggle={toggle} onEdit={() => (editing = true)} />
			{/if}
		</div>

		<label class="flex flex-col gap-1.5">
			<span class="font-mono text-sm uppercase tracking-wide text-fg-subtle">Note</span>
			<textarea
				class="input min-h-[84px] resize-y text-base"
				maxlength={MAX_TEXT}
				placeholder="Describe the problem"
				data-note-text
				value={composer.text}
				oninput={(event) => onChange({ text: (event.currentTarget as HTMLTextAreaElement).value, error: null })}
				onkeydown={keydown}
			></textarea>
		</label>
		<div class="flex items-center justify-between gap-2 text-sm text-fg-subtle">
			<span class="font-mono tabular-nums">{composer.text.length} / {MAX_TEXT}</span>
			<span class="inline-flex items-center gap-1 rounded border border-dashed border-line-strong px-1.5 py-0.5"><Icon name="plug" className="h-3 w-3" />Visible to your MCP client</span>
		</div>
		{#if composer.error}<p class="text-sm text-danger" role="alert" data-note-error>{composer.error}</p>{/if}
	</div>

	<footer class="sticky bottom-0 flex items-center justify-between gap-2 rounded-b-lg border-t border-line bg-surface-1 px-3 py-2">
		<Button variant="ghost" size="sm" onclick={onCancel}>Cancel</Button>
		<div class="flex items-center gap-2">
			<span class="max-sm:hidden"><Kbd keys={['⌘', '↵']} /></span>
			<Button variant="primary" size="sm" onclick={onSubmit} loading={composer.saving} disabled={!composer.text.trim()} attrs={{ 'data-note-submit': true }}>Add note</Button>
		</div>
	</footer>
</section>
