<script lang="ts">
	import Icon from '$lib/components/Icon.svelte';
	import { Button, IconButton, Input } from '$lib/components/ui';
	import { getErrorMessage } from '$lib/utils/logger';
	import { noteTags, saveNoteTags } from '$lib/stores/notes';
	import type { NoteTag, NoteTagScope } from '$lib/types/notes';

	let { onDone }: { onDone: () => void } = $props();

	let rows = $state<NoteTag[]>($noteTags.map((tag) => ({ ...tag })));
	let draft = $state('');
	let saving = $state(false);
	let error = $state<string | null>(null);

	function add() {
		const label = draft.trim();
		if (!label) return;
		rows = [...rows, { key: '', label, scope: 'all' }];
		draft = '';
	}

	function remove(index: number) {
		rows = rows.filter((_, i) => i !== index);
	}

	function toggleScope(index: number) {
		const next: NoteTagScope = rows[index].scope === 'video' ? 'all' : 'video';
		rows = rows.map((row, i) => (i === index ? { ...row, scope: next } : row));
	}

	async function save() {
		saving = true;
		error = null;
		try {
			await saveNoteTags(
				rows
					.filter((row) => row.label.trim())
					.map((row) => ({ key: row.key || undefined, label: row.label.trim(), scope: row.scope }))
			);
			onDone();
		} catch (err) {
			error = getErrorMessage(err, 'Could not save the tag list');
		} finally {
			saving = false;
		}
	}
</script>

<div class="flex flex-col gap-2 rounded border border-line bg-surface-2 p-2" data-note-tag-editor>
	<ul class="flex flex-col gap-1">
		{#each rows as row, index (row.key || `new-${index}`)}
			<li class="flex items-center gap-1.5">
				<div class="min-w-0 flex-1">
					<Input bind:value={row.label} aria-label="Tag name" />
				</div>
				<button
					type="button"
					class="rounded border px-2 py-1 text-sm {row.scope === 'video' ? 'border-signal/50 bg-signal/10 text-signal' : 'border-line text-fg-muted'}"
					aria-pressed={row.scope === 'video'}
					onclick={() => toggleScope(index)}
				>
					Video only
				</button>
				<IconButton icon="trash" label={`Remove ${row.label}`} size="sm" onclick={() => remove(index)} />
			</li>
		{/each}
	</ul>
	<div class="flex items-center gap-1.5">
		<div class="min-w-0 flex-1">
			<Input
				bind:value={draft}
				placeholder="New tag"
				aria-label="New tag"
				onkeydown={(event: KeyboardEvent) => event.key === 'Enter' && (event.preventDefault(), add())}
			/>
		</div>
		<Button size="sm" onclick={add} disabled={!draft.trim()}><Icon name="plus" className="h-3.5 w-3.5" />Add</Button>
	</div>
	{#if error}<p class="text-sm text-danger" role="alert">{error}</p>{/if}
	<div class="flex justify-end gap-1.5">
		<Button variant="ghost" size="sm" onclick={onDone}>Cancel</Button>
		<Button variant="primary" size="sm" onclick={save} loading={saving}>Save list</Button>
	</div>
</div>
