<script lang="ts">
	import Icon from '$lib/components/Icon.svelte';
	import { Button, EmptyState, LoadErrorState, SegmentedControl } from '$lib/components/ui';
	import { countNotes, eyebrow, filterNotes, groupLibraryNotes, tagsFor, type NoteFilter } from '$lib/notes/model';
	import { allNotes, type NotesSession, type NotesSessionState } from '$lib/notes/session';
	import { noteTags } from '$lib/stores/notes';
	import type { Note, NoteOutputGroup } from '$lib/types/notes';
	import NoteComposer from './NoteComposer.svelte';
	import NoteRow from './NoteRow.svelte';
	import NoteThread from './NoteThread.svelte';
	import TagChips from './TagChips.svelte';

	let {
		session,
		s,
		thumbFor,
		thumbBlur,
		stageUrl = null,
		stageAspect = 1,
		onOpenGeneration
	}: {
		session: NotesSession;
		s: NotesSessionState;
		thumbFor?: (index: number) => string | null;
		thumbBlur?: (index: number) => boolean;
		stageUrl?: string | null;
		stageAspect?: number;
		onOpenGeneration: (generationId: string) => void;
	} = $props();

	let tagsOpen = $state(false);
	let isVideo = $derived(s.mediaType === 'video');
	let all = $derived(allNotes(s));
	let counts = $derived(s.loaded ? countNotes(all) : s.counts);
	let tagOptions = $derived(tagsFor(isVideo, $noteTags));
	let selectedIndex = $derived(all.findIndex((note) => note.id === s.selectedId));
	let outputLabel = $derived(s.outputs.length > 1 ? `Output ${s.currentOutput + 1} of ${s.outputs.length}` : s.outputs.length === 1 ? 'Output 1 of 1' : '');

	type Section = { key: string; label: string; index?: number; group?: NoteOutputGroup; notes: Note[]; viewing: boolean; kind: 'output' | 'source' | 'own' };

	let sections = $derived.by<Section[]>(() => {
		if (s.outputs.length > 0) {
			return s.outputs
				.map((group) => ({
					key: group.output_id,
					label: `Output ${group.output_index + 1} of ${s.outputs.length}`,
					index: group.output_index,
					group,
					notes: filterNotes(group.notes, s.filter, s.tagFilter),
					viewing: group.output_index === s.currentOutput,
					kind: 'output' as const
				}))
				.filter((section) => section.notes.length > 0 || section.viewing);
		}
		return groupLibraryNotes(s.libraryNotes).map((group) => ({
			key: group.key,
			label: group.label,
			notes: filterNotes(group.notes, s.filter, s.tagFilter),
			viewing: group.kind === 'own',
			kind: group.kind
		}));
	});

	let hasAnyNotes = $derived(all.length > 0);
	let filtering = $derived(s.filter !== 'all' || s.tagFilter.length > 0);

	function pick(filter: string) {
		session.setFilter(filter as NoteFilter);
	}

	function openThread(note: Note) {
		session.selectNote(note);
		session.openThread(note.id);
	}

	function addNote() {
		session.startComposer();
	}
</script>

<section class="flex flex-col md:h-full md:overflow-y-auto" data-notes-panel aria-label="Notes">
	{#if s.threadOpen}
		<NoteThread
			detail={s.detail}
			loading={s.detailLoading}
			error={s.detailError}
			position={selectedIndex + 1}
			number={all[selectedIndex]?.number ?? s.detail?.number ?? 0}
			total={all.length}
			tags={$noteTags}
			cropUrl={stageUrl}
			mediaAspect={stageAspect}
			{outputLabel}
			sending={s.sending}
			onBack={() => session.closeThread()}
			onReply={(text) => session.reply(s.selectedId!, text)}
			onStatus={(status) => session.setStatus(s.selectedId!, status)}
			onDelete={() => session.remove(s.selectedId!)}
			{onOpenGeneration}
			onRetry={() => s.selectedId && session.loadDetail(s.selectedId)}
		/>
	{:else}
		{#if s.composer}
			<div class="p-3 pb-0">
				<NoteComposer
					composer={s.composer}
					tags={$noteTags}
					{isVideo}
					outputLabel={outputLabel}
					onChange={(next) => session.updateComposer(next)}
					onSubmit={() => session.submitComposer()}
					onCancel={() => session.cancelComposer()}
				/>
			</div>
		{/if}

		{#if s.detailError}
			<div class="mx-3 mt-3 flex items-start gap-2 rounded border border-danger/25 bg-danger/10 px-2.5 py-1.5 text-sm text-danger" role="alert" data-notes-error>
				<span class="min-w-0 flex-1">{s.detailError}</span>
				<button type="button" class="shrink-0 text-fg-muted hover:text-fg" onclick={() => session.dismissError()}>Dismiss</button>
			</div>
		{/if}

		<div class="px-3 py-3 md:flex md:min-h-0 md:flex-1 md:flex-col {s.composer ? 'pointer-events-none opacity-50' : ''}" aria-hidden={s.composer ? 'true' : undefined} inert={s.composer ? true : undefined}>
			<div class="flex items-center gap-2 px-1 pb-2">
				<Icon name="chat" className="h-4 w-4 text-signal" />
				<h2 class="text-base font-semibold text-fg">Notes</h2>
				<span class="font-mono text-sm uppercase tabular-nums tracking-wide text-fg-subtle" data-notes-eyebrow>{eyebrow(counts)}</span>
				<Button size="sm" icon="chat" class="ml-auto" onclick={addNote} attrs={{ 'data-note-add': true }}>Add note</Button>
			</div>

			<div class="flex items-center justify-between gap-2 pb-2">
				<SegmentedControl
					variant="toggle"
					ariaLabel="Note status"
					selected={s.filter}
					onSelect={pick}
					items={[
						{ id: 'all', label: 'All', count: counts.total },
						{ id: 'open', label: 'Open', count: counts.open },
						{ id: 'resolved', label: 'Resolved', count: counts.resolved }
					]}
				/>
				<Button variant="ghost" size="sm" icon="tag" pressed={tagsOpen || s.tagFilter.length > 0} onclick={() => (tagsOpen = !tagsOpen)} ariaExpanded={tagsOpen}>
					Tags{s.tagFilter.length > 0 ? ` · ${s.tagFilter.length}` : ''}
				</Button>
			</div>
			{#if tagsOpen}
				<div class="pb-2">
					<TagChips tags={tagOptions} selected={s.tagFilter} onToggle={(key) => session.toggleTagFilter(key)} ariaLabel="Filter by tag" />
				</div>
			{/if}

			{#if s.loading && !s.loaded}
				<div class="flex flex-col gap-px overflow-hidden rounded-lg border border-line" data-notes-loading>
					{#each [0, 1, 2] as row (row)}
						<div class="flex animate-pulse gap-2.5 border-b border-line px-3 py-3">
							<span class="h-6 w-6 rounded bg-surface-3"></span>
							<span class="flex flex-1 flex-col gap-1.5">
								<span class="h-3 w-24 rounded bg-surface-3"></span>
								<span class="h-3 w-full rounded bg-surface-3"></span>
							</span>
						</div>
					{/each}
				</div>
			{:else if s.error && !s.loaded}
				<LoadErrorState message={s.error} onRetry={() => session.load()} retrying={s.loading} />
			{:else if !hasAnyNotes}
				<div class="rounded-lg border border-line bg-surface-1">
					<EmptyState
						compact
						icon="chat"
						title={s.outputs.length > 0 ? 'No notes on this output' : 'No notes on this item'}
						description="Pin what is wrong and your MCP client can read it, fix it and answer here."
					>
						{#snippet actions()}
							<Button size="sm" icon="chat" onclick={addNote}>Add note</Button>
						{/snippet}
					</EmptyState>
				</div>
			{:else}
				<div class="overflow-hidden rounded-lg border border-line bg-surface-1 md:min-h-0 md:flex-1 md:overflow-y-auto" data-notes-list>
					{#each sections as section (section.key)}
						<div role="group" aria-label={section.label}>
						{#if section.index !== undefined}
							<button
								type="button"
								class="flex w-full items-center gap-2 border-b border-line bg-surface-1 px-3 py-2 text-left text-base hover:bg-surface-2/50"
								data-note-group={section.index}
								aria-current={section.viewing ? 'true' : undefined}
								onclick={() => session.hooks.viewOutput?.(section.index!)}
							>
								<span class="relative h-5 w-5 shrink-0 overflow-hidden rounded bg-surface-3">
									{#if (thumbFor?.(section.index) ?? section.group?.thumbnail_url)}
										<img
											src={thumbFor?.(section.index) ?? section.group?.thumbnail_url ?? ''}
											alt=""
											class="h-full w-full object-cover {thumbBlur?.(section.index) ? 'blur-sm' : ''}"
										/>
									{:else}
										<Icon name={section.group?.media_type === 'video' ? 'video' : 'image'} className="h-3 w-3 text-fg-subtle" />
									{/if}
								</span>
								<span class="text-fg">{section.label}</span>
								{#if section.viewing}<span class="text-signal">· viewing</span>{/if}
								<span class="ml-auto font-mono text-sm tabular-nums text-fg-subtle">{section.notes.length}</span>
							</button>
						{:else}
							<div class="flex items-center gap-2 border-b border-line px-3 py-2 text-base" data-note-group={section.kind}>
								<span class="text-fg">{section.label}</span>
								<span class="ml-auto font-mono text-sm tabular-nums text-fg-subtle">{section.notes.length}</span>
							</div>
						{/if}
						<div role="list">
						{#each section.notes as note (note.id)}
							<NoteRow
								{note}
								tags={$noteTags}
								selected={note.id === s.selectedId}
								dimmed={note.status === 'resolved'}
								onSelect={(n) => session.selectNote(n)}
								onOpen={openThread}
							/>
						{/each}
						</div>
						{#if section.notes.length === 0}
							<p class="border-b border-line px-3 py-3 text-sm text-fg-subtle">{filtering ? 'No notes match this filter.' : 'No notes here yet.'}</p>
						{/if}
						</div>
					{/each}
					{#if sections.length === 0}
						<p class="px-3 py-3 text-sm text-fg-subtle">No notes match this filter.</p>
					{/if}
				</div>
			{/if}
		</div>
	{/if}
</section>
