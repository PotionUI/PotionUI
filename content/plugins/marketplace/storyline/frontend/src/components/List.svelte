<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import Glyph from './Glyph.svelte';
	import Spin from './Spin.svelte';
	import FormDialog from './FormDialog.svelte';
	import { STATUS_ORDER } from '../board.ts';
	import { formatDuration, relativeTime } from '../format.ts';
	import { mountButtons, confirmAction, toast } from '../host.ts';
	import * as api from '../api.ts';

	let { storylines, loading, error, onopen, onreload, navigate } = $props();

	let q = $state('');
	let filter = $state('all');
	let creating = $state(false);
	let renaming = $state(null);

	const SEG = { draft: 'bg-fg-subtle', changes_requested: 'bg-warning', approved: 'bg-success', in_clip: 'bg-fg', clip_ready: 'bg-fg' };
	const MENU = [
		{ id: 'open', label: 'Open', icon: 'external-link' },
		{ id: 'rename', label: 'Rename', icon: 'edit' },
		{ id: 'sep', label: '', separator: true },
		{ id: 'delete', label: 'Delete storyline', icon: 'trash', danger: true }
	];

	const needs = $derived(storylines.filter((s) => s.waiting_count > 0));
	const working = $derived(storylines.filter((s) => s.working));
	const done = $derived(storylines.filter((s) => s.block_count > 0 && s.status_counts.clip_ready === s.block_count));
	const shown = $derived(
		storylines
			.filter((s) => (filter === 'needs' ? s.waiting_count > 0 : filter === 'working' ? s.working : filter === 'done' ? needsDone(s) : true))
			.filter((s) => !q.trim() || s.title.toLowerCase().includes(q.trim().toLowerCase()))
	);
	const filters = $derived([
		{ id: 'all', label: 'All', count: storylines.length },
		{ id: 'needs', label: 'Needs review', count: needs.length },
		{ id: 'working', label: 'Agent working', count: working.length },
		{ id: 'done', label: 'Done', count: done.length }
	]);

	function needsDone(s) {
		return s.block_count > 0 && s.status_counts.clip_ready === s.block_count;
	}

	function segments(s) {
		return STATUS_ORDER.flatMap((status) => Array.from({ length: s.status_counts[status] ?? 0 }, () => status));
	}

	async function action(s, id) {
		if (id === 'open') return onopen(s.id);
		if (id === 'rename') {
			renaming = s;
			return;
		}
		if (id === 'delete') {
			const ok = await confirmAction({
				title: 'Delete storyline',
				message: `Delete “${s.title}” with all its blocks, frames, clips and comments? Your generated pictures stay in History.`,
				confirmLabel: 'Delete storyline',
				variant: 'danger'
			});
			if (!ok) return;
			try {
				await api.deleteStoryline(s.id);
				onreload();
			} catch (e) {
				toast('error', api.errorMessage(e, 'Could not delete the storyline'));
			}
		}
	}

	async function create(values) {
		const made = await api.createStoryline({ title: values.title.trim(), brief: values.brief.trim(), aspect: values.aspect });
		creating = false;
		onopen(made.id);
	}
</script>

<div class="flex h-full min-h-0 flex-col bg-canvas">
	<header class="flex flex-wrap items-center gap-3 border-b border-line px-4 py-3 md:px-6">
		<HostUi name="PageTitle" props={{ title: 'Storylines', count: storylines.length, countLabel: 'storylines', countLabelOne: 'storyline' }} />
		{#if storylines.length > 0}
			<div class="ml-2 hidden w-72 md:block">
				<HostUi name="Input" props={{ value: q, placeholder: 'Search storylines', oninput: (e) => (q = e.currentTarget.value), 'aria-label': 'Search storylines', type: 'search' }} />
			</div>
		{/if}
		<span class="ml-auto"><HostUi name="Button" props={{ variant: 'primary', icon: 'plus', onclick: () => (creating = true) }}>New storyline</HostUi></span>
	</header>

	<div class="sl-canvas min-h-0 flex-1 overflow-y-auto">
		{#if loading && !storylines.length}
			<div class="flex h-full items-center justify-center text-fg-muted"><Spin size={20} /></div>
		{:else if error && !storylines.length}
			<div class="flex h-full flex-col items-center justify-center gap-3 p-6 text-center">
				<p class="text-base text-danger">{error}</p>
				<HostUi name="Button" props={{ variant: 'secondary', onclick: onreload }}>Try again</HostUi>
			</div>
		{:else if storylines.length === 0}
			<div class="flex h-full flex-col items-center justify-center gap-6 p-6">
				<HostUi
					name="EmptyState"
					props={{
						title: 'No storylines yet',
						description: 'When an agent plans a sequence over MCP, it lays it out here: frames in blocks, new revisions as it fixes them, clips once you approve. You can also start one yourself from History or Library.',
						icon: 'layers',
						actions: {
							slot: (el) =>
								mountButtons(el, [
									{ label: 'New storyline', variant: 'primary', icon: 'plus', onclick: () => (creating = true) },
									{ label: 'Open History', icon: 'clock', onclick: () => navigate('/history') }
								])
						}
					}}
				/>
				<ol class="grid w-full max-w-[480px] grid-cols-1 gap-2 sm:grid-cols-3">
					{#each [['1 · Agent plans', 'Images go into blocks, left to right.'], ['2 · You review', 'Pin comments, resolve, approve.'], ['3 · Agent animates', 'Approved blocks become clips.']] as [head, body]}
						<li class="rounded-lg border border-line bg-surface-1 p-3">
							<p class="font-mono text-sm font-semibold text-fg">{head}</p>
							<p class="mt-1 text-sm text-fg-muted">{body}</p>
						</li>
					{/each}
				</ol>
			</div>
		{:else}
			<div class="p-4 md:p-6">
				<div class="mb-4 flex flex-wrap items-center gap-2">
					<div class="flex flex-wrap gap-1.5" role="group" aria-label="Filter storylines">
						{#each filters as f (f.id)}
							<button type="button" aria-pressed={filter === f.id} class="inline-flex items-center gap-1.5 rounded border px-2.5 py-1 text-sm {filter === f.id ? 'border-signal bg-signal/10 text-signal' : 'border-line-strong text-fg-muted hover:border-line-hover hover:text-fg'}" onclick={() => (filter = f.id)}>
								{f.label}<span class="font-mono tabular-nums opacity-80">{f.count}</span>
							</button>
						{/each}
					</div>
					<div class="ml-auto hidden items-center gap-3 text-sm text-fg-muted lg:flex">
						{#each [['draft', 'Draft'], ['changes_requested', 'Changes requested'], ['approved', 'Approved'], ['clip_ready', 'Clip ready']] as [k, label]}
							<span class="inline-flex items-center gap-1.5"><span class="h-2 w-2 rounded-sm {SEG[k]}"></span>{label}</span>
						{/each}
					</div>
				</div>

				{#if shown.length === 0}
					<p class="py-10 text-center text-base text-fg-subtle">No storylines match.</p>
				{:else}
					<ul class="grid gap-4 [grid-template-columns:repeat(auto-fill,minmax(300px,1fr))]">
						{#each shown as s (s.id)}
							<li class="relative flex flex-col overflow-hidden rounded-lg border border-line bg-surface-1 hover:border-line-hover">
								<button type="button" class="flex h-[132px] items-center justify-center bg-canvas" aria-label="Open {s.title}" onclick={() => onopen(s.id)}>
									{#if s.cover_thumbnails?.length}
										<span class="flex h-full w-full gap-1 overflow-hidden p-1">
											{#each s.cover_thumbnails.slice(0, 8) as src}<img {src} alt="" class="h-full w-auto shrink-0 rounded-sm object-contain" loading="lazy" draggable="false" />{/each}
										</span>
									{:else if s.cover_thumbnail_url}
										<img src={s.cover_thumbnail_url} alt="" class="h-full w-full object-contain" loading="lazy" draggable="false" />
									{:else}
										<span class="text-fg-subtle"><Glyph name="image" size={24} /></span>
									{/if}
								</button>
								<div class="flex flex-col gap-2.5 p-3">
									<div class="flex items-start gap-2">
										<button type="button" class="min-w-0 flex-1 truncate text-left text-md font-semibold text-fg hover:text-signal" onclick={() => onopen(s.id)}>{s.title}</button>
										<HostUi name="Menu" props={{ label: `${s.title} actions`, items: MENU, onselect: (id) => action(s, id), size: 'xs' }} />
									</div>
									<div class="flex items-center gap-2 font-mono text-sm tabular-nums text-fg-muted">
										<span>{s.block_count} blocks &middot; {s.clip_count} clips &middot; {formatDuration(s.duration_ms)}</span>
										{#if s.waiting_count > 0}
											<span class="ml-auto inline-flex items-center gap-1 rounded border border-warning/25 bg-warning/10 px-1.5 text-warning"><Glyph name="comment" size={12} />{s.waiting_count} open</span>
										{:else if needsDone(s)}
											<span class="ml-auto inline-flex items-center gap-1 rounded border border-success/25 bg-success/10 px-1.5 text-success uppercase"><Glyph name="check" size={12} />All clips ready</span>
										{:else if s.block_count > 0 && s.status_counts.draft === s.block_count}
											<span class="ml-auto rounded border border-line-strong px-1.5 uppercase">Draft</span>
										{/if}
									</div>
									{#if s.working}
										<span class="inline-flex w-fit items-center gap-1.5 rounded border border-signal/25 bg-signal/10 px-1.5 font-mono text-sm text-signal"><Spin size={12} />Agent working</span>
									{/if}
									<div class="flex h-1 gap-0.5" aria-hidden="true">
										{#each segments(s) as status}<span class="h-full flex-1 rounded-full {SEG[status]}"></span>{/each}
									</div>
									<div class="flex items-center gap-2 text-sm text-fg-muted">
										<Glyph name={s.created_by.kind === 'agent' ? 'plug' : 'user'} size={14} />
										<span class="truncate">{s.created_by.kind === 'agent' ? s.created_by.label : 'You'}</span>
										<span class="ml-auto font-mono tabular-nums text-fg-subtle">{relativeTime(s.updated_at)}</span>
									</div>
								</div>
							</li>
						{/each}
					</ul>
				{/if}
			</div>
		{/if}
	</div>
</div>

{#if creating}
	<FormDialog
		title="New storyline"
		submitLabel="Create"
		fields={[
			{ key: 'title', label: 'Title', required: true, value: '', placeholder: 'The last potion' },
			{ key: 'brief', label: 'Brief', type: 'textarea', value: '', placeholder: 'What this sequence is for' },
			{ key: 'aspect', label: 'Aspect ratio', type: 'aspect', value: '9:16' }
		]}
		onsubmit={create}
		onclose={() => (creating = false)}
	/>
{/if}
{#if renaming}
	<FormDialog
		title="Rename storyline"
		fields={[{ key: 'title', label: 'Title', required: true, value: renaming.title }]}
		onsubmit={async (v) => {
			await api.updateStoryline(renaming.id, { title: v.title.trim() });
			renaming = null;
			onreload();
		}}
		onclose={() => (renaming = null)}
	/>
{/if}

<style>
	.sl-canvas {
		background-image: radial-gradient(rgb(var(--line-strong) / 0.7) 1px, transparent 1px);
		background-size: 16px 16px;
	}
</style>
