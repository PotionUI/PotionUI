<script>
	import { onMount, untrack } from 'svelte';
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import BlockCard from './BlockCard.svelte';
	import ClipChip from './ClipChip.svelte';
	import ClipReview from './ClipReview.svelte';
	import BriefCard from './BriefCard.svelte';
	import WaitingCard from './WaitingCard.svelte';
	import SelectionBar from './SelectionBar.svelte';
	import GroupDialog from './GroupDialog.svelte';
	import FormDialog from './FormDialog.svelte';
	import ActivityPanel from './ActivityPanel.svelte';
	import PhoneBoard from './PhoneBoard.svelte';
	import Glyph from './Glyph.svelte';
	import Spin from './Spin.svelte';
	import CommentsOverview from './CommentsOverview.svelte';
	import * as api from '../api.ts';
	import { refresh } from '../store.svelte.ts';
	import { prefs, setZoom, seenAt, markSeen, requestFrames } from '../ui.svelte.ts';
	import { viewport } from '../viewport.svelte.ts';
	import { confirmAction, toast, followGeneration, mountButtons } from '../host.ts';
	import { formatDuration, parseSeconds } from '../format.ts';
	import {
		FILTER_CHIPS,
		STATUS_LABEL,
		aspectRatioOf,
		blockNumber,
		checkGroup,
		clipSpans,
		filterBlocks,
		minimapSegments,
		moveBlock,
		normalizeProgress,
		pendingGeneration,
		pendingRevisionIds,
		rangeSelection,
		shiftBlock,
		sortedBlocks,
		statusCounts,
		storylineDuration,
		toggleSelection
	} from '../board.ts';

	let { storyline, go, host, back } = $props();

	const ZOOM_HEIGHT = { s: 170, m: 245, l: 330 };
	const STATUS_COLOR = { draft: 'bg-fg-subtle', changes_requested: 'bg-warning', approved: 'bg-success', in_clip: 'bg-fg', clip_ready: 'bg-fg' };

	let filter = $state('all');
	let selected = $state([]);
	let anchor = $state(null);
	let clipId = $state(null);
	let dialog = $state(null);
	let dragId = $state(null);
	let dropTarget = $state(null);
	let orderOverride = $state(null);
	let progress = $state({});
	let activity = $state([]);
	let activityLoading = $state(false);
	let activityError = $state('');
	let seen = $state(untrack(() => seenAt(storyline.id)));
	let view = $state({ from: 0, to: 0 });
	let lane = $state();

	const height = $derived(ZOOM_HEIGHT[prefs.zoom]);
	const ratio = $derived(aspectRatioOf(storyline));
	const ordered = $derived.by(() => {
		const base = sortedBlocks(storyline.blocks);
		if (!orderOverride) return base;
		const byId = new Map(base.map((b) => [b.id, b]));
		const out = orderOverride.map((id) => byId.get(id)).filter(Boolean);
		return out.length === base.length ? out : base;
	});
	const visible = $derived(filterBlocks(ordered, filter));
	const counts = $derived(statusCounts(storyline.blocks));
	const spans = $derived(clipSpans(storyline.blocks, storyline.clips));
	const laidOut = $derived(
		spans
			.map((span) => {
				const idx = visible.map((b, i) => (span.clip.block_ids.includes(b.id) ? i : -1)).filter((i) => i >= 0);
				return idx.length ? { span, from: idx[0] + 1, to: idx[idx.length - 1] + 2 } : null;
			})
			.filter(Boolean)
	);
	const activeSpan = $derived(spans.find((s) => s.clip.id === clipId) ?? null);
	const selecting = $derived(selected.length > 0);
	const openComments = $derived(storyline.blocks.reduce((n, b) => n + b.open_comments, 0) + storyline.clips.reduce((n, c) => n + c.open_comments, 0));
	const working = $derived(pendingGeneration(storyline));
	const workingPct = $derived(working ? (progress[working.generationId] ?? null) : null);
	const workingActor = $derived(storyline.created_by.label);
	const newActivity = $derived(activity.filter((a) => Date.parse(a.created_at) > seen).length);
	const segments = $derived(minimapSegments(visible.length, view.from, view.to));
	const drawer = $derived(prefs.drawer);
	const groupCheck = $derived(checkGroup(storyline.blocks, storyline.clips, selected));
	const cadence = $derived(`${storyline.blocks.length} blocks · ${formatDuration(storylineDuration(storyline.blocks))}`);

	const pendingKey = $derived(pendingRevisionIds(storyline).join(','));

	$effect(() => {
		const ids = pendingKey ? pendingKey.split(',') : [];
		const stops = ids.map((id) =>
			followGeneration(id, (event) => {
				if (event.type === 'generation_status') {
					const pct = normalizeProgress(event.progress);
					if (pct !== null) progress = { ...progress, [id]: pct };
					return;
				}
				untrack(() => refresh());
			})
		);
		return () => stops.forEach((stop) => stop());
	});

	async function loadActivity() {
		activityLoading = true;
		activityError = '';
		try {
			activity = await api.listActivity(storyline.id, { limit: 60 });
		} catch (e) {
			activityError = api.errorMessage(e, 'Could not load activity');
		} finally {
			activityLoading = false;
		}
	}

	$effect(() => {
		const id = storyline.id;
		untrack(() => (seen = seenAt(id)));
	});

	$effect(() => {
		storyline.updated_at;
		untrack(() => void loadActivity());
	});

	$effect(() => {
		if (drawer === 'activity') {
			const stamp = Date.now();
			const timer = setTimeout(() => {
				markSeen(storyline.id, stamp);
				seen = stamp;
			}, 2500);
			return () => clearTimeout(timer);
		}
	});

	$effect(() => {
		const known = new Set(storyline.clips.map((c) => c.id));
		if (clipId && !known.has(clipId)) clipId = null;
		const present = new Set(storyline.blocks.map((b) => b.id));
		if (selected.some((id) => !present.has(id))) selected = selected.filter((id) => present.has(id));
	});

	function measure() {
		if (!lane) return;
		const box = lane.getBoundingClientRect();
		const cards = [...lane.querySelectorAll('[data-block]')];
		let from = -1;
		let to = -1;
		cards.forEach((card, i) => {
			const r = card.getBoundingClientRect();
			if (r.right > box.left + 8 && r.left < box.right - 8) {
				if (from < 0) from = i;
				to = i;
			}
		});
		view = { from: Math.max(from, 0), to: Math.max(to, 0) };
	}

	onMount(() => {
		const raf = requestAnimationFrame(measure);
		const keydown = (event) => {
			if (event.key === 'Escape' && selected.length && !dialog) selected = [];
		};
		window.addEventListener('keydown', keydown);
		window.addEventListener('resize', measure);
		return () => {
			cancelAnimationFrame(raf);
			window.removeEventListener('keydown', keydown);
			window.removeEventListener('resize', measure);
		};
	});

	$effect(() => {
		visible.length;
		prefs.zoom;
		requestAnimationFrame(measure);
	});

	async function run(task, failure = 'That did not work') {
		try {
			return await task();
		} catch (e) {
			toast('error', api.errorMessage(e, failure));
			return undefined;
		} finally {
			orderOverride = null;
			await refresh();
		}
	}

	function openBlock(block, frame) {
		go({ block: block.id, frame: frame?.id ?? null });
	}

	function select(block, event) {
		if (event?.shiftKey && anchor) selected = rangeSelection(ordered, anchor, block.id);
		else {
			selected = toggleSelection(selected, block.id);
			anchor = block.id;
		}
	}

	function scrollTo(index) {
		const card = lane?.querySelectorAll('[data-block]')[index];
		card?.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
	}

	async function reorder(ids) {
		orderOverride = ids;
		await run(() => api.reorderBlocks(storyline.id, ids), 'Could not reorder the blocks');
	}

	async function menu(block, action) {
		if (action === 'open') return openBlock(block);
		if (action === 'frames') return requestFrames(block.id);
		if (action === 'edit') {
			dialog = { kind: 'block', block };
			return;
		}
		if (action === 'toggle') {
			await run(() => (block.approved_at ? api.unapproveBlock(block.id) : api.approveBlock(block.id)), 'Could not change the approval');
			return;
		}
		if (action === 'left' || action === 'right') {
			await reorder(shiftBlock(ordered.map((b) => b.id), block.id, action === 'left' ? -1 : 1));
			return;
		}
		if (action === 'delete') {
			const ok = await confirmAction({
				title: 'Delete block',
				message: `Delete block ${blockNumber(block, storyline.blocks)} “${block.title}” with its frames and comments? This cannot be undone.`,
				confirmLabel: 'Delete block',
				variant: 'danger'
			});
			if (ok) await run(() => api.deleteBlock(block.id), 'Could not delete the block');
		}
	}

	async function bulkApprove() {
		const targets = storyline.blocks.filter((b) => selected.includes(b.id) && !b.approved_at);
		await run(async () => {
			for (const b of targets) await api.approveBlock(b.id);
		}, 'Could not approve every block');
		toast('success', targets.length ? `Approved ${targets.length} ${targets.length === 1 ? 'block' : 'blocks'}` : 'Already approved');
	}

	async function bulkDelete() {
		const ok = await confirmAction({
			title: 'Delete blocks',
			message: `Delete ${selected.length} selected ${selected.length === 1 ? 'block' : 'blocks'} with their frames and comments? This cannot be undone.`,
			confirmLabel: 'Delete blocks',
			variant: 'danger'
		});
		if (!ok) return;
		const ids = [...selected];
		selected = [];
		await run(async () => {
			for (const id of ids) await api.deleteBlock(id);
		}, 'Could not delete every block');
	}

	async function submitGroup(payload) {
		const ids = ordered.filter((b) => selected.includes(b.id)).map((b) => b.id);
		const clip = await api.createClip(storyline.id, { block_ids: ids, title: payload.title });
		if (payload.source) await api.addClipRevision(clip.id, { source: payload.source });
		dialog = null;
		selected = [];
		clipId = clip.id;
		await refresh();
		toast('success', 'Clip created');
	}

	async function submitBlock(block, values) {
		const seconds = parseSeconds(String(values.duration || ''));
		if (!values.title.trim()) throw new Error('Title is required');
		if (values.duration && seconds === null) throw new Error('Duration must be a number of seconds');
		const body = { title: values.title.trim(), intent: values.intent.trim(), ...(seconds !== null ? { duration_ms: seconds } : {}) };
		if (block) await api.updateBlock(block.id, body);
		else await api.createBlock(storyline.id, body);
		dialog = null;
		await refresh();
	}

	async function approveClip(clip, approve) {
		await run(() => (approve ? api.approveClip(clip.id) : api.unapproveClip(clip.id)), 'Could not change the approval');
	}

	function act(item) {
		if (item.clip_id && item.kind !== 'candidates') {
			clipId = item.clip_id;
			return;
		}
		go({ block: item.block_id, frame: item.frame_id ?? null });
	}

	function dragstart(block, event) {
		dragId = block.id;
		event.dataTransfer.effectAllowed = 'move';
		event.dataTransfer.setData('text/plain', block.id);
	}

	function dragover(block, event) {
		if (!dragId || dragId === block.id) return;
		event.preventDefault();
		const r = event.currentTarget.getBoundingClientRect();
		dropTarget = { id: block.id, side: event.clientX < r.left + r.width / 2 ? 'before' : 'after' };
	}

	async function drop(block, event) {
		event.preventDefault();
		const target = dropTarget;
		const id = dragId;
		dragId = null;
		dropTarget = null;
		if (!id || !target) return;
		const next = moveBlock(ordered.map((b) => b.id), id, block.id, target.side);
		if (next.join() !== ordered.map((b) => b.id).join()) await reorder(next);
	}

	function dragend() {
		dragId = null;
		dropTarget = null;
	}

	function openDrawer(kind) {
		prefs.drawer = prefs.drawer === kind ? null : kind;
	}

	const ZOOMS = [
		{ id: 's', label: 'S' },
		{ id: 'm', label: 'M' },
		{ id: 'l', label: 'L' }
	];
	const BOARD_MENU = [
		{ id: 'rename', label: 'Rename or change brief', icon: 'edit' },
		{ id: 'sep', label: '', separator: true },
		{ id: 'delete', label: 'Delete storyline', icon: 'trash', danger: true }
	];

	async function boardMenu(id) {
		if (id === 'rename') {
			dialog = { kind: 'rename' };
			return;
		}
		if (id === 'delete') {
			const ok = await confirmAction({
				title: 'Delete storyline',
				message: `Delete “${storyline.title}” with all its blocks, frames, clips and comments? Your generated pictures stay in History.`,
				confirmLabel: 'Delete storyline',
				variant: 'danger'
			});
			if (!ok) return;
			try {
				await api.deleteStoryline(storyline.id);
				back();
			} catch (e) {
				toast('error', api.errorMessage(e, 'Could not delete the storyline'));
			}
		}
	}
</script>

{#snippet drawerBody()}
	<div class="flex h-full min-h-0 flex-col">
		<div class="flex items-center gap-2 border-b border-line px-3 py-2">
			<HostUi
				name="SegmentedControl"
				props={{
					items: [
						{ id: 'comments', label: 'Comments', count: openComments },
						{ id: 'activity', label: 'Activity', count: newActivity || undefined }
					],
					selected: drawer ?? 'comments',
					onSelect: (id) => (prefs.drawer = id),
					ariaLabel: 'Side panel',
					variant: 'toggle',
					size: 'sm'
				}}
			/>
			<span class="ml-auto"><HostUi name="IconButton" props={{ icon: 'close', label: 'Close panel', size: 'sm', onclick: () => (prefs.drawer = null) }} /></span>
		</div>
		<div class="min-h-0 flex-1">
			{#if drawer === 'activity'}
				<ActivityPanel items={activity} loading={activityLoading} {seen} error={activityError} />
			{:else}
				<CommentsOverview {storyline} {go} />
			{/if}
		</div>
	</div>
{/snippet}

<div class="flex h-full min-h-0 flex-col bg-canvas">
	<header class="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-line bg-surface-1/60 px-4 py-2.5">
		<HostUi name="Button" props={{ variant: 'ghost', size: 'sm', icon: 'chevron-left', onclick: back }}>Storylines</HostUi>
		<span class="h-5 w-px bg-line" aria-hidden="true"></span>
		<h1 class="min-w-0 truncate text-md font-semibold text-fg">{storyline.title}</h1>
		<span class="font-mono text-sm tracking-wide tabular-nums text-fg-subtle uppercase">{cadence}</span>
		{#if storyline.created_by.kind === 'agent'}
			<span class="hidden items-center gap-1.5 rounded border border-line-strong px-2 py-0.5 font-mono text-sm text-fg-muted md:inline-flex"><Glyph name="plug" size={12} />Built over MCP &middot; {storyline.created_by.label}</span>
		{/if}
		<span class="ml-auto flex items-center gap-2">
			<HostUi name="Button" props={{ variant: drawer === 'activity' ? 'secondary' : 'ghost', size: 'sm', pressed: drawer === 'activity', onclick: () => openDrawer('activity') }}>
				<span class="inline-flex items-center gap-1.5"><Glyph name="activity" size={14} />Activity{#if newActivity > 0}<span class="h-1.5 w-1.5 rounded-full bg-signal" aria-label="{newActivity} new"></span>{/if}</span>
			</HostUi>
			<HostUi name="Button" props={{ variant: drawer === 'comments' ? 'secondary' : 'ghost', size: 'sm', pressed: drawer === 'comments', onclick: () => openDrawer('comments') }}>
				<span class="inline-flex items-center gap-1.5"><Glyph name="comment" size={14} />Comments <span class="font-mono tabular-nums text-fg-muted">{openComments}</span></span>
			</HostUi>
			<HostUi name="Button" props={{ variant: 'secondary', size: 'sm', icon: 'play', disabled: !storyline.blocks.length, onclick: () => go({ animatic: true }) }}>Animatic</HostUi>
			<HostUi name="Menu" props={{ label: 'Storyline actions', items: BOARD_MENU, onselect: boardMenu, size: 'sm' }} />
		</span>
	</header>

	{#if viewport.narrow}
		<div class="min-h-0 flex-1 overflow-y-auto">
			<PhoneBoard
				{storyline}
				blocks={visible}
				{spans}
				{counts}
				{filter}
				onfilter={(f) => (filter = f)}
				{progress}
				ongo={openBlock}
				onmenu={menu}
				onclip={(clip) => (clipId = clip.id)}
				onadd={() => (dialog = { kind: 'block', block: null })}
			/>
		</div>
	{:else}
		<div class="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-line px-4 py-2">
			<div class="flex items-center gap-1" role="group" aria-label="Block overview">
				{#each [segments.before, segments.inside, segments.after] as part, p}
					{#if part.length}
						<span class="flex items-center gap-0.5 rounded {p === 1 ? 'border border-fg-subtle p-0.5' : ''}">
							{#each part as i (visible[i].id)}
								<button type="button" class="flex w-7 flex-col items-center gap-0.5 rounded px-0.5 pt-0.5 font-mono text-sm tabular-nums text-fg-muted hover:text-fg" aria-label="Go to block {i + 1}" onclick={() => scrollTo(i)}>
									{String(storyline.blocks.findIndex((b) => b.id === visible[i].id) + 1).padStart(2, '0')}
									<span class="h-0.5 w-full rounded-full {STATUS_COLOR[visible[i].status]}"></span>
								</button>
							{/each}
						</span>
					{/if}
				{/each}
			</div>
			<span class="h-5 w-px bg-line" aria-hidden="true"></span>
			<div class="flex flex-wrap items-center gap-1.5" role="group" aria-label="Filter blocks by status">
				{#each FILTER_CHIPS as chip (chip.id)}
					{@const n = chip.id === 'all' ? storyline.blocks.length : counts[chip.id]}
					{#if chip.id !== 'in_clip' || n > 0}
						<button
							type="button"
							aria-pressed={filter === chip.id}
							class="inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-sm {filter === chip.id ? 'border-signal bg-signal/10 text-signal' : 'border-line-strong text-fg-muted hover:border-line-hover hover:text-fg'}"
							onclick={() => (filter = chip.id)}
						>
							{#if chip.id !== 'all'}<span class="h-1.5 w-1.5 rounded-sm {STATUS_COLOR[chip.id]}"></span>{/if}
							{chip.label}
							<span class="font-mono tabular-nums opacity-80">{n}</span>
						</button>
					{/if}
				{/each}
			</div>
			<span class="ml-auto flex items-center gap-2">
				<HostUi name="SegmentedControl" props={{ items: ZOOMS, selected: prefs.zoom, onSelect: setZoom, ariaLabel: 'Card size', variant: 'toggle', size: 'sm' }} />
				<HostUi name="Button" props={{ variant: 'secondary', size: 'sm', icon: 'film', disabled: !groupCheck.ok, onclick: () => (dialog = { kind: 'group' }) }}>Group into clip</HostUi>
				<HostUi name="Button" props={{ variant: 'secondary', size: 'sm', icon: 'plus', onclick: () => (dialog = { kind: 'block', block: null }) }}>Add block</HostUi>
			</span>
		</div>

		<div class="flex min-h-0 flex-1">
			<div class="sl-canvas min-w-0 flex-1 overflow-y-auto">
				<div class="flex items-center gap-3 px-4 pt-4 pb-2">
					<span class="font-mono text-sm tracking-wide text-fg-subtle uppercase">Blocks</span>
					<span class="text-sm text-fg-subtle">Left to right is play order &middot; drag to reorder</span>
					{#if working}
						<span class="ml-auto flex items-center gap-2 text-sm text-fg-muted">
							<span class="text-signal"><Spin size={14} /></span>
							<span><span class="font-semibold text-fg">{workingActor}</span> is generating {working.label}</span>
							{#if workingPct !== null}
								<span class="h-1 w-24 overflow-hidden rounded-full bg-surface-3"><span class="block h-full bg-signal" style="width: {Math.round(workingPct * 100)}%"></span></span>
								<span class="font-mono tabular-nums">{Math.round(workingPct * 100)}%</span>
							{/if}
						</span>
					{/if}
				</div>

				{#if storyline.blocks.length === 0}
					<div class="px-4 pb-4">
						<div class="rounded-lg border border-dashed border-line-strong">
							<HostUi
								name="EmptyState"
								props={{
									title: 'No blocks yet',
									description: 'Add a block for each beat of the sequence, or let the agent lay them out.',
									icon: 'image',
									compact: true,
									actions: { slot: (el) => mountButtons(el, [{ label: 'Add block', variant: 'primary', icon: 'plus', onclick: () => (dialog = { kind: 'block', block: null }) }]) }
								}}
							/>
						</div>
					</div>
				{:else if visible.length === 0}
					<p class="px-4 pb-4 text-base text-fg-subtle">No blocks are {STATUS_LABEL[filter]?.toLowerCase()}.</p>
				{:else}
					<div class="overflow-x-auto px-4 pb-3" bind:this={lane} onscroll={measure}>
						<div class="grid w-max gap-x-3 gap-y-3" style="grid-template-columns: repeat({visible.length}, max-content)">
							{#each visible as block, i (block.id)}
								<div style="grid-column: {i + 1}; grid-row: 1">
									<BlockCard
										{block}
										blocks={storyline.blocks}
										{height}
										{ratio}
										selected={selected.includes(block.id)}
										{selecting}
										dragging={dragId === block.id}
										dropSide={dropTarget?.id === block.id ? dropTarget.side : null}
										ongo={openBlock}
										onselect={select}
										onmenu={menu}
										oncandidates={(b, f) => go({ block: b.id, frame: f.id })}
										ondragstart={(e) => dragstart(block, e)}
										ondragover={(e) => dragover(block, e)}
										ondrop={(e) => drop(block, e)}
										ondragend={dragend}
									/>
								</div>
							{/each}
							<div class="sticky left-0 flex items-center gap-3 font-mono text-sm tracking-wide text-fg-subtle uppercase" style="grid-column: 1 / -1; grid-row: 2; width: min(100%, 900px)">
								Clips <span class="font-sans text-sm tracking-normal normal-case">A clip spans the blocks it animates</span>
							</div>
							{#if laidOut.length === 0}
								<div class="sticky left-0 flex items-center gap-3 rounded-lg border border-dashed border-line-strong px-4 py-4 text-base text-fg-muted" style="grid-column: 1 / -1; grid-row: 3; width: min(100%, 860px)">
									<Glyph name="clip" size={16} />
									<span class="flex-1">No clips yet. Select approved blocks and group them, or let the agent group them when it animates.</span>
									<HostUi name="Button" props={{ variant: 'ghost', size: 'sm', icon: 'film', disabled: !groupCheck.ok, onclick: () => (dialog = { kind: 'group' }) }}>Group into clip</HostUi>
								</div>
							{:else}
								{#each laidOut as item (item.span.clip.id)}
									<div class="sl-span min-w-0" style="grid-column: {item.from} / {item.to}; grid-row: 3">
										<ClipChip span={item.span} blocks={storyline.blocks} progress={progress[item.span.clip.revisions.find((r) => r.state === 'pending')?.generation_id] ?? null} selected={clipId === item.span.clip.id} onselect={(c) => (clipId = clipId === c.id ? null : c.id)} />
									</div>
								{/each}
							{/if}
						</div>
					</div>
				{/if}

				{#if activeSpan}
					<div class="px-4 pb-4">
						<ClipReview {storyline} span={activeSpan} {go} {host} onapprove={approveClip} onclose={() => (clipId = null)} />
					</div>
				{/if}

				<div class="grid gap-4 px-4 pb-8 lg:grid-cols-2">
					<BriefCard {storyline} onsave={(brief) => run(() => api.updateStoryline(storyline.id, { brief }), 'Could not save the brief')} />
					<WaitingCard {storyline} onact={act} />
				</div>
			</div>

			{#if drawer}
				<aside class="hidden w-[380px] shrink-0 border-l border-line bg-surface-1 md:block" aria-label="Side panel">{@render drawerBody()}</aside>
			{/if}
		</div>
	{/if}

	{#if viewport.narrow && drawer}
		<aside class="fixed inset-0 z-40 bg-surface-1" aria-label="Side panel">{@render drawerBody()}</aside>
	{/if}
</div>

{#if selecting && !viewport.narrow}
	<SelectionBar {storyline} ids={selected} ongroup={() => (dialog = { kind: 'group' })} onapprove={bulkApprove} ondelete={bulkDelete} onclear={() => (selected = [])} />
{/if}

{#if dialog?.kind === 'group'}
	<GroupDialog {storyline} ids={selected} onsubmit={submitGroup} onclose={() => (dialog = null)} />
{:else if dialog?.kind === 'block'}
	<FormDialog
		title={dialog.block ? 'Edit block' : 'Add block'}
		submitLabel={dialog.block ? 'Save' : 'Add block'}
		fields={[
			{ key: 'title', label: 'Title', required: true, value: dialog.block?.title ?? '', placeholder: 'The observatory door' },
			{ key: 'intent', label: 'What happens here', type: 'textarea', value: dialog.block?.intent ?? '', placeholder: 'The intent the agent works from' },
			{ key: 'duration', label: 'Length in seconds', type: 'number', value: dialog.block ? String(dialog.block.duration_ms / 1000) : '3' }
		]}
		onsubmit={(values) => submitBlock(dialog.block, values)}
		onclose={() => (dialog = null)}
	/>
{:else if dialog?.kind === 'rename'}
	<FormDialog
		title="Storyline details"
		fields={[
			{ key: 'title', label: 'Title', required: true, value: storyline.title },
			{ key: 'brief', label: 'Brief', type: 'textarea', value: storyline.brief },
			{ key: 'aspect', label: 'Aspect ratio', type: 'aspect', value: storyline.aspect }
		]}
		onsubmit={async (v) => {
			await api.updateStoryline(storyline.id, { title: v.title.trim(), brief: v.brief.trim(), aspect: v.aspect });
			dialog = null;
			await refresh();
		}}
		onclose={() => (dialog = null)}
	/>
{/if}

<style>
	.sl-canvas {
		background-image: radial-gradient(rgb(var(--line-strong) / 0.7) 1px, transparent 1px);
		background-size: 16px 16px;
	}
	.sl-span {
		contain: inline-size;
	}
</style>
