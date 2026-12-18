<script>
	import { tick } from 'svelte';
	import Host from './Host.svelte';
	import MediaStage from './MediaStage.svelte';
	import PinLayer from './PinLayer.svelte';
	import FramesRail from './FramesRail.svelte';
	import RevisionStrip from './RevisionStrip.svelte';
	import CommentsPanel from './CommentsPanel.svelte';
	import CompareStage from './CompareStage.svelte';
	import Candidates from './Candidates.svelte';
	import { bindHost, isTypingTarget, toast } from './host.ts';
	import { activeSet, commentCounts, frameTitle, neighbour, nextNumber, pendingCandidateSets, scopeComments, shownPins, viewedRevision, visibleRevisions } from './comments.ts';
	import * as api from '../api.ts';
	import { refresh } from '../store.svelte.ts';
	let { storyline, blockId, frameId = null, go, back, host = null, compare = undefined } = $props();
	$effect.pre(() => {
		bindHost(host);
	});
	function onNavigate(id) {
		go({ block: id, frame: null, compare: null });
	}
	const STATUS = {
		draft: { label: 'Draft', variant: 'neutral' },
		changes_requested: { label: 'Changes requested', variant: 'warning' },
		approved: { label: 'Approved', variant: 'success' },
		in_clip: { label: 'In clip', variant: 'info' },
		clip_ready: { label: 'Clip ready', variant: 'success' }
	};
	let ownFrameId = $state(null);
	let viewedByFrame = $state({});
	let selectedId = $state(null);
	let pin = $state(null);
	let mode = $state('point');
	let showPins = $state(true);
	let showGhosts = $state(true);
	let compareIds = $state(null);
	let compareMode = $state('side');
	let candidatesOpen = $state(false);
	let pinnedGroup = $state(null);
	let ownClose = false;
	let watched = null;
	let busy = $state(false);
	let media = $state(null);
	let stageEl = $state();
	let lastBlock = '';
	let block = $derived(storyline.blocks.find((b) => b.id === blockId) ?? null);
	let blockIds = $derived(storyline.blocks.map((b) => b.id));
	let blockIndex = $derived(blockIds.indexOf(blockId));
	let frames = $derived(block?.frames ?? []);
	let activeFrame = $derived(frames.find((f) => f.id === ownFrameId) ?? frames[0] ?? null);
	let activeIndex = $derived(activeFrame ? frames.findIndex((f) => f.id === activeFrame.id) : 0);
	let revisions = $derived(activeFrame ? visibleRevisions(activeFrame) : []);
	let viewed = $derived(activeFrame ? viewedRevision(activeFrame, viewedByFrame[activeFrame.id] ?? null) : null);
	let comments = $derived(block ? scopeComments(storyline, { kind: 'block', id: block.id }) : []);
	let counts = $derived(commentCounts(comments));
	let shown = $derived(activeFrame ? shownPins(comments, activeFrame.id, viewed) : { real: [], ghosts: [], ghostLabel: '' });
	let candidateSets = $derived(activeFrame ? pendingCandidateSets(activeFrame) : []);
	let candidates = $derived(activeSet(candidateSets, pinnedGroup));
	let setIndex = $derived(candidates.length > 0 ? candidateSets.findIndex((set) => set[0]?.candidate_group === candidates[0].candidate_group) : -1);
	let inCandidates = $derived(candidates.length > 0 && (candidatesOpen || !viewed));
	let compareRevs = $derived.by(() => {
		if (!compareIds || compareIds.length < 2 || !activeFrame)
			return null;
		const a = activeFrame.revisions.find((r) => r.id === compareIds[0]);
		const b = activeFrame.revisions.find((r) => r.id === compareIds[1]);
		return a && b ? [a, b] : null;
	});
	let armed = $derived(mode === 'block' || !activeFrame || !viewed || viewed.state !== 'ready' ? null : mode);
	let status = $derived(block ? STATUS[block.status] : STATUS.draft);
	let dims = $derived(viewed?.width && viewed?.height ? `${viewed.width}×${viewed.height}` : '');
	let prevId = $derived(neighbour(blockIds, blockId, -1));
	let nextId = $derived(neighbour(blockIds, blockId, 1));
	let eyebrow = $derived(counts.to_check > 0 ? `${counts.open} open · ${counts.to_check} to check` : `${counts.open} open`);
	let approved = $derived(!!block?.approved_at);
	let hint = $derived(showGhosts && shown.ghosts.length > 0 && !armed
		? `Dashed pins were made on ${shown.ghostLabel.replace(' pins', '')} · check them, then resolve`
		: armed === 'box'
			? 'Drag for a box · drag corners to adjust'
			: armed === 'point'
				? 'Click to pin a point'
				: '');
	$effect(() => {
		if (blockId === lastBlock)
			return;
		lastBlock = blockId;
		ownFrameId = null;
		selectedId = null;
		pin = null;
		compareIds = null;
		candidatesOpen = false;
		viewedByFrame = {};
	});
	$effect(() => {
		if (frameId)
			ownFrameId = frameId;
	});
	$effect(() => {
		const group = inCandidates ? (candidates[0]?.candidate_group ?? null) : null;
		if (group !== pinnedGroup)
			pinnedGroup = group;
	});
	$effect(() => {
		if (candidates.length === 0 && candidatesOpen)
			candidatesOpen = false;
	});
	$effect(() => {
		const frame = activeFrame?.id ?? null;
		const open = candidates.length > 0;
		const was = watched;
		watched = open ? frame : null;
		if (was && was === frame && !open && !ownClose)
			toast('info', 'The open candidates were closed elsewhere');
	});
	$effect(() => {
		if (compare === undefined)
			return;
		compareIds = compare && compare.length >= 2 ? compare : null;
	});
	async function failed(error, fallback, conflict) {
		if (conflict && error?.status === 409) {
			toast('info', conflict);
			await refresh();
			return;
		}
		toast('error', api.errorMessage(error, fallback));
	}
	async function act(action, fallback, conflict = '') {
		if (busy)
			return false;
		busy = true;
		try {
			await action();
			await refresh();
			return true;
		}
		catch (error) {
			await failed(error, fallback, conflict);
			return false;
		}
		finally {
			busy = false;
		}
	}
	function selectFrame(frame) {
		const id = typeof frame === 'string' ? frame : frame.id;
		if (id === activeFrame?.id)
			return;
		ownFrameId = id;
		pin = null;
		compareIds = null;
		candidatesOpen = false;
		go({ frame: id, compare: null });
	}
	function viewRevision(revision) {
		if (!activeFrame)
			return;
		viewedByFrame = { ...viewedByFrame, [activeFrame.id]: revision.id };
		pin = null;
		if (compareIds) {
			const list = revisions.filter((r) => r.state === 'ready');
			const index = list.findIndex((r) => r.id === revision.id);
			if (index > 0)
				setCompare([list[index - 1].id, revision.id]);
			else if (index === 0 && list.length > 1)
				setCompare([revision.id, list[1].id]);
		}
	}
	function setCompare(ids) {
		compareIds = ids;
		go({ compare: ids ? ids.join(',') : null });
	}
	function toggleCompare() {
		if (compareIds) {
			setCompare(null);
			return;
		}
		const list = revisions.filter((r) => r.state === 'ready');
		const index = viewed ? list.findIndex((r) => r.id === viewed.id) : list.length - 1;
		const at = index < 0 ? list.length - 1 : index;
		if (list.length < 2)
			return;
		if (at > 0)
			setCompare([list[at - 1].id, list[at].id]);
		else
			setCompare([list[0].id, list[1].id]);
	}
	function startCompare(subjectId, ids) {
		if (subjectId !== activeFrame?.id)
			selectFrame(subjectId);
		setCompare(ids);
		const target = ids[ids.length - 1];
		if (target)
			viewedByFrame = { ...viewedByFrame, [subjectId]: target };
	}
	function stepCompare(step) {
		if (!compareRevs || !activeFrame)
			return;
		const list = revisions.filter((r) => r.state === 'ready');
		const index = list.findIndex((r) => r.id === compareRevs[1].id) + step;
		if (index < 1 || index >= list.length)
			return;
		setCompare([list[index - 1].id, list[index].id]);
		viewedByFrame = { ...viewedByFrame, [activeFrame.id]: list[index].id };
	}
	function selectComment(comment) {
		selectedId = comment.id;
		if (comment.subject_kind === 'frame' && comment.subject_id !== activeFrame?.id)
			selectFrame(comment.subject_id);
	}
	async function makeCurrent(revision) {
		if (!activeFrame)
			return;
		const frame = activeFrame;
		const ok = await act(() => api.setFrameCurrent(frame.id, revision.id), 'Could not switch revision');
		if (ok)
			viewedByFrame = { ...viewedByFrame, [frame.id]: revision.id };
	}
	async function pick(revision) {
		if (!activeFrame)
			return;
		const frame = activeFrame;
		ownClose = true;
		const ok = await act(async () => {
			await api.pickCandidate(frame.id, revision.id);
			const { [frame.id]: _dropped, ...rest } = viewedByFrame;
			viewedByFrame = rest;
		}, 'Could not pick this candidate', 'Those candidates changed before you picked. Showing the latest.');
		if (ok)
			candidatesOpen = false;
		await tick();
		ownClose = false;
	}
	async function reject(reason, allSets) {
		if (!activeFrame || candidates.length === 0)
			return;
		const frame = activeFrame;
		const body = allSets ? {} : { candidate_group: candidates[0].candidate_group };
		if (reason)
			body.reason = reason;
		ownClose = true;
		const ok = await act(() => api.rejectCandidates(frame.id, body), 'Could not reject the candidates', 'Those candidates changed before you rejected them. Showing the latest.');
		if (ok)
			candidatesOpen = false;
		await tick();
		ownClose = false;
	}

	async function toggleApprove() {
		if (!block)
			return;
		const id = block.id;
		await act(() => (approved ? api.unapproveBlock(id) : api.approveBlock(id)), approved ? 'Could not unapprove' : 'Could not approve');
	}
	function fullscreen() {
		void stageEl?.requestFullscreen?.();
	}
	function onKey(event) {
		if (isTypingTarget(event.target) || event.metaKey || event.ctrlKey || event.altKey)
			return;
		const key = event.key.toLowerCase();
		if (compareRevs) {
			if (event.key === 'ArrowLeft') {
				event.preventDefault();
				stepCompare(-1);
			}
			else if (event.key === 'ArrowRight') {
				event.preventDefault();
				stepCompare(1);
			}
			else if (key === 's')
				compareMode = compareMode === 'side' ? 'swipe' : 'side';
			else if (event.key === 'Escape')
				setCompare(null);
			return;
		}
		if (key === 'p')
			mode = 'point';
		else if (key === 'b')
			mode = 'box';
		else if (event.key === 'Escape' && pin)
			pin = null;
	}
	function pad(value) {
		return String(value).padStart(2, '0');
	}
</script>

<svelte:window onkeydown={onKey} />

<div class="flex h-full min-h-0 flex-col bg-canvas text-fg" data-block-focus={blockId}>
	<header class="flex flex-wrap items-center gap-3 border-b border-line bg-surface-1 px-4 py-3 max-md:gap-2 max-md:px-3">
		<Host name="Button" props={{ variant: 'ghost', size: 'sm', icon: 'chevron-left', onclick: back, ariaLabel: `Back to ${storyline.title}`, children: storyline.title }} />
		<span class="h-5 w-px bg-line max-md:hidden"></span>
		<div class="flex min-w-0 items-center gap-2">
			<span class="font-mono text-base tabular-nums text-fg-subtle">{pad(blockIndex + 1)}</span>
			<h1 class="truncate text-lg font-semibold text-fg">{block?.title ?? ''}</h1>
			{#if block}<Host name="Badge" props={{ variant: status.variant, size: 'sm', children: status.label }} />{/if}
		</div>
		<div class="ml-auto flex items-center gap-2">
			<span class="font-mono text-sm tabular-nums text-fg-subtle max-md:hidden">{blockIndex + 1} / {blockIds.length}</span>
			<Host name="IconButton" props={{ icon: 'chevron-left', label: 'Previous block', size: 'sm', disabled: !prevId, onclick: () => prevId && onNavigate(prevId) }} />
			<Host name="IconButton" props={{ icon: 'chevron-right', label: 'Next block', size: 'sm', disabled: !nextId, onclick: () => nextId && onNavigate(nextId) }} />
			<span class="max-md:hidden">
				<Host name="Button" props={{ variant: approved ? 'secondary' : 'primary', size: 'md', icon: approved ? 'undo' : 'check', loading: busy, onclick: toggleApprove, children: approved ? 'Unapprove' : 'Approve block' }} />
			</span>
		</div>
	</header>

	<div class="flex min-h-0 flex-1 flex-col md:flex-row">
		<FramesRail {frames} activeId={activeFrame?.id ?? null} {comments} onSelect={selectFrame} onAdd={() => go({ picker: 'frame', block: blockId })} />

		<div class="flex min-h-0 min-w-0 flex-1 flex-col max-md:flex-none">
			<div bind:this={stageEl} class="relative min-h-0 flex-1 bg-black max-md:h-[42vh] max-md:flex-none" data-stage>
				{#if !activeFrame}
					<Host name="EmptyState" props={{ icon: 'image', title: 'No frames yet', description: 'Add a frame to this block, or ask your agent to post one.' }} />
				{:else if inCandidates}
					<Candidates
						title={frameTitle(activeFrame, activeIndex)}
						{candidates}
						{busy}
						setLabel={candidateSets.length > 1 ? `Set ${setIndex + 1} of ${candidateSets.length}` : ''}
						moreSets={candidateSets.length > 1}
						onReject={reject}
						onPick={pick}
						onBack={viewed ? () => (candidatesOpen = false) : undefined}
						backLabel={viewed ? `Keep v${viewed.number}` : ''}
					/>
				{:else if compareRevs}
					<CompareStage
						a={compareRevs[0]}
						b={compareRevs[1]}
						currentId={activeFrame.current_revision_id}
						mode={compareMode}
						pinsA={shownPins(comments, activeFrame.id, compareRevs[0]).real}
						ghostsB={shownPins(comments, activeFrame.id, compareRevs[1]).ghosts}
						{selectedId}
						onMode={(next) => (compareMode = next)}
						onClose={() => setCompare(null)}
						onSelect={selectComment}
					/>
				{:else if !viewed}
					<Host name="EmptyState" props={{ icon: 'image', title: 'No picture on this frame yet', description: 'Ask your agent for a new one, or add one yourself.' }} />
				{:else}
					<MediaStage revision={viewed} bind:media>
						<PinLayer
							pins={showPins ? shown.real : []}
							ghosts={showPins ? shown.ghosts : []}
							{showGhosts}
							{selectedId}
							{armed}
							draft={pin}
							nextNumber={nextNumber(comments)}
							{media}
							onSelect={selectComment}
							onDraft={(next) => (pin = next)}
						/>
					</MediaStage>
					<div class="pointer-events-none absolute left-3 top-3 z-20 flex flex-wrap items-center gap-2 text-sm">
						<span class="rounded border border-line-strong bg-canvas/90 px-2 py-1 text-fg">{frameTitle(activeFrame, activeIndex)}</span>
						{#if viewed}
							<span class="rounded border border-signal bg-canvas/90 px-2 py-1 font-mono tabular-nums text-fg">v{viewed.number}{viewed.id === activeFrame.current_revision_id ? ' · current' : ''}</span>
						{/if}
						{#if dims}<span class="rounded border border-line-strong bg-canvas/90 px-2 py-1 font-mono tabular-nums text-fg-muted max-md:hidden">{dims}</span>{/if}
					</div>
					<div class="absolute right-3 top-3 z-20 flex flex-col items-end gap-2">
						<div class="flex items-center gap-2">
							{#if shown.ghosts.length > 0 && shown.ghostLabel}
								<Host name="Button" props={{ variant: 'overlay', size: 'sm', icon: showGhosts ? 'eyes' : 'eye-off', pressed: showGhosts, onclick: () => (showGhosts = !showGhosts), children: shown.ghostLabel }} />
								<span class="max-md:hidden">
									<Host name="Button" props={{ variant: 'overlay', size: 'sm', icon: 'editor-compare', onclick: toggleCompare, children: `Compare ${shown.ghostLabel.replace(' pins', '')}` }} />
								</span>
							{:else}
								<span class="max-md:hidden">
									<Host name="IconButton" props={{ icon: 'pin', label: armed ? 'Stop pinning' : 'Pin on the frame', size: 'sm', variant: 'overlay', active: !!armed, ariaPressed: !!armed, onclick: () => (mode = armed ? 'block' : 'point') }} />
								</span>
								<span class="max-md:hidden">
									<Host name="IconButton" props={{ icon: 'expand', label: 'Fullscreen', size: 'sm', variant: 'overlay', onclick: fullscreen }} />
								</span>
								<Host name="IconButton" props={{ icon: showPins ? 'eyes' : 'eye-off', label: showPins ? 'Hide pins' : 'Show pins', size: 'sm', variant: 'overlay', ariaPressed: showPins, onclick: () => (showPins = !showPins) }} />
							{/if}
							<span class="md:hidden">
								<Host name="IconButton" props={{ icon: 'editor-compare', label: 'Compare revisions', size: 'sm', variant: 'overlay', onclick: toggleCompare }} />
							</span>
						</div>
						{#if candidates.length > 0}
							<div class="flex items-center gap-2" data-candidates-offer>
								<Host name="Button" props={{ variant: 'overlay', size: 'sm', icon: 'copy', onclick: () => (candidatesOpen = true), children: `Choose from ${candidates.length} candidates${candidateSets.length > 1 ? ` · set ${setIndex + 1} of ${candidateSets.length}` : ''}` }} />
								<Host name="Button" props={{ variant: 'overlay', size: 'sm', icon: 'close', disabled: busy, onclick: () => reject('', false), children: candidateSets.length > 1 ? 'Reject set' : 'Reject' }} />
							</div>
						{/if}
					</div>
					{#if hint}
						<div class="pointer-events-none absolute bottom-3 left-1/2 z-20 -translate-x-1/2 max-md:hidden">
							<span class="inline-flex items-center gap-2 whitespace-nowrap rounded bg-scrim/70 px-2.5 py-1 text-sm text-scrim-on backdrop-blur-sm" data-hint>
								{hint}
								{#if armed}
									<kbd class="rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-sm text-fg-muted">{armed === 'box' ? 'B' : 'P'}</kbd>
								{/if}
							</span>
						</div>
					{/if}
				{/if}
			</div>

			<div class="flex items-center justify-between gap-3 border-b border-line bg-surface-1 px-3 py-2 md:hidden" data-phone-chips>
				<div class="flex items-center gap-0.5 rounded bg-surface-2 p-0.5" role="group" aria-label="Frames">
					{#each frames as frame, index (frame.id)}
						<button type="button" class="rounded px-2.5 py-1 font-mono text-sm {frame.id === activeFrame?.id ? 'bg-surface-3 text-signal' : 'text-fg-muted'}" aria-pressed={frame.id === activeFrame?.id} onclick={() => selectFrame(frame)}>{frameTitle(frame, index).split(' · ')[0]}</button>
					{/each}
				</div>
				<div class="flex items-center gap-0.5 rounded bg-surface-2 p-0.5" role="group" aria-label="Revisions">
					{#each revisions as revision (revision.id)}
						<button type="button" class="rounded px-2.5 py-1 font-mono text-sm tabular-nums {revision.id === viewed?.id ? 'bg-surface-3 text-signal' : 'text-fg-muted'}" aria-pressed={revision.id === viewed?.id} onclick={() => viewRevision(revision)}>v{revision.number}</button>
					{/each}
				</div>
			</div>
			<div class="flex items-center justify-between border-b border-line px-3 py-2 md:hidden">
				{#if block}<Host name="Badge" props={{ variant: status.variant, size: 'sm', children: status.label }} />{/if}
				<span class="font-mono text-sm uppercase tracking-[0.06em] tabular-nums text-fg-subtle">{eyebrow}</span>
			</div>

			<RevisionStrip
				{revisions}
				viewedId={viewed?.id ?? null}
				currentId={activeFrame?.current_revision_id ?? null}
				comparing={!!compareRevs}
				compareIds={compareIds ?? []}
				{busy}
				onSelect={viewRevision}
				onSetCurrent={makeCurrent}
				onCompare={toggleCompare}
			/>
		</div>

		<div class="flex min-h-0 w-full shrink-0 flex-col border-l border-line md:w-[420px] max-md:flex-1">
			<CommentsPanel
				{storyline}
				subjectKind="block"
				subjectId={blockId}
				activeFrameId={activeFrame?.id ?? null}
				revisionId={viewed?.id ?? null}
				bind:selectedId
				bind:pin
				bind:mode
				pinsNote={shown.ghosts.length > 0 ? '' : viewed ? `Pins on v${viewed.number}` : ''}
				onSelect={selectComment}
				onFrameSelect={selectFrame}
				onCompare={startCompare}
			>
				{#snippet composerExtra()}
					<span class="md:hidden">
						<Host name="Button" props={{ variant: approved ? 'secondary' : 'primary', size: 'sm', icon: approved ? 'undo' : 'check', loading: busy, onclick: toggleApprove, children: approved ? 'Unapprove' : 'Approve' }} />
					</span>
				{/snippet}
			</CommentsPanel>
		</div>
	</div>
</div>
