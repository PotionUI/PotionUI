<script>
	import Host from './Host.svelte';
	import PendingState from './PendingState.svelte';
	import CommentsPanel from './CommentsPanel.svelte';
	import ClipTimeline from './ClipTimeline.svelte';
	import RevisionStrip from './RevisionStrip.svelte';
	import CompareStage from './CompareStage.svelte';
	import { bindHost, generationHref, isTypingTarget, shortId, toast } from './host.ts';
	import { neighbour, scopeComments } from './comments.ts';
	import { clipSegments, segmentAt } from './timeline.ts';
	import { formatDuration } from '../format.ts';
	import * as api from '../api.ts';
	import { refresh } from '../store.svelte.ts';
	let { storyline, clipId, go, back, host = null } = $props();
	$effect.pre(() => {
		bindHost(host);
	});
	const STATUS = {
		queued: { label: 'Queued', variant: 'neutral' },
		generating: { label: 'Generating', variant: 'info' },
		changes_requested: { label: 'Changes requested', variant: 'warning' },
		approved: { label: 'Approved', variant: 'success' },
		done: { label: 'Ready to review', variant: 'signal' }
	};
	let video = $state();
	let viewedId = $state(null);
	let playhead = $state(0);
	let paused = $state(true);
	let looping = $state(true);
	let muted = $state(true);
	let rate = $state(1);
	let measured = $state(0);
	let draft = $state(null);
	let selectedId = $state(null);
	let compareIds = $state(null);
	let compareMode = $state('side');
	let busy = $state(false);
	let stageEl = $state();
	let lastClip = '';
	let clip = $derived(storyline.clips.find((c) => c.id === clipId) ?? null);
	let clipIds = $derived(storyline.clips.map((c) => c.id));
	let index = $derived(clipIds.indexOf(clipId));
	let revisions = $derived(clip ? [...clip.revisions].sort((a, b) => a.number - b.number) : []);
	let viewed = $derived(revisions.find((r) => r.id === viewedId) ?? revisions.find((r) => r.id === clip?.current_revision_id) ?? revisions[revisions.length - 1] ?? null);
	let duration = $derived(viewed?.duration_ms ?? (measured > 0 ? measured : (clip?.duration_ms ?? 0)));
	let segments = $derived(clip ? clipSegments(clip, storyline.blocks) : []);
	let current = $derived(segmentAt(segments, playhead));
	let comments = $derived(scopeComments(storyline, { kind: 'clip', id: clipId }));
	let timed = $derived(comments.filter((c) => c.time_start_ms !== null));
	let panelTime = $derived(draft ?? { start: Math.round(playhead / 100) * 100, end: null });
	let hint = $derived(draft
		? `Comment on ${formatDuration(draft.start)}${draft.end !== null ? `–${formatDuration(draft.end)}` : ''}, or drag again to change the range`
		: `Comment at ${formatDuration(panelTime.start)}, or drag on the timeline for a range`);
	let thumbs = $derived(Object.fromEntries(segments.map((segment) => {
		const block = storyline.blocks.find((b) => b.id === segment.blockId);
		const frame = block?.frames.find((f) => f.role === 'main') ?? block?.frames[0];
		const revision = frame?.revisions.find((r) => r.id === frame.current_revision_id);
		return [segment.blockId, revision?.thumbnail_url ?? revision?.url ?? null];
	})));
	let compareRevs = $derived.by(() => {
		if (!compareIds || compareIds.length < 2)
			return null;
		const a = revisions.find((r) => r.id === compareIds[0]);
		const b = revisions.find((r) => r.id === compareIds[1]);
		return a && b ? [a, b] : null;
	});
	let status = $derived(clip ? STATUS[clip.status] : STATUS.queued);
	let approved = $derived(!!clip?.approved_at);
	let first = $derived(segments[0]?.number);
	let last = $derived(segments[segments.length - 1]?.number);
	let range = $derived(first === undefined ? '' : first === last ? `Block ${String(first).padStart(2, '0')}` : `Blocks ${String(first).padStart(2, '0')}–${String(last).padStart(2, '0')}`);
	let prevId = $derived(neighbour(clipIds, clipId, -1));
	let nextId = $derived(neighbour(clipIds, clipId, 1));
	let dims = $derived(viewed?.width && viewed?.height ? `${viewed.width}×${viewed.height}` : '');
	$effect(() => {
		if (clipId === lastClip)
			return;
		lastClip = clipId;
		viewedId = null;
		draft = null;
		selectedId = null;
		compareIds = null;
		playhead = 0;
	});
	$effect(() => {
		if (video)
			video.playbackRate = rate;
	});
	function seek(ms) {
		const clamped = Math.max(0, Math.min(duration, ms));
		playhead = clamped;
		if (video)
			video.currentTime = clamped / 1000;
	}
	function togglePlay() {
		if (!video)
			return;
		if (video.paused)
			void video.play();
		else
			video.pause();
	}
	function setCompare(ids) {
		compareIds = ids;
	}
	function toggleCompare() {
		if (compareIds) {
			setCompare(null);
			return;
		}
		const list = revisions.filter((r) => r.state === 'ready');
		if (list.length < 2)
			return;
		const at = viewed ? list.findIndex((r) => r.id === viewed.id) : list.length - 1;
		const i = at < 0 ? list.length - 1 : at;
		setCompare(i > 0 ? [list[i - 1].id, list[i].id] : [list[0].id, list[1].id]);
	}
	function startCompare(_subject, ids) {
		setCompare(ids);
	}
	function view(revision) {
		viewedId = revision.id;
		if (compareIds) {
			const list = revisions.filter((r) => r.state === 'ready');
			const i = list.findIndex((r) => r.id === revision.id);
			if (i > 0)
				setCompare([list[i - 1].id, revision.id]);
		}
	}
	async function act(action, fallback) {
		if (busy)
			return false;
		busy = true;
		try {
			await action();
			await refresh();
			return true;
		}
		catch (error) {
			toast('error', api.errorMessage(error, fallback));
			return false;
		}
		finally {
			busy = false;
		}
	}
	async function makeCurrent(revision) {
		if (!clip)
			return;
		const id = clip.id;
		await act(() => api.setClipCurrent(id, revision.id), 'Could not switch revision');
	}
	async function toggleApprove() {
		if (!clip)
			return;
		const id = clip.id;
		await act(() => (approved ? api.unapproveClip(id) : api.approveClip(id)), approved ? 'Could not unapprove' : 'Could not approve');
	}
	function selectComment(comment) {
		selectedId = comment.id;
		if (comment.time_start_ms !== null)
			seek(comment.time_start_ms);
	}
	function fullscreen() {
		void stageEl?.requestFullscreen?.();
	}
	function onKey(event) {
		if (isTypingTarget(event.target) || event.metaKey || event.ctrlKey || event.altKey)
			return;
		if (event.code === 'Space') {
			event.preventDefault();
			togglePlay();
		}
		else if (event.key === 'Escape') {
			if (compareIds)
				setCompare(null);
			else
				draft = null;
		}
	}
</script>

<svelte:window onkeydown={onKey} />

<div class="flex h-full min-h-0 flex-col bg-canvas text-fg" data-clip-detail={clipId}>
	<header class="flex flex-wrap items-center gap-3 border-b border-line bg-surface-1 px-4 py-3 max-md:gap-2 max-md:px-3">
		<Host name="Button" props={{ variant: 'ghost', size: 'sm', icon: 'chevron-left', onclick: back, ariaLabel: `Back to ${storyline.title}`, children: storyline.title }} />
		<span class="h-5 w-px bg-line max-md:hidden"></span>
		<div class="flex min-w-0 items-center gap-2">
			<span class="font-mono text-base tabular-nums text-fg-subtle">C{index + 1}</span>
			<h1 class="truncate text-lg font-semibold text-fg">{clip?.title ?? ''}</h1>
			{#if clip}<Host name="Badge" props={{ variant: status.variant, size: 'sm', children: status.label }} />{/if}
			{#if range}<Host name="Badge" props={{ variant: 'neutral', size: 'sm', children: range }} />{/if}
		</div>
		<div class="ml-auto flex items-center gap-2">
			<span class="font-mono text-sm tabular-nums text-fg-subtle max-md:hidden">{index + 1} / {clipIds.length}</span>
			<Host name="IconButton" props={{ icon: 'chevron-left', label: 'Previous clip', size: 'sm', disabled: !prevId, onclick: () => prevId && go({ clip: prevId }) }} />
			<Host name="IconButton" props={{ icon: 'chevron-right', label: 'Next clip', size: 'sm', disabled: !nextId, onclick: () => nextId && go({ clip: nextId }) }} />
			<Host name="Button" props={{ variant: approved ? 'secondary' : 'primary', size: 'md', icon: approved ? 'undo' : 'check', loading: busy, disabled: !viewed || viewed.state !== 'ready', onclick: toggleApprove, children: approved ? 'Unapprove clip' : 'Approve clip' }} />
		</div>
	</header>

	<div class="flex min-h-0 flex-1 flex-col md:flex-row">
		<div class="flex min-h-0 min-w-0 flex-1 flex-col max-md:flex-none">
			<div bind:this={stageEl} class="relative min-h-0 flex-1 bg-black max-md:h-[46vh] max-md:flex-none" data-stage>
				{#if !clip || !viewed}
					<Host name="EmptyState" props={{ icon: 'film', title: 'Not generated yet', description: 'This clip is waiting for a first render. Ask your agent to generate it.' }} />
				{:else if compareRevs}
					<CompareStage a={compareRevs[0]} b={compareRevs[1]} currentId={clip.current_revision_id} mode={compareMode} onMode={(next) => (compareMode = next)} onClose={() => setCompare(null)} />
				{:else if viewed.state !== 'ready' || !viewed.url}
					<PendingState revision={viewed} />
				{:else}
					{#key viewed.id}
						<video
							bind:this={video}
							class="absolute inset-0 h-full w-full bg-black object-contain"
							src={viewed.url}
							loop={looping}
							{muted}
							playsinline
							preload="metadata"
							ontimeupdate={() => (playhead = Math.round((video?.currentTime ?? 0) * 1000))}
							onloadedmetadata={() => (measured = Math.round((video?.duration ?? 0) * 1000))}
							onplay={() => (paused = false)}
							onpause={() => (paused = true)}
							onclick={togglePlay}
							aria-label="Clip video"
						></video>
					{/key}
					{#if paused}
						<button type="button" class="absolute left-1/2 top-1/2 z-10 flex h-14 w-14 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-lg bg-black/60 text-white hover:bg-black/75" aria-label="Play" onclick={togglePlay}>
							<Host name="Icon" props={{ name: 'play', className: 'h-6 w-6' }} />
						</button>
					{/if}
					<div class="pointer-events-none absolute left-3 top-3 z-20 flex items-center gap-2 font-mono text-sm tabular-nums text-fg-muted">
						<span>C{index + 1}{dims ? ` · ${dims}` : ''}</span>
					</div>
					{#if current}
						<div class="pointer-events-none absolute right-3 top-3 z-20 flex items-center gap-1.5 text-sm text-fg-muted" data-now-block>
							<Host name="Icon" props={{ name: 'layers', className: 'h-3.5 w-3.5' }} />Now in block {String(current.number).padStart(2, '0')}
						</div>
					{/if}
				{/if}
			</div>

			{#if clip && viewed && viewed.state === 'ready' && !compareRevs}
				<div class="flex flex-wrap items-center gap-2 border-t border-line bg-surface-1 px-4 py-2">
					<Host name="IconButton" props={{ icon: paused ? 'play' : 'pause', label: paused ? 'Play' : 'Pause', size: 'sm', onclick: togglePlay }} />
					<span class="font-mono text-sm tabular-nums text-fg">{formatDuration(playhead)}</span>
					<span class="font-mono text-sm tabular-nums text-fg-subtle">/ {formatDuration(duration)}</span>
					<Host name="IconButton" props={{ icon: 'refresh', label: looping ? 'Loop on' : 'Loop off', size: 'sm', active: looping, ariaPressed: looping, onclick: () => (looping = !looping) }} />
					<Host name="IconButton" props={{ icon: 'audio', label: muted ? 'Unmute' : 'Mute', size: 'sm', active: !muted, ariaPressed: !muted, onclick: () => (muted = !muted) }} />
					<span class="ml-auto text-sm text-fg-subtle max-md:hidden">{draft ? 'Range selected' : 'Drag on the timeline to comment on a range'}</span>
					<div class="flex items-center gap-0.5 rounded bg-surface-2 p-0.5" role="group" aria-label="Speed">
						{#each [0.5, 1] as speed (speed)}
							<button type="button" class="rounded px-2 py-1 font-mono text-sm tabular-nums {rate === speed ? 'bg-surface-3 text-signal' : 'text-fg-muted hover:text-fg'}" aria-pressed={rate === speed} onclick={() => (rate = speed)}>{speed}×</button>
						{/each}
					</div>
					<Host name="IconButton" props={{ icon: 'expand', label: 'Fullscreen', size: 'sm', onclick: fullscreen }} />
				</div>
				<ClipTimeline
					durationMs={duration}
					playheadMs={playhead}
					{segments}
					{thumbs}
					markers={timed}
					{selectedId}
					{draft}
					onSeek={seek}
					onDraft={(span) => (draft = span)}
					onSelect={selectComment}
				/>
			{/if}

			<RevisionStrip
				{revisions}
				viewedId={viewed?.id ?? null}
				currentId={clip?.current_revision_id ?? null}
				comparing={!!compareRevs}
				compareIds={compareIds ?? []}
				{busy}
				onSelect={view}
				onSetCurrent={makeCurrent}
				onCompare={toggleCompare}
			/>
		</div>

		<div class="flex min-h-0 w-full shrink-0 flex-col border-l border-line md:w-[420px] max-md:flex-1">
			{#if clip}
				<CommentsPanel
					{storyline}
					subjectKind="clip"
					subjectId={clipId}
					revisionId={viewed?.id ?? null}
					bind:selectedId
					time={panelTime}
					timeHint={hint}
					onSelect={selectComment}
					onCompare={startCompare}
				>
					{#snippet listExtra()}
						{#if viewed}
							<section class="m-3 rounded border border-line bg-surface-1" data-generation-card>
								<div class="flex items-center justify-between border-b border-line px-3 py-2">
									<h3 class="text-base font-semibold text-fg">Generation</h3>
									{#if viewed.generation_id}
										<a class="inline-flex items-center gap-1 font-mono text-sm tabular-nums text-signal hover:underline" href={generationHref(viewed.generation_id)} target="_blank" rel="noopener noreferrer">
											{shortId(viewed.generation_id)} <Host name="Icon" props={{ name: 'external-link', className: 'h-3 w-3' }} />
										</a>
									{/if}
								</div>
								<dl class="divide-y divide-line text-sm">
									{#each [
										{ k: 'Length', v: viewed.duration_ms !== null ? `${(viewed.duration_ms / 1000).toFixed(1)} s` : '' },
										{ k: 'Seed', v: viewed.seed !== null ? String(viewed.seed) : '' },
										{ k: 'Made by', v: `${viewed.created_by.kind === 'user' ? 'You' : viewed.created_by.label} · v${viewed.number}` }
									].filter((row) => row.v) as row (row.k)}
										<div class="flex items-center justify-between px-3 py-1.5">
											<dt class="font-mono text-sm uppercase tracking-[0.06em] text-fg-subtle">{row.k}</dt>
											<dd class="font-mono tabular-nums text-fg">{row.v}</dd>
										</div>
									{/each}
								</dl>
							</section>
						{/if}
					{/snippet}
				</CommentsPanel>
			{/if}
		</div>
	</div>
</div>
