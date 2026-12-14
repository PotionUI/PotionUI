<script>
	import Host from './Host.svelte';
	import CommentThread from './CommentThread.svelte';
	import { bindHost, toast } from './host.ts';
	import { addressedNumbers, commentCounts, defaultFilter, filterComments, frameTitle, groupComments, joinNumbers, latestAgentPost, nextNumber, scopeComments, allComments, groupAll, splitResolved } from './comments.ts';
	import { formatDuration, relativeTime } from '../format.ts';
	import * as api from '../api.ts';
	import { refresh } from '../store.svelte.ts';
	let { storyline, subjectKind = null, subjectId = null, revisionId = null, go = undefined, host = null, compact = false, activeFrameId = null, selectedId = $bindable(null), pin = $bindable(null), mode = $bindable('point'), time = null, timeHint = '', pinsNote = '', onSelect, onFrameSelect, onCompare, onSubmitted, composerExtra, listExtra } = $props();
	$effect.pre(() => {
		bindHost(host);
	});
	let scope = $derived(subjectKind && subjectId ? { kind: subjectKind, id: subjectId } : null);
	let viewedRevisionId = $derived(revisionId);
	const TABS = [
		{ id: 'all', label: 'All' },
		{ id: 'to_check', label: 'To check' },
		{ id: 'open', label: 'Open' },
		{ id: 'resolved', label: 'Resolved' }
	];
	let block = $derived(scope?.kind === 'block' ? (storyline.blocks.find((b) => b.id === scope.id) ?? null) : null);
	let clip = $derived(scope?.kind === 'clip' ? (storyline.clips.find((c) => c.id === scope.id) ?? null) : null);
	let all = $derived(scope ? scopeComments(storyline, scope) : allComments(storyline));
	let counts = $derived(commentCounts(all));
	let chosen = $state(null);
	let filter = $derived(chosen && (chosen !== 'to_check' || counts.to_check > 0) ? chosen : defaultFilter(counts));
	let showResolved = $state(false);
	let text = $state('');
	let sending = $state(false);
	let filtered = $derived(filterComments(all, filter));
	let split = $derived(splitResolved(filtered));
	let collapseResolved = $derived(filter === 'all' && !showResolved);
	let listed = $derived(collapseResolved ? split.active : filtered);
	let hiddenResolved = $derived(collapseResolved ? split.resolved.length : 0);
	let groups = $derived(scope ? groupComments(listed, block) : groupAll(storyline, listed));
	let activeFrame = $derived(block?.frames.find((f) => f.id === activeFrameId) ?? null);
	let tabs = $derived(TABS.filter((t) => t.id !== 'to_check' || counts.to_check > 0));
	let numberForNew = $derived(nextNumber(all));
	let eyebrow = $derived(counts.to_check > 0
		? `${counts.open} open · ${counts.to_check} to check`
		: `${counts.open} open${counts.resolved ? ` · ${counts.resolved} resolved` : ''}`);
	let post = $derived.by(() => {
		const candidates = [];
		if (block) {
			block.frames.forEach((frame, index) => {
				const frameComments = all.filter((c) => c.subject_kind === 'frame' && c.subject_id === frame.id);
				const revision = latestAgentPost(frame.revisions, frameComments);
				if (!revision)
					return;
				const first = frameComments.find((c) => c.addressed_revision_id === revision.id);
				candidates.push({
					subjectId: frame.id,
					subjectLabel: frameTitle(frame, index),
					revision,
					before: first?.revision_id ?? null,
					numbers: addressedNumbers(revision, frameComments)
				});
			});
		}
		else if (clip) {
			const revision = latestAgentPost(clip.revisions, all);
			if (revision) {
				const first = all.find((c) => c.addressed_revision_id === revision.id);
				candidates.push({ subjectId: clip.id, subjectLabel: clip.title, revision, before: first?.revision_id ?? null, numbers: addressedNumbers(revision, all) });
			}
		}
		if (candidates.length === 0)
			return null;
		return candidates.reduce((a, b) => (Date.parse(b.revision.created_at) > Date.parse(a.revision.created_at) ? b : a));
	});
	let canPin = $derived(scope?.kind === 'block' && !!activeFrame);
	let placeholder = $derived(scope?.kind === 'clip'
		? timeHint || 'Comment on this clip'
		: pin
			? 'Describe what is wrong at this pin'
			: 'Comment on the whole block, or click the frame to pin one');
	function revisionsFor(comment) {
		if (comment.subject_kind === 'frame') {
			for (const b of storyline.blocks) {
				const found = b.frames.find((f) => f.id === comment.subject_id);
				if (found)
					return found.revisions;
			}
			return [];
		}
		if (comment.subject_kind === 'clip')
			return storyline.clips.find((c) => c.id === comment.subject_id)?.revisions ?? [];
		return [];
	}
	function aspectFor(comment) {
		const revision = revisionsFor(comment).find((r) => r.id === comment.revision_id) ?? revisionsFor(comment)[0];
		return revision?.width && revision?.height ? revision.width / revision.height : 1;
	}
	function versionOf(frame) {
		if (!frame)
			return '';
		const wanted = frame.id === activeFrameId ? (viewedRevisionId ?? frame.current_revision_id) : frame.current_revision_id;
		const revision = frame.revisions.find((r) => r.id === wanted);
		return revision ? `v${revision.number}` : '';
	}
	function thumbOf(frame) {
		const revision = frame?.revisions.find((r) => r.id === frame.current_revision_id);
		return revision?.thumbnail_url ?? revision?.url ?? null;
	}
	function failed(error, fallback) {
		toast('error', api.errorMessage(error, fallback));
	}
	async function settle(action, fallback) {
		try {
			await action();
			await refresh();
			return true;
		}
		catch (error) {
			failed(error, fallback);
			return false;
		}
	}
	async function submit() {
		const body = text.trim();
		if (!body || sending || !scope)
			return;
		let input;
		if (scope.kind === 'clip' && clip) {
			input = {
				subject_kind: 'clip',
				subject_id: clip.id,
				revision_id: clip.current_revision_id,
				time_start_ms: time?.start ?? null,
				time_end_ms: time?.end ?? null,
				text: body
			};
		}
		else if (pin && activeFrame && mode !== 'block') {
			input = { subject_kind: 'frame', subject_id: activeFrame.id, revision_id: viewedRevisionId ?? activeFrame.current_revision_id, pin, text: body };
		}
		else {
			input = { subject_kind: 'block', subject_id: scope.id, text: body };
		}
		sending = true;
		try {
			const created = await api.addComment(storyline.id, input);
			text = '';
			pin = null;
			await refresh();
			if (created) {
				selectedId = created.id;
				onSubmitted?.(created);
			}
		}
		catch (error) {
			failed(error, 'Could not post the comment');
		}
		finally {
			sending = false;
		}
	}
	async function reply(parent, body) {
		return settle(() => api.addComment(storyline.id, {
			subject_kind: parent.subject_kind,
			subject_id: parent.subject_id,
			revision_id: parent.revision_id,
			parent_id: parent.id,
			text: body
		}), 'Could not post the reply');
	}
	async function resolve(comment) {
		await settle(() => api.resolveComment(comment.id), 'Could not resolve the comment');
	}
	async function reopen(comment) {
		await settle(() => api.reopenComment(comment.id), 'Could not reopen the comment');
	}
	async function remove(comment) {
		await settle(() => api.deleteComment(comment.id), 'Could not delete the comment');
	}
	function select(comment) {
		selectedId = comment.id;
		if (!scope && go) {
			if (comment.subject_kind === 'clip')
				go({ clip: comment.subject_id, block: null, frame: null, compare: null });
			else {
				const owner = storyline.blocks.find((b) => (comment.subject_kind === 'block' ? b.id === comment.subject_id : b.frames.some((f) => f.id === comment.subject_id)));
				go({ block: owner?.id ?? null, frame: comment.subject_kind === 'frame' ? comment.subject_id : null, clip: null, compare: null });
			}
		}
		onSelect?.(comment);
	}
	function setMode(next) {
		mode = next;
		if (next === 'block')
			pin = null;
		else if (pin && next === 'point' && pin.kind === 'box')
			pin = null;
		else if (pin && next === 'box' && pin.kind === 'point')
			pin = null;
	}
	function onKey(event) {
		if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
			event.preventDefault();
			void submit();
		}
		else if (event.key === 'Escape' && pin) {
			event.stopPropagation();
			pin = null;
		}
	}
</script>

<section class="flex min-h-0 flex-1 flex-col bg-surface-1" data-comments-panel={scope?.kind ?? 'all'}>
	{#if !compact}
		<header class="flex items-center gap-2 border-b border-line px-4 py-3">
			<Host name="Icon" props={{ name: 'chat', className: 'h-4 w-4 text-signal' }} />
			<h2 class="text-base font-semibold text-fg">Comments</h2>
			<span class="font-mono text-sm uppercase tracking-[0.06em] text-fg-subtle tabular-nums">{eyebrow}</span>
		</header>
	{/if}

	<div class="flex items-center gap-1 border-b border-line px-3 py-2" role="tablist" aria-label="Filter comments">
		<div class="flex items-center gap-0.5 rounded bg-surface-2 p-0.5">
			{#each tabs as tab (tab.id)}
				<button
					type="button"
					role="tab"
					aria-selected={filter === tab.id}
					class="inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-sm {filter === tab.id ? 'bg-surface-3 text-signal' : 'text-fg-muted hover:text-fg'}"
					data-filter={tab.id}
					onclick={() => (chosen = tab.id)}
				>
					{tab.label}
					<span class="font-mono text-sm tabular-nums {filter === tab.id ? 'text-signal' : 'text-fg-subtle'}">{counts[tab.id]}</span>
				</button>
			{/each}
		</div>
		{#if pinsNote}<span class="ml-auto text-sm text-fg-subtle">{pinsNote}</span>{/if}
	</div>

	<div class="min-h-0 flex-1 overflow-y-auto" data-comments-list>
		{#if post && counts.to_check > 0 && !compact}
			<div class="flex items-start gap-3 border-b border-line bg-surface-2 px-4 py-3" data-agent-post>
				<span class="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded border border-line-strong bg-surface-3 text-fg-muted">
					<Host name="Icon" props={{ name: 'plug', className: 'h-3.5 w-3.5' }} />
				</span>
				<div class="min-w-0 flex-1">
					<p class="text-sm text-fg"><span class="font-semibold">{post.revision.created_by.label}</span> posted <span class="font-semibold">v{post.revision.number}</span> of {post.subjectLabel}</p>
					{#if post.numbers.length > 0}
						<p class="text-sm text-fg-muted">Says it fixed comment{post.numbers.length === 1 ? '' : 's'} {joinNumbers(post.numbers)} · <span class="font-mono tabular-nums">{relativeTime(post.revision.created_at)}</span></p>
					{:else}
						<p class="font-mono text-sm tabular-nums text-fg-muted">{relativeTime(post.revision.created_at)}</p>
					{/if}
					{#if post.revision.message}<p class="mt-1 text-sm text-fg-muted">{post.revision.message}</p>{/if}
				</div>
				{#if onCompare && post.before}
					<Host name="Button" props={{ variant: 'ghost', size: 'xs', icon: 'editor-compare', onclick: () => onCompare?.(post.subjectId, [post.before, post.revision.id]), children: 'Compare' }} />
				{/if}
			</div>
		{/if}

		{#if groups.length === 0}
			<Host
				name="EmptyState"
				props={{
					compact: true,
					icon: 'chat',
					title: counts.all === 0 ? 'No comments yet' : filter === 'to_check' ? 'Nothing to check' : filter === 'resolved' ? 'Nothing resolved yet' : 'No open comments',
					description: counts.all === 0 ? (scope?.kind === 'clip' ? 'Comment on the clip, or drag on the timeline to flag a range.' : 'Click the frame to pin a comment, or write one on the whole block.') : ''
				}}
			/>
		{/if}

		{#each groups as group (group.key)}
			{#if !scope && !compact}
				<button
					type="button"
					class="flex w-full items-center gap-2 border-b border-line bg-surface-1 px-3 py-2 text-left text-sm text-fg-muted hover:bg-surface-2"
					data-group={group.key}
					onclick={() => (group.clipId ? go?.({ clip: group.clipId, block: null, frame: null, compare: null }) : go?.({ block: group.blockId ?? null, clip: null, frame: null, compare: null }))}
				>
					<span class="truncate">{group.label}</span>
					<span class="ml-auto font-mono tabular-nums text-fg-subtle">{group.comments.length}</span>
				</button>
			{:else if !compact && scope?.kind === 'block'}
				{#if group.kind === 'frame' && group.frame}
					{@const frame = group.frame}
					<button
						type="button"
						class="flex w-full items-center gap-2 border-b border-line bg-surface-1 px-3 py-2 text-left text-sm text-fg-muted hover:bg-surface-2"
						onclick={() => onFrameSelect?.(frame.id)}
						data-group={group.key}
					>
						{#if thumbOf(frame)}<img class="h-6 w-5 rounded-sm object-cover" src={thumbOf(frame)} alt="" />{/if}
						<span>{frameTitle(frame, block?.frames.findIndex((f) => f.id === frame.id) ?? 0)}</span>
						<span class="font-mono tabular-nums">{versionOf(frame)}</span>
						{#if frame.id === activeFrameId}<span class="text-signal">· viewing</span>{/if}
						<span class="ml-auto font-mono tabular-nums text-fg-subtle">{group.comments.length}</span>
					</button>
				{:else}
					<div class="flex items-center gap-2 border-b border-line bg-surface-1 px-3 py-2 text-sm text-fg-muted" data-group={group.key}>
						<span class="flex h-6 w-6 items-center justify-center rounded border border-dashed border-line-strong text-fg-subtle"><Host name="Icon" props={{ name: 'layers', className: 'h-3.5 w-3.5' }} /></span>
						<span>Whole block</span>
						<span class="ml-auto font-mono tabular-nums text-fg-subtle">{group.comments.length}</span>
					</div>
				{/if}
			{/if}
			{#each group.comments as comment (comment.id)}
				<CommentThread
					{comment}
					{compact}
					selected={comment.id === selectedId}
					revisions={revisionsFor(comment)}
					aspect={aspectFor(comment)}
					onSelect={select}
					onResolve={resolve}
					onReopen={reopen}
					onReply={reply}
					onDelete={remove}
				/>
			{/each}
		{/each}

		{#if hiddenResolved > 0}
			<div class="flex items-center gap-2 border-b border-line px-4 py-2.5 text-sm text-fg-muted">
				<Host name="Icon" props={{ name: 'check', className: 'h-3.5 w-3.5 text-success' }} />
				<span>{hiddenResolved} resolved</span>
				<button type="button" class="ml-auto inline-flex items-center gap-1 text-signal hover:underline" onclick={() => (showResolved = true)}>
					Show <Host name="Icon" props={{ name: 'chevron-down', className: 'h-3 w-3' }} />
				</button>
			</div>
		{:else if filter === 'all' && showResolved && split.resolved.length > 0}
			<div class="flex items-center border-b border-line px-4 py-2.5 text-sm text-fg-muted">
				<button type="button" class="ml-auto inline-flex items-center gap-1 text-signal hover:underline" onclick={() => (showResolved = false)}>
					Hide resolved <Host name="Icon" props={{ name: 'chevron-up', className: 'h-3 w-3' }} />
				</button>
			</div>
		{/if}
		{@render listExtra?.()}
	</div>

	{#if scope}
	<footer class="border-t border-line bg-surface-1 p-3" data-composer>
		<div class="rounded border border-line-strong bg-surface-1 focus-within:border-line-hover">
			<textarea
				class="block min-h-14 w-full resize-none bg-transparent px-3 py-2 text-base text-fg placeholder:text-fg-subtle focus:outline-none"
				{placeholder}
				aria-label="Write a comment"
				rows={compact ? 2 : 2}
				bind:value={text}
				onkeydown={onKey}
			></textarea>
		</div>
		<div class="mt-2 flex items-center gap-2">
			{#if canPin}
				<div class="flex items-center gap-0.5 rounded bg-surface-2 p-0.5" role="group" aria-label="Pin mode">
					{#each [{ id: 'point', label: 'Point', icon: 'pin' }, { id: 'box', label: 'Box', icon: 'expand' }, { id: 'block', label: 'Block', icon: 'layers' }] as item (item.id)}
						<button
							type="button"
							class="inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-sm {mode === item.id ? 'bg-surface-3 text-signal' : 'text-fg-muted hover:text-fg'}"
							aria-pressed={mode === item.id}
							data-pin-mode={item.id}
							onclick={() => setMode(item.id)}
						>
							<Host name="Icon" props={{ name: item.icon, className: 'h-3.5 w-3.5' }} />{item.label}
						</button>
					{/each}
				</div>
				{#if pin}<span class="font-mono text-sm tabular-nums text-fg-muted" data-pin-number>#{numberForNew}</span>{/if}
			{:else if scope?.kind === 'clip' && time}
				<span class="inline-flex items-center gap-1 rounded border border-line bg-surface-2 px-2 py-1 font-mono text-sm tabular-nums text-fg-muted" data-time-chip>
					<Host name="Icon" props={{ name: 'clock', className: 'h-3 w-3' }} />
					{formatDuration(time.start)}{time.end !== null ? `–${formatDuration(time.end)}` : ''}
				</span>
			{/if}
			<span class="ml-auto flex items-center gap-2">
				{@render composerExtra?.()}
				<Host name="Button" props={{ variant: 'secondary', size: 'sm', loading: sending, disabled: !text.trim(), onclick: submit, children: 'Comment' }} />
			</span>
		</div>
	</footer>
	{/if}
</section>
