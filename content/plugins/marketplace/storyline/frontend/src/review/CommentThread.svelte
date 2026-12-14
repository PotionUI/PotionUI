<script>
	import Host from './Host.svelte';
	import { confirmAction } from './host.ts';
	import { cropStyle } from './pin.ts';
	import { isRange } from './timeline.ts';
	import { revisionAddressedBy } from './comments.ts';
	import { formatDuration, relativeTime } from '../format.ts';
	let { comment, selected = false, revisions = [], aspect = 1, compact = false, onSelect, onResolve, onReopen, onReply, onDelete } = $props();
	let replying = $state(false);
	let reply = $state('');
	let sending = $state(false);
	let busy = $state(false);
	let showReplies = $state(true);
	let addressed = $derived(comment.status === 'addressed');
	let resolved = $derived(comment.status === 'resolved');
	let pair = $derived(revisionAddressedBy(comment, revisions));
	let mine = $derived(comment.author.kind === 'user');
	let statusLabel = $derived(addressed ? `Addressed in v${comment.addressed_revision_number ?? ''}` : resolved ? 'Resolved' : 'Open');
	let statusVariant = $derived(resolved ? 'success' : 'signal');
	let timeLabel = $derived(comment.time_start_ms === null
		? ''
		: isRange(comment)
			? `${formatDuration(comment.time_start_ms)}–${formatDuration(comment.time_end_ms ?? comment.time_start_ms)}`
			: formatDuration(comment.time_start_ms));
	async function run(action) {
		if (busy)
			return;
		busy = true;
		try {
			await action();
		}
		finally {
			busy = false;
		}
	}
	async function submitReply() {
		const text = reply.trim();
		if (!text || sending || !onReply)
			return;
		sending = true;
		const ok = await onReply(comment, text);
		sending = false;
		if (ok) {
			reply = '';
			replying = false;
			showReplies = true;
		}
	}
	async function remove() {
		const ok = await confirmAction({
			title: 'Delete this comment?',
			message: 'The comment and its replies are removed. This cannot be undone.',
			variant: 'danger',
			confirmLabel: 'Delete'
		});
		if (ok)
			await run(() => onDelete?.(comment));
	}
	function thumb(revision) {
		return revision?.thumbnail_url ?? revision?.url ?? null;
	}
</script>

<article
	class="border-b border-line px-3 py-3 {selected ? 'border-l-2 border-l-signal bg-surface-2' : 'border-l-2 border-l-transparent'} {resolved ? 'opacity-70' : ''}"
	data-comment={comment.id}
	data-comment-status={comment.status}
>
	<div class="flex items-start gap-2">
		<button
			type="button"
			class="flex h-6 min-w-6 shrink-0 items-center justify-center rounded border px-1 font-mono text-sm font-semibold tabular-nums {selected ? 'border-signal bg-signal-solid text-white' : addressed ? 'border-dashed border-signal text-signal' : 'border-line-strong bg-surface-2 text-fg-muted'}"
			aria-label={`Select comment ${comment.number}`}
			aria-pressed={selected}
			onclick={() => onSelect?.(comment)}
		>{comment.number}</button>
		{#if timeLabel}
			<span class="inline-flex items-center gap-1 rounded border border-line bg-surface-2 px-1.5 py-0.5 font-mono text-sm tabular-nums text-fg-muted" data-comment-time>
				<Host name="Icon" props={{ name: 'clock', className: 'h-3 w-3' }} />{timeLabel}
			</span>
		{/if}
		<span class="ml-auto">
			<Host name="Badge" props={{ variant: statusVariant, size: 'sm', children: statusLabel }} />
		</span>
	</div>

	<button type="button" class="mt-2 block w-full cursor-pointer text-left text-base text-fg {resolved ? 'text-fg-muted' : ''}" onclick={() => onSelect?.(comment)}>{comment.text}</button>

	<div class="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-fg-subtle">
		<span class="inline-flex items-center gap-1 text-fg-muted">
			{#if comment.author.kind === 'agent'}<Host name="Icon" props={{ name: 'plug', className: 'h-3 w-3' }} />{/if}
			{comment.author.kind === 'user' ? 'You' : comment.author.label}
		</span>
		<span class="font-mono tabular-nums">{relativeTime(comment.created_at)}</span>
		{#if comment.replies.length > 0}
			<button type="button" class="inline-flex items-center gap-1 text-signal hover:underline" aria-expanded={showReplies} onclick={() => (showReplies = !showReplies)}>
				<Host name="Icon" props={{ name: 'chat', className: 'h-3 w-3' }} />
				{comment.replies.length} {comment.replies.length === 1 ? 'reply' : 'replies'}
			</button>
		{/if}
		{#if !compact}
			<button type="button" class="hover:text-fg" onclick={() => (replying = !replying)}>Reply</button>
		{/if}
		{#if mine && onDelete}
			<button type="button" class="ml-auto hover:text-danger" aria-label="Delete comment" onclick={remove}>
				<Host name="Icon" props={{ name: 'trash', className: 'h-3.5 w-3.5' }} />
			</button>
		{/if}
	</div>

	{#if showReplies && comment.replies.length > 0}
		<div class="mt-2 space-y-2 border-l-2 border-line-strong pl-3">
			{#each comment.replies as item (item.id)}
				<div class="rounded bg-surface-2 px-2.5 py-2" data-reply={item.id}>
					<div class="flex items-center gap-2 text-sm">
						{#if item.author.kind === 'agent'}
							<span class="flex h-5 w-5 items-center justify-center rounded border border-line-strong bg-surface-3 text-fg-muted"><Host name="Icon" props={{ name: 'plug', className: 'h-3 w-3' }} /></span>
						{/if}
						<span class="font-semibold text-fg">{item.author.kind === 'user' ? 'You' : item.author.label}</span>
						<span class="font-mono tabular-nums text-fg-subtle">{relativeTime(item.created_at)}</span>
					</div>
					<p class="mt-1 text-sm text-fg-muted">{item.text}</p>
				</div>
			{/each}
		</div>
	{/if}

	{#if addressed}
		<div class="mt-3 rounded border border-signal/30 bg-signal/5 p-2.5" data-addressed-box>
			<p class="flex items-center gap-1.5 text-sm text-signal">
				<Host name="Icon" props={{ name: 'check', className: 'h-3.5 w-3.5' }} />
				Addressed in v{comment.addressed_revision_number} — check &amp; resolve
			</p>
			<div class="mt-2 flex items-center gap-2">
				<Host name="Button" props={{ variant: 'secondary', size: 'xs', icon: 'check', disabled: busy, onclick: () => run(() => onResolve?.(comment)), children: 'Resolve' }} />
				<Host name="Button" props={{ variant: 'ghost', size: 'xs', icon: 'undo', disabled: busy, onclick: () => run(() => onReopen?.(comment)), children: 'Still wrong' }} />
				<span class="ml-auto flex items-center gap-1.5">
					{#each [pair.before, pair.after] as side, index (index)}
						{#if index === 1}<Host name="Icon" props={{ name: 'arrow-right', className: 'h-3 w-3 text-fg-subtle' }} />{/if}
						{#if thumb(side)}
							{@const crop = comment.pin ? cropStyle(comment.pin, 36, aspect) : null}
							<span class="relative block h-9 w-9 overflow-hidden rounded border border-line-strong bg-surface-3" data-before-after={index === 0 ? 'before' : 'after'}>
								{#if crop}
									<img class="absolute max-w-none" src={thumb(side)} alt="" style={`width:${crop.width}px;height:${crop.height}px;left:${crop.left}px;top:${crop.top}px`} />
								{:else}
									<img class="h-full w-full object-cover" src={thumb(side)} alt="" />
								{/if}
							</span>
						{/if}
					{/each}
				</span>
			</div>
		</div>
	{:else if resolved}
		<div class="mt-2">
			<Host name="Button" props={{ variant: 'ghost', size: 'xs', icon: 'undo', disabled: busy, onclick: () => run(() => onReopen?.(comment)), children: 'Reopen' }} />
		</div>
	{/if}

	{#if replying}
		<div class="mt-3 flex flex-col gap-2">
			<textarea
				class="min-h-16 w-full resize-none rounded border border-line-strong bg-surface-1 px-2.5 py-2 text-base text-fg placeholder:text-fg-subtle focus:border-line-hover focus:outline-none"
				placeholder="Reply"
				aria-label="Reply"
				bind:value={reply}
				onkeydown={(event) => {
					if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) void submitReply();
				}}
			></textarea>
			<div class="flex justify-end gap-2">
				<Host name="Button" props={{ variant: 'ghost', size: 'xs', onclick: () => ((replying = false), (reply = '')), children: 'Cancel' }} />
				<Host name="Button" props={{ variant: 'primary', size: 'xs', loading: sending, disabled: !reply.trim(), onclick: submitReply, children: 'Reply' }} />
			</div>
		</div>
	{/if}
</article>
