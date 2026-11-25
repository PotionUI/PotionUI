<script lang="ts">
	import Icon from '$lib/components/Icon.svelte';
	import { Badge, Button, IconButton, LoadErrorState, Spinner } from '$lib/components/ui';
	import { timeAgo } from '$lib/utils/relativeTime';
	import { confirmDialog } from '$lib/stores/confirm';
	import { nsfwFilterStore } from '$lib/stores/nsfwFilter';
	import { cropStyle, describePin } from '$lib/notes/pin';
	import { formatRange } from '$lib/notes/time';
	import { shortId, tagLabel } from '$lib/notes/model';
	import type { NoteDetail, NoteMessage, NoteTag } from '$lib/types/notes';

	let {
		detail,
		loading = false,
		error = null,
		position,
		number,
		total,
		tags,
		cropUrl = null,
		mediaAspect = 1,
		outputLabel = '',
		sending = false,
		onBack,
		onReply,
		onStatus,
		onDelete,
		onOpenGeneration,
		onRetry
	}: {
		detail: NoteDetail | null;
		loading?: boolean;
		error?: string | null;
		position: number;
		number: number;
		total: number;
		tags: NoteTag[];
		cropUrl?: string | null;
		mediaAspect?: number;
		outputLabel?: string;
		sending?: boolean;
		onBack: () => void;
		onReply: (text: string) => Promise<boolean>;
		onStatus: (status: 'open' | 'resolved') => void;
		onDelete: () => void;
		onOpenGeneration: (generationId: string) => void;
		onRetry: () => void;
	} = $props();

	let reply = $state('');
	let resolved = $derived(detail?.status === 'resolved');
	let aspect = $derived(detail?.output?.width && detail.output.height ? detail.output.width / detail.output.height : mediaAspect);
	let crop = $derived(detail?.pin ? cropStyle(detail.pin, 56, aspect) : null);
	let linked = $derived(detail ? detail.thread.filter((m) => m.follow_up) : []);

	async function confirmDelete() {
		const ok = await confirmDialog({
			title: 'Delete this note?',
			message: 'The note and its replies are removed. This cannot be undone.',
			variant: 'danger',
			confirmLabel: 'Delete'
		});
		if (ok) onDelete();
	}

	async function send() {
		if (!reply.trim() || sending) return;
		if (await onReply(reply)) reply = '';
	}

	function keydown(event: KeyboardEvent) {
		if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
			event.preventDefault();
			void send();
		}
	}

	function initials(message: NoteMessage): string {
		return message.author === 'mcp' ? '' : 'YO';
	}
</script>

<section class="flex flex-col" data-note-thread aria-label="Note thread">
	<div class="flex items-center justify-between px-4 pb-1 pt-3">
		<button type="button" class="inline-flex items-center gap-1 text-base text-fg-muted hover:text-fg" onclick={onBack} data-note-back>
			<Icon name="chevron-left" className="h-3.5 w-3.5" />
			All notes
		</button>
		<span class="font-mono text-sm tabular-nums text-fg-subtle">{position} of {total}</span>
	</div>

	{#if loading && !detail}
		<div class="flex items-center justify-center p-8"><Spinner size="md" /></div>
	{:else if error && !detail}
		<LoadErrorState message={error} onRetry={onRetry} />
	{:else if detail}
		<div class="mx-3 mb-3 rounded-lg border border-line bg-surface-1">
			<div class="flex items-start gap-3 p-3">
				{#if cropUrl && crop}
					<div class="relative h-14 w-14 shrink-0 overflow-hidden rounded border border-line bg-black" data-note-crop aria-hidden="true">
						<img
							src={cropUrl}
							alt=""
							class="absolute max-w-none"
							style={`width:${crop.width}px;height:${crop.height}px;left:${crop.left}px;top:${crop.top}px`}
						/>
					</div>
				{/if}
				<div class="min-w-0 flex-1">
					<div class="flex flex-wrap items-center gap-1.5">
						{#each detail.tags as key (key)}
							<span class="rounded border border-line bg-surface-2 px-1.5 text-sm text-fg-muted">{tagLabel(key, tags)}</span>
						{/each}
						{#if detail.time}
							<span class="inline-flex items-center gap-1 rounded border border-line bg-surface-2 px-1.5 font-mono text-sm font-semibold tabular-nums text-fg">
								<Icon name="clock" className="h-3 w-3 text-fg-subtle" />{formatRange(detail.time)}
							</span>
						{/if}
						<span class="ml-auto" data-note-status={detail.status}>
							<Badge variant={resolved ? 'success' : 'signal'} size="sm" class="uppercase tracking-wide">
								{#if resolved}<Icon name="check" className="h-3 w-3" strokeWidth={2.5} />{/if}
								{resolved ? 'Resolved' : 'Open'}
							</Badge>
						</span>
					</div>
					<p class="mt-1.5 font-mono text-sm uppercase tabular-nums leading-4 text-fg-subtle">
						Note {number}{outputLabel ? ` · ${outputLabel}` : ''} · {detail.pin ? describePin(detail.pin) : 'No pin'}
					</p>
				</div>
			</div>

			<ol class="flex flex-col border-t border-line">
				<li class="flex gap-2.5 px-3 py-2.5" data-thread-message="origin">
					<span class="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded border border-line-strong bg-surface-2 font-mono text-sm text-fg-muted">
						{#if detail.origin === 'mcp'}<Icon name="plug" className="h-3 w-3" />{:else}YO{/if}
					</span>
					<div class="min-w-0 flex-1">
						<p class="text-base">
							<span class="font-semibold text-fg">{detail.origin === 'mcp' ? 'Claude' : 'You'}</span>
							{#if detail.origin === 'mcp'}<span class="text-fg-muted"> · via MCP{detail.origin_label ? ` · ${detail.origin_label}` : ''}</span>{/if}
							<span class="ml-1 font-mono text-sm tabular-nums text-fg-subtle">{timeAgo(detail.created_at)}</span>
						</p>
						<p class="mt-0.5 whitespace-pre-wrap break-words text-base leading-5 text-fg">{detail.text}</p>
					</div>
				</li>

				{#each detail.thread as message (message.id)}
					{#if message.kind !== 'message'}
						<li class="flex items-center gap-2 border-t border-line bg-surface-2/40 px-3 py-1.5 text-sm text-fg-muted" data-thread-event={message.kind}>
							<Icon name={message.kind === 'resolve' ? 'check' : 'undo'} className="h-3 w-3" />
							<span>
								{message.kind === 'resolve' ? 'Resolved' : 'Reopened'} by {message.author === 'mcp' ? 'Claude' : 'you'}{message.author === 'mcp' ? ' · via MCP' : ''}
							</span>
							<span class="ml-auto font-mono tabular-nums text-fg-subtle">{timeAgo(message.created_at)}</span>
						</li>
					{/if}
					{#if message.kind !== 'reopen' && (message.kind === 'message' || message.text)}
						<li class="flex gap-2.5 px-3 py-2.5" data-thread-message={message.author}>
							<span class="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded border border-line-strong bg-surface-2 font-mono text-sm text-fg-muted">
								{#if message.author === 'mcp'}<Icon name="plug" className="h-3 w-3" />{:else}{initials(message)}{/if}
							</span>
							<div class="min-w-0 flex-1">
								<p class="text-base">
									<span class="font-semibold text-fg">{message.author === 'mcp' ? 'Claude' : 'You'}</span>
									{#if message.author === 'mcp'}
										<span class="text-fg-muted" data-thread-origin> · via MCP{message.origin_label ? ` · ${message.origin_label}` : ''}</span>
									{/if}
									<span class="ml-1 font-mono text-sm tabular-nums text-fg-subtle">{timeAgo(message.created_at)}</span>
								</p>
								<p class="mt-0.5 whitespace-pre-wrap break-words text-base leading-5 text-fg">{message.text}</p>
								{#if message.follow_up}
									<div class="mt-2 flex items-center gap-2.5 rounded border border-line bg-surface-2 p-1.5" data-note-rerun={message.follow_up.generation_id}>
										<span class="flex h-10 w-10 shrink-0 items-center justify-center overflow-hidden rounded bg-surface-3 text-fg-subtle">
											{#if message.follow_up.thumbnail_url}
												<img src={message.follow_up.thumbnail_url} alt="" class="h-full w-full object-cover {$nsfwFilterStore.mode === 'show' ? '' : 'blur-sm'}" data-rerun-thumb />
											{:else}
												<Icon name="image" className="h-4 w-4" />
											{/if}
										</span>
										<div class="min-w-0 flex-1 text-sm">
											<p class="text-fg"><Icon name="refresh" className="mr-1 inline h-3 w-3" />Rerun <span class="font-mono tabular-nums text-signal">gen {shortId(message.follow_up.generation_id)}</span></p>
											<p class="text-fg-subtle">{message.follow_up.available ? message.follow_up.status : 'No longer available'}</p>
										</div>
										{#if message.follow_up.available}
											<Button size="sm" icon="external-link" onclick={() => onOpenGeneration(message.follow_up!.generation_id)}>Open</Button>
										{/if}
									</div>
								{/if}
							</div>
						</li>
					{/if}
				{/each}
			</ol>

			{#if error}<p class="border-t border-line px-3 py-2 text-sm text-danger" role="alert">{error}</p>{/if}

			<div class="sticky bottom-0 flex flex-col gap-2 rounded-b-lg border-t border-line bg-surface-1 p-3">
				<textarea
					class="input min-h-[40px] resize-y text-base"
					rows="1"
					placeholder="Reply to Claude"
					aria-label="Reply"
					data-note-reply
					bind:value={reply}
					onkeydown={keydown}
				></textarea>
				<div class="flex items-center justify-between gap-2">
					<div class="flex items-center gap-1">
						{#if resolved}
							<Button variant="ghost" size="sm" icon="undo" onclick={() => onStatus('open')} attrs={{ 'data-note-reopen': true }}>Reopen</Button>
						{:else}
							<Button variant="ghost" size="sm" icon="check" onclick={() => onStatus('resolved')} attrs={{ 'data-note-resolve': true }}>Resolve</Button>
						{/if}
						<IconButton icon="trash" label="Delete note" size="sm" onclick={confirmDelete} />
					</div>
					<Button variant="primary" size="sm" onclick={send} loading={sending} disabled={!reply.trim()} attrs={{ 'data-note-send': true }}>Send</Button>
				</div>
			</div>
		</div>

		{#if linked.length > 0}
			<section class="mx-3 mb-3 rounded-lg border border-line bg-surface-1" data-note-linked>
				<header class="flex items-center justify-between px-3 py-2">
					<h3 class="text-base font-semibold text-fg">Linked generations</h3>
					<span class="font-mono text-sm tabular-nums text-fg-subtle">{linked.length}</span>
				</header>
				<ul class="border-t border-line">
					{#each linked as message (message.id)}
						<li class="flex items-center gap-2 px-3 py-2 text-sm">
							<Icon name="refresh" className="h-3 w-3 text-fg-subtle" />
							<span class="font-mono tabular-nums text-signal">gen {shortId(message.follow_up?.generation_id)}</span>
							<span class="min-w-0 flex-1 truncate text-fg-muted">{message.text}</span>
						</li>
					{/each}
				</ul>
			</section>
		{/if}
	{/if}
</section>
