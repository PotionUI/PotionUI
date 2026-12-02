<script>
	import { formatDuration } from '../format.ts';
	import { assignLanes, msFromPointer, ratioOf, rulerTicks, spanFromDrag } from './timeline.ts';
	let { durationMs, playheadMs, segments = [], thumbs = {}, markers = [], selectedId = null, draft = null, onSeek, onDraft, onSelect } = $props();
	const DRAG_PX = 5;
	let track = $state();
	let width = $state(0);
	let anchor = $state(null);
	let dragged = $state(false);
	let ticks = $derived(rulerTicks(durationMs, Math.max(3, Math.floor(width / 90))));
	let items = $derived(assignLanes(markers
		.filter((c) => c.time_start_ms !== null)
		.map((c) => ({ id: c.id, start: c.time_start_ms ?? 0, end: c.time_end_ms })), durationMs * 0.05));
	let laneCount = $derived(items.reduce((max, item) => Math.max(max, item.lane + 1), 1));
	let byId = $derived(new Map(markers.map((c) => [c.id, c])));
	function percent(ms) {
		return ratioOf(ms, durationMs) * 100;
	}
	function at(event) {
		const rect = track.getBoundingClientRect();
		return msFromPointer(event.clientX, rect.left, rect.width, durationMs);
	}
	function down(event) {
		if (event.button !== 0 || durationMs <= 0)
			return;
		event.currentTarget.setPointerCapture(event.pointerId);
		anchor = { ms: at(event), x: event.clientX };
		dragged = false;
	}
	function move(event) {
		if (!anchor)
			return;
		if (!dragged && Math.abs(event.clientX - anchor.x) < DRAG_PX)
			return;
		dragged = true;
		const span = spanFromDrag(anchor.ms, at(event));
		onDraft?.({ start: span.start, end: span.end });
	}
	function up(event) {
		if (!anchor)
			return;
		if (!dragged) {
			onSeek?.(anchor.ms);
			onDraft?.(null);
		}
		else {
			const span = spanFromDrag(anchor.ms, at(event));
			onSeek?.(span.start);
			onDraft?.({ start: span.start, end: span.end });
		}
		anchor = null;
		dragged = false;
	}
	function key(event) {
		const step = event.shiftKey ? 1000 : 100;
		if (event.key === 'ArrowLeft')
			onSeek?.(Math.max(0, playheadMs - step));
		else if (event.key === 'ArrowRight')
			onSeek?.(Math.min(durationMs, playheadMs + step));
		else
			return;
		event.preventDefault();
		event.stopPropagation();
	}
	function preview(text) {
		return text.length > 24 ? `${text.slice(0, 24)}…` : text;
	}
</script>

<div class="select-none border-t border-line bg-surface-1 px-4 pb-3 pt-2" data-clip-timeline>
	<div class="relative mx-3 h-5">
		{#each ticks as tick (tick)}
			<span class="absolute top-0 -translate-x-1/2 font-mono text-sm tabular-nums text-fg-subtle" style={`left:${percent(tick)}%`}>{formatDuration(tick)}</span>
		{/each}
	</div>

	<div bind:clientWidth={width} class="relative mx-3" style={`height:${laneCount * 26 + 22}px`}>
		<div class="absolute inset-x-0 top-0" style={`height:${laneCount * 26}px`}>
			{#each items as item (item.id)}
				{@const comment = byId.get(item.id)}
				{#if comment}
					{@const selected = comment.id === selectedId}
					<button
						type="button"
						class="absolute flex h-6 items-center gap-1 overflow-hidden whitespace-nowrap rounded border px-1.5 font-mono text-sm tabular-nums {selected ? 'border-signal bg-signal-solid text-white' : comment.status === 'resolved' ? 'border-line bg-surface-2 text-fg-subtle' : 'border-signal/60 bg-signal/15 text-signal'}"
						style={`left:${percent(item.start)}%;width:max(${Math.max(percent(item.end) - percent(item.start), 0)}%, 24px);top:${item.lane * 26}px`}
						aria-label={`Comment ${comment.number}: ${preview(comment.text)}`}
						data-time-marker={comment.id}
						onclick={() => {
							onSelect?.(comment);
							onSeek?.(comment.time_start_ms ?? 0);
						}}
					>
						<span class="font-semibold">{comment.number}</span>
						<span class="truncate font-sans">{preview(comment.text)}</span>
					</button>
				{/if}
			{/each}
			{#if draft}
				<span class="pointer-events-none absolute h-6 rounded border border-dashed border-white bg-white/10" style={`left:${percent(draft.start)}%;width:max(${draft.end !== null ? percent(draft.end) - percent(draft.start) : 0}%, 6px);top:0`} data-time-draft></span>
			{/if}
		</div>

		<div
			bind:this={track}
			class="absolute inset-x-0 bottom-0 h-[22px] cursor-pointer touch-none"
			role="slider"
			tabindex="0"
			aria-label="Clip timeline"
			aria-valuemin="0"
			aria-valuemax={Math.round(durationMs)}
			aria-valuenow={Math.round(playheadMs)}
			data-track
			onpointerdown={down}
			onpointermove={move}
			onpointerup={up}
			onpointercancel={() => ((anchor = null), (dragged = false))}
			onkeydown={key}
		>
			<div class="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 rounded bg-surface-3">
				<div class="h-full rounded bg-fg" style={`width:${percent(playheadMs)}%`}></div>
				{#if draft}
					<div class="absolute top-0 h-full rounded bg-signal" style={`left:${percent(draft.start)}%;width:max(${draft.end !== null ? percent(draft.end) - percent(draft.start) : 0}%, 4px)`}></div>
				{/if}
			</div>
			<span class="pointer-events-none absolute top-0 h-full w-0.5 -translate-x-1/2 bg-signal-solid" style={`left:${percent(playheadMs)}%`}>
				<span class="absolute -top-0.5 left-1/2 h-2.5 w-2.5 -translate-x-1/2 rounded-sm bg-signal-solid"></span>
			</span>
		</div>
	</div>

	{#if segments.length > 0}
		<div class="relative mx-3 mt-2 flex h-16 gap-px overflow-hidden rounded border border-line-strong bg-line" data-block-segments>
			{#each segments as segment (segment.blockId)}
				<div class="relative flex min-w-0 items-center gap-2 bg-surface-2 p-1" style={`flex:${Math.max(1, segment.endMs - segment.startMs)} 1 0%`}>
					{#if thumbs[segment.blockId]}<img class="h-full w-9 shrink-0 rounded-sm object-cover" src={thumbs[segment.blockId]} alt="" />{/if}
					<div class="min-w-0 text-sm leading-tight">
						<p class="truncate text-fg">{String(segment.number).padStart(2, '0')} · {segment.title}</p>
						<p class="truncate font-mono tabular-nums text-fg-subtle">{formatDuration(segment.startMs)}–{formatDuration(segment.endMs)}</p>
					</div>
				</div>
			{/each}
			<span class="pointer-events-none absolute inset-y-0 w-0.5 bg-signal-solid" style={`left:${percent(playheadMs)}%`}></span>
		</div>
	{/if}
</div>
