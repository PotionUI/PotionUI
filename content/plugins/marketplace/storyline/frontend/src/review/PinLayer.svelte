<script>
	import Host from './Host.svelte';
	import { boxFromPoints, DRAG_THRESHOLD_PX, fitRect, moveBox, pinRect, pointFromClient, pointPin, resizeBox } from './pin.ts';
	import { ghostSource } from './comments.ts';
	let { pins = [], ghosts = [], showGhosts = true, selectedId = null, armed = null, draft = null, nextNumber = 1, media = null, onSelect, onDraft } = $props();
	const HANDLES = [
		{ id: 'nw', style: 'left:0;top:0', cursor: 'nwse-resize' },
		{ id: 'n', style: 'left:50%;top:0', cursor: 'ns-resize' },
		{ id: 'ne', style: 'left:100%;top:0', cursor: 'nesw-resize' },
		{ id: 'e', style: 'left:100%;top:50%', cursor: 'ew-resize' },
		{ id: 'se', style: 'left:100%;top:100%', cursor: 'nwse-resize' },
		{ id: 's', style: 'left:50%;top:100%', cursor: 'ns-resize' },
		{ id: 'sw', style: 'left:0;top:100%', cursor: 'nesw-resize' },
		{ id: 'w', style: 'left:0;top:50%', cursor: 'ew-resize' }
	];
	let host = $state();
	let width = $state(0);
	let height = $state(0);
	let dragStart = $state(null);
	let dragPixels = $state(null);
	let handleDrag = $state(null);
	let fit = $derived(fitRect({ w: width, h: height }, media, 0));
	let visibleGhosts = $derived(showGhosts ? ghosts.filter((c) => c.pin) : []);
	let visiblePins = $derived(pins.filter((c) => c.pin));
	function toPoint(event) {
		const rect = host.getBoundingClientRect();
		return pointFromClient(event.clientX, event.clientY, fit, { x: rect.left, y: rect.top });
	}
	function press(event) {
		if (!armed || event.button !== 0)
			return;
		event.preventDefault();
		event.currentTarget.setPointerCapture(event.pointerId);
		dragStart = toPoint(event);
		dragPixels = { x: event.clientX, y: event.clientY };
	}
	function move(event) {
		if (!dragStart || armed !== 'box')
			return;
		const origin = dragPixels;
		if (Math.hypot(event.clientX - origin.x, event.clientY - origin.y) < DRAG_THRESHOLD_PX && !draft)
			return;
		onDraft?.(boxFromPoints(dragStart, toPoint(event)));
	}
	function cancelDrag() {
		dragStart = null;
		dragPixels = null;
	}
	function release(event) {
		if (!dragStart)
			return;
		if (armed === 'point')
			onDraft?.(pointPin(toPoint(event)));
		cancelDrag();
	}
	function captureKey(event) {
		if (!armed)
			return;
		const step = event.shiftKey ? 0.05 : 0.01;
		const arrows = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
		const delta = arrows[event.key];
		if (event.key === 'Enter' || event.key === ' ') {
			event.preventDefault();
			if (draft)
				return;
			onDraft?.(armed === 'box' ? boxFromPoints({ x: 0.4, y: 0.4 }, { x: 0.6, y: 0.6 }) : pointPin({ x: 0.5, y: 0.5 }));
			return;
		}
		if (!delta)
			return;
		event.preventDefault();
		event.stopPropagation();
		if (!draft)
			return;
		if (draft.kind === 'point')
			onDraft?.(pointPin({ x: draft.x + delta[0], y: draft.y + delta[1] }));
		else if (event.altKey)
			onDraft?.(moveBox(draft, delta[0], delta[1]));
		else
			onDraft?.(resizeBox(draft, 'se', { x: draft.x + (draft.w ?? 0) + delta[0], y: draft.y + (draft.h ?? 0) + delta[1] }));
	}
	function handleDown(event, handle) {
		event.preventDefault();
		event.stopPropagation();
		event.currentTarget.setPointerCapture(event.pointerId);
		handleDrag = { handle, last: toPoint(event) };
	}
	function handleMove(event) {
		if (!handleDrag || !draft || draft.kind !== 'box')
			return;
		const at = toPoint(event);
		if (handleDrag.handle === 'move') {
			onDraft?.(moveBox(draft, at.x - handleDrag.last.x, at.y - handleDrag.last.y));
			handleDrag = { handle: 'move', last: at };
		}
		else {
			onDraft?.(resizeBox(draft, handleDrag.handle, at));
		}
	}
	function handleUp() {
		handleDrag = null;
	}
	function percent(value) {
		return Math.round((value ?? 0) * 100);
	}
	function preview(text) {
		return text.length > 36 ? `${text.slice(0, 36)}…` : text;
	}
</script>

<div bind:this={host} bind:clientWidth={width} bind:clientHeight={height} class="pointer-events-none absolute inset-0 z-[15]" data-pin-layer>
	{#if armed}
		<button
			type="button"
			class="pointer-events-auto absolute cursor-crosshair touch-none bg-transparent p-0"
			style={`left:${fit.x}px;top:${fit.y}px;width:${fit.w}px;height:${fit.h}px`}
			aria-label={armed === 'box' ? 'Box pin: Enter draws a box, arrow keys resize, Shift for larger steps, Alt to move' : 'Point pin: Enter drops a point, arrow keys move it, Shift for larger steps'}
			data-pin-capture
			onpointerdown={press}
			onpointermove={move}
			onpointerup={release}
			onpointercancel={cancelDrag}
			onkeydown={captureKey}
		></button>
	{/if}

	{#each visibleGhosts as comment (comment.id)}
		{@const rect = pinRect(comment.pin, fit)}
		{@const selected = comment.id === selectedId}
		{#if comment.pin.kind === 'box'}
			<div
				class="absolute rounded-sm border border-dashed {selected ? 'border-signal bg-signal/10' : 'border-white/80'}"
				style={`left:${rect.x}px;top:${rect.y}px;width:${rect.w}px;height:${rect.h}px`}
				data-pin-ghost-box={comment.id}
			></div>
		{/if}
		<span
			class="pointer-events-none absolute whitespace-nowrap font-mono text-sm text-white [text-shadow:0_1px_2px_rgb(0_0_0/0.8)]"
			style={`left:${rect.x}px;top:${Math.max(0, rect.y - 22)}px`}
			data-pin-ghost-label
		>{ghostSource(comment)}</span>
		<button
			type="button"
			class="pointer-events-auto absolute flex h-6 w-6 items-center justify-center rounded border border-dashed font-mono text-sm font-semibold tabular-nums {selected ? 'border-signal text-white' : 'border-white/80 text-white'} bg-black/40 {comment.pin.kind === 'point' ? '-translate-x-1/2 -translate-y-1/2' : ''}"
			style={`left:${rect.x}px;top:${rect.y}px`}
			aria-label={`Comment ${comment.number}, made on an earlier version`}
			aria-pressed={selected}
			data-pin-ghost={comment.id}
			onclick={(event) => {
				event.stopPropagation();
				onSelect?.(comment);
			}}
		>{comment.number}</button>
	{/each}

	{#each visiblePins as comment (comment.id)}
		{@const rect = pinRect(comment.pin, fit)}
		{@const selected = comment.id === selectedId}
		{@const resolved = comment.status === 'resolved'}
		{#if comment.pin.kind === 'box'}
			<div
				class="absolute rounded-sm border {selected ? 'border-signal bg-signal/10' : 'border-white/80'} {resolved ? 'opacity-60' : ''}"
				style={`left:${rect.x}px;top:${rect.y}px;width:${rect.w}px;height:${rect.h}px`}
				data-pin-box={comment.id}
			></div>
		{/if}
		<button
			type="button"
			class="pointer-events-auto absolute flex h-6 w-6 items-center justify-center rounded border font-mono text-sm font-semibold tabular-nums shadow-raised {selected ? 'border-signal bg-signal-solid text-white' : 'border-white/70 bg-black/75 text-white'} {resolved ? 'opacity-70' : ''} {comment.pin.kind === 'point' ? '-translate-x-1/2 -translate-y-1/2' : ''}"
			style={`left:${rect.x}px;top:${rect.y}px`}
			aria-label={`Comment ${comment.number}: ${preview(comment.text)}`}
			aria-pressed={selected}
			data-pin-marker={comment.id}
			onclick={(event) => {
				event.stopPropagation();
				onSelect?.(comment);
			}}
		>
			{#if resolved}<Host name="Icon" props={{ name: 'check', className: 'h-3 w-3', strokeWidth: 3 }} />{:else}{comment.number}{/if}
		</button>
		{#if selected}
			<div
				class="pointer-events-none absolute whitespace-nowrap rounded border border-white/20 bg-black/85 px-1.5 py-0.5 text-sm text-white"
				style={`left:${rect.x + (comment.pin.kind === 'box' ? rect.w + 6 : 18)}px;top:${rect.y + (comment.pin.kind === 'box' ? 0 : -10)}px`}
				data-pin-label
			>
				<span class="font-mono tabular-nums text-signal">{comment.number}</span>
				{preview(comment.text)}
			</div>
		{/if}
	{/each}

	{#if draft}
		{@const rect = pinRect(draft, fit)}
		{#if draft.kind === 'box'}
			<div
				class="pointer-events-auto absolute touch-none border border-dashed border-white bg-white/5"
				style={`left:${rect.x}px;top:${rect.y}px;width:${rect.w}px;height:${rect.h}px;cursor:move`}
				role="presentation"
				data-pin-draft="box"
				onpointerdown={(event) => handleDown(event, 'move')}
				onpointermove={handleMove}
				onpointerup={handleUp}
				onpointercancel={handleUp}
			>
				{#each HANDLES as handle (handle.id)}
					<span
						class="absolute h-2 w-2 -translate-x-1/2 -translate-y-1/2 touch-none rounded-[1px] border border-black/60 bg-white"
						style={`${handle.style};cursor:${handle.cursor}`}
						role="presentation"
						data-pin-handle={handle.id}
						onpointerdown={(event) => handleDown(event, handle.id)}
						onpointermove={handleMove}
						onpointerup={handleUp}
						onpointercancel={handleUp}
					></span>
				{/each}
				<span class="pointer-events-none absolute left-0 top-full mt-1 whitespace-nowrap font-mono text-sm tabular-nums text-white [text-shadow:0_1px_2px_rgb(0_0_0/0.8)]" data-pin-size>
					{percent(draft.w)} × {percent(draft.h)} %
				</span>
			</div>
		{/if}
		<span
			class="pointer-events-none absolute flex h-6 w-6 items-center justify-center rounded border border-dashed border-white bg-black/75 font-mono text-sm font-semibold tabular-nums text-white {draft.kind === 'point' ? '-translate-x-1/2 -translate-y-1/2' : ''}"
			style={`left:${rect.x}px;top:${rect.y}px`}
			data-pin-draft-marker
		>{nextNumber}</span>
	{/if}
</div>
