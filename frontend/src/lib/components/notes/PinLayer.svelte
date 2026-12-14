<script lang="ts">
	import Icon from '$lib/components/Icon.svelte';
	import { IconButton } from '$lib/components/ui';
	import Tooltip from '$lib/components/Tooltip.svelte';
	import {
		boxFromPoints,
		DRAG_THRESHOLD_PX,
		fitRect,
		moveBox,
		pinRect,
		pointFromClient,
		pointPin,
		resizeBox,
		type BoxHandle,
		type Point,
		type Size
	} from '$lib/notes/pin';
	import { containsPlayhead, formatRange } from '$lib/notes/time';
	import { markerLabel } from '$lib/notes/model';
	import type { Composer, PinMode } from '$lib/notes/session';
	import type { Note, NotePin } from '$lib/types/notes';

	let {
		notes,
		selectedId,
		composer,
		nextNumber,
		media,
		showPins,
		isVideo = false,
		playheadMs = 0,
		onSelect,
		onPin,
		onMode,
		onTogglePins,
		toolbarClass = 'right-4'
	}: {
		notes: Note[];
		selectedId: string | null;
		composer: Composer | null;
		nextNumber: number;
		media: Size | null;
		showPins: boolean;
		isVideo?: boolean;
		playheadMs?: number;
		onSelect: (note: Note) => void;
		onPin: (pin: NotePin | null) => void;
		onMode: (mode: PinMode) => void;
		onTogglePins: () => void;
		toolbarClass?: string;
	} = $props();

	const HANDLES: { id: BoxHandle; style: string; cursor: string }[] = [
		{ id: 'nw', style: 'left:0;top:0', cursor: 'nwse-resize' },
		{ id: 'n', style: 'left:50%;top:0', cursor: 'ns-resize' },
		{ id: 'ne', style: 'left:100%;top:0', cursor: 'nesw-resize' },
		{ id: 'e', style: 'left:100%;top:50%', cursor: 'ew-resize' },
		{ id: 'se', style: 'left:100%;top:100%', cursor: 'nwse-resize' },
		{ id: 's', style: 'left:50%;top:100%', cursor: 'ns-resize' },
		{ id: 'sw', style: 'left:0;top:100%', cursor: 'nesw-resize' },
		{ id: 'w', style: 'left:0;top:50%', cursor: 'ew-resize' }
	];

	let host = $state<HTMLDivElement>();
	let width = $state(0);
	let height = $state(0);
	let wide = $state(true);
	let dragStart = $state<Point | null>(null);
	let dragPixels = $state<Point | null>(null);

	$effect(() => {
		if (typeof window === 'undefined' || !window.matchMedia) return;
		const query = window.matchMedia('(min-width: 768px)');
		wide = query.matches;
		const listener = (event: MediaQueryListEvent) => (wide = event.matches);
		query.addEventListener('change', listener);
		return () => query.removeEventListener('change', listener);
	});

	let fit = $derived(fitRect({ w: width, h: height }, media, wide ? 24 : 12));
	let arming = $derived(!!composer && composer.mode !== 'none');
	let visible = $derived(
		showPins ? notes.filter((note) => note.pin && (!isVideo || containsPlayhead(note.time, playheadMs))) : []
	);
	let draft = $derived(composer && composer.mode !== 'none' ? composer.pin : null);

	function toPoint(event: PointerEvent): Point {
		const rect = host!.getBoundingClientRect();
		return pointFromClient(event.clientX, event.clientY, fit, { x: rect.left, y: rect.top });
	}

	function press(event: PointerEvent) {
		if (!arming || event.button !== 0) return;
		event.preventDefault();
		(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
		dragStart = toPoint(event);
		dragPixels = { x: event.clientX, y: event.clientY };
	}

	function move(event: PointerEvent) {
		if (!dragStart || composer?.mode !== 'box') return;
		const origin = dragPixels!;
		if (Math.hypot(event.clientX - origin.x, event.clientY - origin.y) < DRAG_THRESHOLD_PX && !composer.pin) return;
		onPin(boxFromPoints(dragStart, toPoint(event)));
	}

	function cancelDrag() {
		dragStart = null;
		dragPixels = null;
	}

	function release(event: PointerEvent) {
		if (!dragStart) return;
		if (composer?.mode === 'point') onPin(pointPin(toPoint(event)));
		dragStart = null;
		dragPixels = null;
	}

	function captureKey(event: KeyboardEvent) {
		if (!composer) return;
		const step = event.shiftKey ? 0.05 : 0.01;
		const arrows: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
		const move = arrows[event.key];
		if (event.key === 'Enter' || event.key === ' ') {
			event.preventDefault();
			if (composer.pin) return;
			onPin(composer.mode === 'box' ? boxFromPoints({ x: 0.4, y: 0.4 }, { x: 0.6, y: 0.6 }) : pointPin({ x: 0.5, y: 0.5 }));
			return;
		}
		if (!move) return;
		event.preventDefault();
		event.stopPropagation();
		const pin = composer.pin;
		if (!pin) return;
		if (pin.kind === 'point') {
			onPin(pointPin({ x: pin.x + move[0], y: pin.y + move[1] }));
		} else if (event.altKey) {
			onPin(moveBox(pin, move[0], move[1]));
		} else {
			onPin(resizeBox(pin, 'se', { x: pin.x + (pin.w ?? 0) + move[0], y: pin.y + (pin.h ?? 0) + move[1] }));
		}
	}

	let handleDrag = $state<{ handle: BoxHandle | 'move'; last: Point } | null>(null);

	function handleDown(event: PointerEvent, handle: BoxHandle | 'move') {
		event.preventDefault();
		event.stopPropagation();
		(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
		handleDrag = { handle, last: toPoint(event) };
	}

	function handleMove(event: PointerEvent) {
		if (!handleDrag || !draft || draft.kind !== 'box') return;
		const at = toPoint(event);
		if (handleDrag.handle === 'move') {
			onPin(moveBox(draft, at.x - handleDrag.last.x, at.y - handleDrag.last.y));
			handleDrag = { handle: 'move', last: at };
		} else {
			onPin(resizeBox(draft, handleDrag.handle, at));
		}
	}

	function handleUp() {
		handleDrag = null;
	}

	function percent(value: number | undefined): number {
		return Math.round((value ?? 0) * 100);
	}

	const MODES: { id: PinMode; icon: string; label: string }[] = [
		{ id: 'point', icon: 'pin', label: 'Point' },
		{ id: 'box', icon: 'expand', label: 'Box' },
		{ id: 'none', icon: 'ban', label: 'No pin' }
	];
</script>

<div bind:this={host} bind:clientWidth={width} bind:clientHeight={height} class="pointer-events-none absolute inset-0 z-[15]" data-pin-layer>
	{#if arming}
		<button
			type="button"
			class="pointer-events-auto absolute cursor-crosshair touch-none bg-transparent p-0"
			style={`left:${fit.x}px;top:${fit.y}px;width:${fit.w}px;height:${fit.h}px`}
			aria-label={composer?.mode === 'box' ? 'Box pin: Enter draws a box, arrow keys resize, Shift for larger steps, Alt to move' : 'Point pin: Enter drops a point, arrow keys move it, Shift for larger steps'}
			data-pin-capture
			onpointerdown={press}
			onpointermove={move}
			onpointerup={release}
			onpointercancel={cancelDrag}
			onkeydown={captureKey}
		></button>
	{/if}

	{#each visible as note (note.id)}
		{@const rect = pinRect(note.pin!, fit)}
		{@const selected = note.id === selectedId}
		{@const resolved = note.status === 'resolved'}
		{#if note.pin!.kind === 'box'}
			<div
				class="absolute rounded-sm border {selected ? 'border-signal bg-signal/10' : 'border-white/80'} {resolved ? 'opacity-60' : ''}"
				style={`left:${rect.x}px;top:${rect.y}px;width:${rect.w}px;height:${rect.h}px`}
				data-pin-box={note.id}
			></div>
		{/if}
		<button
			type="button"
			class="pointer-events-auto absolute flex h-6 w-6 items-center justify-center rounded border font-mono text-sm font-semibold tabular-nums shadow-raised {selected
				? 'border-signal bg-signal-solid text-white'
				: 'border-white/70 bg-black/75 text-white'} {resolved ? 'opacity-70' : ''} {note.pin!.kind === 'point' ? '-translate-x-1/2 -translate-y-1/2' : ''}"
			style={`left:${rect.x}px;top:${rect.y}px`}
			aria-label={markerLabel(note)}
			aria-pressed={selected}
			data-pin-marker={note.id}
			onclick={(event) => {
				event.stopPropagation();
				onSelect(note);
			}}
		>
			{#if resolved}<Icon name="check" className="h-3 w-3" strokeWidth={3} />{:else}{note.number}{/if}
		</button>
		{#if selected && isVideo && note.time}
			<div
				class="pointer-events-none absolute whitespace-nowrap rounded border border-white/20 bg-black/85 px-1.5 py-0.5 text-sm text-white"
				style={`left:${rect.x + (note.pin!.kind === 'box' ? rect.w + 6 : 18)}px;top:${rect.y + (note.pin!.kind === 'box' ? 0 : -10)}px`}
				data-pin-label
			>
				<span class="font-mono tabular-nums text-signal">{formatRange(note.time)}</span>
				{note.text.length > 28 ? `${note.text.slice(0, 28)}…` : note.text}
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
		{:else}
			<span
				class="pointer-events-none absolute flex h-6 w-6 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded border border-signal bg-signal-solid font-mono text-sm font-semibold tabular-nums text-white"
				style={`left:${rect.x}px;top:${rect.y}px`}
				data-pin-draft="point"
			>
				{nextNumber}
			</span>
		{/if}
	{/if}

	<div class="pointer-events-auto absolute top-4 z-20 {toolbarClass}" data-pin-toolbar>
		{#if composer}
			<div class="inline-flex items-center gap-0.5 rounded border border-line bg-scrim/70 p-0.5 backdrop-blur-sm" role="group" aria-label="Pin type">
				{#each MODES as mode (mode.id)}
					<Tooltip text={mode.label} position="bottom">
						<IconButton
							icon={mode.icon}
							label={mode.label}
							size="sm"
							variant="overlay"
							active={composer.mode === mode.id}
							ariaPressed={composer.mode === mode.id}
							onclick={() => onMode(mode.id)}
						/>
					</Tooltip>
				{/each}
			</div>
		{:else}
			<Tooltip text={showPins ? 'Hide pins' : 'Show pins'} position="bottom">
				<IconButton
					icon={showPins ? 'eyes' : 'eye-off'}
					label={showPins ? 'Hide pins' : 'Show pins'}
					size="sm"
					variant="overlay"
					ariaPressed={showPins}
					onclick={onTogglePins}
				/>
			</Tooltip>
		{/if}
	</div>

	{#if arming}
		<div
			class="pointer-events-none absolute bottom-4 left-1/2 z-20 -translate-x-1/2 max-sm:hidden"
			data-pin-hint
		>
			<span class="inline-flex items-center gap-2 whitespace-nowrap rounded bg-scrim/70 px-2.5 py-1 text-sm text-scrim-on backdrop-blur-sm">
				{composer?.mode === 'box' ? 'Drag to draw · drag corners to adjust' : 'Click to drop a point'}
				<kbd class="rounded-sm border border-line-hover bg-surface-3 px-1.5 font-mono text-sm text-fg-muted">Esc</kbd>
				cancel
			</span>
		</div>
	{/if}
</div>
