<script lang="ts">
	import { Button, IconButton } from '$lib/components/ui';
	import Tooltip from '$lib/components/Tooltip.svelte';
	import {
		clampMs,
		formatClock,
		formatSeconds,
		fpsLabel,
		isRange,
		makeTime,
		msFromPointer,
		ratioOf,
		rulerTicks,
		stepMs
	} from '$lib/notes/time';
	import { markerLabel } from '$lib/notes/model';
	import type { Note, NoteTime } from '$lib/types/notes';

	let {
		durationMs,
		playheadMs,
		playing,
		notes,
		selectedId,
		activeRange,
		fps,
		loopRange,
		onSeek,
		onTogglePlay,
		onSelect,
		onRangeChange,
		onNewRange,
		onToggleLoop,
		onAddAtPlayhead
	}: {
		durationMs: number;
		playheadMs: number;
		playing: boolean;
		notes: Note[];
		selectedId: string | null;
		activeRange: NoteTime | null;
		fps: number | null;
		loopRange: boolean;
		onSeek: (ms: number) => void;
		onTogglePlay: () => void;
		onSelect: (note: Note) => void;
		onRangeChange: (time: NoteTime, commit: boolean) => void;
		onNewRange: (time: NoteTime) => void;
		onToggleLoop: () => void;
		onAddAtPlayhead: () => void;
	} = $props();

	let track = $state<HTMLDivElement>();
	let lane = $state<HTMLDivElement>();
	let scrubbing = $state(false);
	let laneDrag = $state<{ from: number; to: number } | null>(null);
	let edge = $state<'start' | 'end' | null>(null);

	let ticks = $derived(rulerTicks(durationMs));
	let timed = $derived(notes.filter((note) => note.time));
	let pct = (ms: number) => `${ratioOf(ms, durationMs) * 100}%`;

	function msAt(event: PointerEvent, el: HTMLElement | undefined): number {
		const rect = (el ?? track)!.getBoundingClientRect();
		return msFromPointer(event.clientX, rect.left, rect.width, durationMs);
	}

	function trackDown(event: PointerEvent) {
		if (event.button !== 0) return;
		(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
		scrubbing = true;
		onSeek(msAt(event, track));
	}

	function trackMove(event: PointerEvent) {
		if (scrubbing) onSeek(msAt(event, track));
	}

	function trackUp() {
		scrubbing = false;
	}

	function trackKey(event: KeyboardEvent) {
		if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
		event.preventDefault();
		event.stopPropagation();
		const direction = event.key === 'ArrowLeft' ? -1 : 1;
		onSeek(event.shiftKey ? clampMs(playheadMs + direction * 1000, durationMs) : stepMs(playheadMs, direction, durationMs));
	}

	function laneDown(event: PointerEvent) {
		if (event.button !== 0 || (event.target as HTMLElement).closest('[data-timeline-marker]')) return;
		(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
		const at = msAt(event, lane);
		laneDrag = { from: at, to: at };
	}

	function laneMove(event: PointerEvent) {
		if (!laneDrag) return;
		laneDrag = { ...laneDrag, to: msAt(event, lane) };
	}

	function laneUp(event: PointerEvent) {
		if (!laneDrag) return;
		const drag = { ...laneDrag, to: msAt(event, lane) };
		laneDrag = null;
		if (Math.abs(drag.to - drag.from) >= 100) onNewRange(makeTime(drag.from, drag.to, durationMs));
		else onSeek(drag.from);
	}

	function edgeDown(event: PointerEvent, which: 'start' | 'end') {
		event.stopPropagation();
		event.preventDefault();
		(event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
		edge = which;
	}

	function edgeMove(event: PointerEvent) {
		if (!edge || !activeRange) return;
		const at = msAt(event, track);
		const next = edge === 'start' ? makeTime(at, activeRange.end_ms, durationMs) : makeTime(activeRange.start_ms, at, durationMs);
		onRangeChange(next, false);
	}

	function edgeUp() {
		if (!edge || !activeRange) return;
		edge = null;
		onRangeChange(activeRange, true);
	}

	let band = $derived(laneDrag ? makeTime(laneDrag.from, laneDrag.to, durationMs) : null);
</script>

<div class="border-t border-line bg-surface-1 px-4 pb-3 pt-2" data-video-timeline>
	<div class="relative h-5 select-none" aria-hidden="true">
		{#each ticks as tick (tick.ms)}
			<span
				class="absolute top-0 font-mono text-sm tabular-nums text-fg-subtle {tick.ms === 0 ? '' : tick.ms >= durationMs ? '-translate-x-full' : '-translate-x-1/2'}"
				style={`left:${pct(tick.ms)}`}
			>
				{tick.label}
			</span>
		{/each}
	</div>

	<div
		bind:this={lane}
		class="relative h-6 touch-none"
		role="presentation"
		data-timeline-lane
		onpointerdown={laneDown}
		onpointermove={laneMove}
		onpointerup={laneUp}
		onpointercancel={laneUp}
	>
		{#each timed as note (note.id)}
			{@const selected = note.id === selectedId}
			{@const range = isRange(note.time)}
			<button
				type="button"
				class="absolute top-0.5 flex h-5 items-center rounded-[3px] border font-mono text-sm font-semibold tabular-nums {selected
					? 'border-signal bg-signal-solid text-white'
					: note.status === 'resolved'
						? 'border-line bg-surface-3 text-fg-subtle'
						: 'border-signal/50 bg-signal/15 text-signal'} {range ? 'px-1.5' : '-translate-x-1/2 justify-center px-0'}"
				style={range
					? `left:${pct(note.time!.start_ms)};width:max(${ratioOf(note.time!.end_ms - note.time!.start_ms, durationMs) * 100}%,20px)`
					: `left:${pct(note.time!.start_ms)};width:20px`}
				aria-label={markerLabel(note)}
				aria-pressed={selected}
				data-timeline-marker={note.id}
				onclick={() => onSelect(note)}
			>
				{note.number}
			</button>
		{/each}
		{#if band}
			<div
				class="pointer-events-none absolute top-0.5 h-5 rounded-[3px] border border-dashed border-signal bg-signal/20"
				style={`left:${pct(band.start_ms)};width:${ratioOf(band.end_ms - band.start_ms, durationMs) * 100}%`}
			></div>
		{/if}
	</div>

	<div
		bind:this={track}
		class="relative mt-1 h-3 cursor-pointer touch-none"
		role="slider"
		tabindex="0"
		aria-label="Playhead"
		aria-valuemin={0}
		aria-valuemax={Math.round(durationMs / 100) / 10}
		aria-valuenow={Math.round(playheadMs / 100) / 10}
		aria-valuetext={formatClock(playheadMs, durationMs)}
		data-timeline-track
		onpointerdown={trackDown}
		onpointermove={trackMove}
		onpointerup={trackUp}
		onpointercancel={trackUp}
		onkeydown={trackKey}
	>
		<div class="absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2 rounded-sm bg-surface-3"></div>
		<div class="absolute left-0 top-1/2 h-1.5 -translate-y-1/2 rounded-sm bg-fg" style={`width:${pct(playheadMs)}`}></div>
		{#if activeRange && isRange(activeRange)}
			<div
				class="absolute top-1/2 h-1.5 -translate-y-1/2 bg-signal/70"
				style={`left:${pct(activeRange.start_ms)};width:${ratioOf(activeRange.end_ms - activeRange.start_ms, durationMs) * 100}%`}
				data-timeline-range
			></div>
			{#each ['start', 'end'] as const as which (which)}
				<span
					class="absolute top-1/2 h-4 w-2.5 -translate-x-1/2 -translate-y-1/2 cursor-ew-resize touch-none rounded-[2px] border border-signal bg-signal"
					style={`left:${pct(which === 'start' ? activeRange.start_ms : activeRange.end_ms)}`}
					role="presentation"
					data-timeline-handle={which}
					onpointerdown={(event) => edgeDown(event, which)}
					onpointermove={edgeMove}
					onpointerup={edgeUp}
					onpointercancel={edgeUp}
				></span>
			{/each}
		{/if}
		<span class="pointer-events-none absolute top-1/2 h-4 w-3 -translate-x-1/2 -translate-y-1/2 rounded-[2px] bg-fg shadow-raised" style={`left:${pct(playheadMs)}`} data-timeline-playhead></span>
	</div>

	<div class="mt-2 flex items-center gap-2">
		<IconButton icon={playing ? 'pause' : 'play'} label={playing ? 'Pause' : 'Play'} size="sm" onclick={onTogglePlay} />
		<span class="font-mono text-base tabular-nums text-fg" data-timeline-clock>{formatClock(playheadMs, durationMs)}</span>
		<span class="font-mono text-sm tabular-nums text-fg-subtle max-sm:hidden">{fpsLabel(fps)}</span>
		<span class="ml-auto flex items-center gap-1.5">
			<Tooltip text={loopRange ? 'Looping the selected range' : 'Loop the selected range'} position="top">
				<IconButton icon="refresh" label="Loop range" size="sm" variant="secondary" active={loopRange} ariaPressed={loopRange} onclick={onToggleLoop} />
			</Tooltip>
			<Button size="sm" icon="chat" onclick={onAddAtPlayhead} attrs={{ 'data-note-at-playhead': true }}>
				Note at <span class="font-mono tabular-nums">{formatSeconds(playheadMs)}</span>
			</Button>
		</span>
	</div>
</div>
