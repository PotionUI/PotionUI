<script lang="ts">
	import { onDestroy, untrack } from 'svelte';
	import { stageNotes, type NotesSession, type NotesSessionState } from '$lib/notes/session';
	import { pointTime, snapMs } from '$lib/notes/time';
	import type { NoteTime } from '$lib/types/notes';
	import VideoTimeline from './VideoTimeline.svelte';

	let {
		session,
		s,
		video,
		fps = null
	}: {
		session: NotesSession;
		s: NotesSessionState;
		video: HTMLVideoElement | undefined;
		fps?: number | null;
	} = $props();

	let playing = $state(false);
	let dragRange = $state<NoteTime | null>(null);
	let frame = 0;

	let notes = $derived(stageNotes(s));
	let selected = $derived(notes.find((note) => note.id === s.selectedId) ?? null);
	let activeRange = $derived(dragRange ?? (s.composer ? s.composer.time : selected?.time ?? null));

	function publishDuration() {
		if (!video || !Number.isFinite(video.duration)) return;
		session.setMedia('video', snapMs(video.duration * 1000), fps);
		session.setPlayhead(snapMs(video.currentTime * 1000));
	}

	function tick() {
		if (!video) return;
		const ms = snapMs(video.currentTime * 1000);
		if (ms !== session.snapshot().playheadMs) session.setPlayhead(ms);
		const state = session.snapshot();
		const range = state.composer ? state.composer.time : notes.find((n) => n.id === state.selectedId)?.time;
		if (state.loopRange && range && range.end_ms > range.start_ms && video.currentTime * 1000 >= range.end_ms) {
			video.currentTime = range.start_ms / 1000;
		}
	}

	function loop() {
		tick();
		frame = playing ? requestAnimationFrame(loop) : 0;
	}

	function onPlay() {
		playing = true;
		if (!frame) frame = requestAnimationFrame(loop);
	}

	function onPause() {
		playing = false;
		tick();
	}

	$effect(() => {
		const el = video;
		if (!el) return;
		untrack(() => {
			publishDuration();
			playing = !el.paused;
			if (playing && !frame) frame = requestAnimationFrame(loop);
		});
		const events: [string, () => void][] = [
			['loadedmetadata', publishDuration],
			['durationchange', publishDuration],
			['play', onPlay],
			['pause', onPause],
			['seeked', tick],
			['timeupdate', tick],
			['ended', onPause]
		];
		for (const [name, handler] of events) el.addEventListener(name, handler);
		session.hooks.seek = (ms) => {
			el.currentTime = ms / 1000;
			session.setPlayhead(ms);
		};
		return () => {
			for (const [name, handler] of events) el.removeEventListener(name, handler);
			session.hooks.seek = undefined;
		};
	});

	$effect(() => {
		if (video && s.durationMs === 0) untrack(publishDuration);
	});

	onDestroy(() => {
		if (frame) cancelAnimationFrame(frame);
	});

	function seek(ms: number) {
		if (!video) return;
		video.currentTime = ms / 1000;
		session.setPlayhead(ms);
	}

	function togglePlay() {
		if (!video) return;
		if (video.paused) void video.play();
		else video.pause();
	}

	function rangeChange(time: NoteTime, commit: boolean) {
		if (s.composer) {
			session.updateComposer({ time });
			return;
		}
		if (!selected) return;
		if (!commit) {
			dragRange = time;
			return;
		}
		dragRange = time;
		void session.patchNote(selected.id, { time }).finally(() => (dragRange = null));
	}

	function newRange(time: NoteTime) {
		if (s.composer) session.updateComposer({ time });
		else session.startComposer({ time });
	}

	function addAtPlayhead() {
		const time = pointTime(s.playheadMs, s.durationMs);
		if (s.composer) session.updateComposer({ time });
		else session.startComposer({ time });
	}
</script>

{#if s.durationMs > 0}
	<VideoTimeline
		durationMs={s.durationMs}
		playheadMs={s.playheadMs}
		{playing}
		{notes}
		selectedId={s.selectedId}
		{activeRange}
		fps={fps ?? s.fps}
		loopRange={s.loopRange}
		onSeek={seek}
		onTogglePlay={togglePlay}
		onSelect={(note) => session.selectNote(note)}
		onRangeChange={rangeChange}
		onNewRange={newRange}
		onToggleLoop={() => session.toggleLoop()}
		onAddAtPlayhead={addAtPlayhead}
	/>
{/if}
