// @vitest-environment jsdom
import { describe, it, expect, afterEach } from 'vitest';
import { flushSync } from 'svelte';
import { mountComponent } from '../helpers/mount';
import NotesTimeline from '$lib/components/notes/NotesTimeline.svelte';
import { NotesSession } from '$lib/notes/session';

function pausedVideo(currentTime: number, duration: number) {
	const el = document.createElement('video');
	Object.defineProperty(el, 'duration', { value: duration, configurable: true });
	Object.defineProperty(el, 'currentTime', { value: currentTime, writable: true, configurable: true });
	Object.defineProperty(el, 'paused', { value: true, configurable: true });
	return el;
}

function mountTimeline(session: NotesSession, video: HTMLVideoElement) {
	const handle = mountComponent(NotesTimeline, { session, s: session.snapshot(), video, fps: 24 });
	const unsubscribe = session.state.subscribe((s) => handle.rerender({ s }));
	return () => {
		unsubscribe();
		handle.destroy();
	};
}

describe('NotesTimeline playhead sync', () => {
	let cleanup: (() => void) | null = null;
	afterEach(() => {
		cleanup?.();
		cleanup = null;
	});

	it('adopts the paused video time on mount and seeds the composer with it', () => {
		const session = new NotesSession({ kind: 'library_item', libraryItemId: 'u1' });
		cleanup = mountTimeline(session, pausedVideo(4, 10));
		flushSync();
		expect(session.snapshot().durationMs).toBe(10000);
		expect(session.snapshot().playheadMs).toBe(4000);
		session.startComposer();
		expect(session.snapshot().composer?.time).toEqual({ start_ms: 4000, end_ms: 4000 });
	});

	it('adopts the video time again after the session resets playhead and duration', () => {
		const session = new NotesSession({ kind: 'library_item', libraryItemId: 'u1' });
		cleanup = mountTimeline(session, pausedVideo(4, 10));
		flushSync();
		session.setMediaType('image');
		session.setMediaType('video');
		flushSync();
		expect(session.snapshot().playheadMs).toBe(4000);
		expect(session.snapshot().durationMs).toBe(10000);
	});
});
