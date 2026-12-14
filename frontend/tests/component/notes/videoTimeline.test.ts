import { describe, it, expect, vi } from 'vitest';
import { mountComponent } from '../helpers/mount';
import VideoTimeline from '$lib/components/notes/VideoTimeline.svelte';

function note(id: string, number: number, time: { start_ms: number; end_ms: number }, status = 'open') {
	return {
		id,
		number,
		target: { kind: 'output', output_id: 'o1', generation_id: 'g1', output_index: 0 },
		status,
		resolved_by: null,
		resolved_by_label: null,
		resolved_at: null,
		text: 't',
		tags: [],
		pin: null,
		time,
		origin: 'ui',
		origin_label: null,
		message_count: 0,
		unread_count: 0,
		has_unread_reply: false,
		linked_generation_ids: [],
		last_activity_at: '',
		created_at: '',
		updated_at: ''
	};
}

function props(over: Record<string, unknown> = {}) {
	return {
		durationMs: 5000,
		playheadMs: 2600,
		playing: false,
		notes: [note('a', 1, { start_ms: 900, end_ms: 900 }), note('b', 2, { start_ms: 2400, end_ms: 3100 })],
		selectedId: null,
		activeRange: null,
		fps: 24,
		loopRange: false,
		onSeek: vi.fn(),
		onTogglePlay: vi.fn(),
		onSelect: vi.fn(),
		onRangeChange: vi.fn(),
		onNewRange: vi.fn(),
		onToggleLoop: vi.fn(),
		onAddAtPlayhead: vi.fn(),
		...over
	};
}

describe('VideoTimeline', () => {
	it('shows the seconds ruler, the clock and the snapping hint, never frames', () => {
		const { target } = mountComponent(VideoTimeline, props());
		const text = target.textContent ?? '';
		for (const label of ['0s', '1s', '2s', '3s', '4s', '5s']) expect(text).toContain(label);
		expect(target.querySelector('[data-timeline-clock]')?.textContent).toBe('2.6s / 5.0s');
		expect(text).toContain('snaps to 24 fps · 0.1s');
		expect(text).not.toMatch(/frame \d/i);
	});

	it('draws a marker per timed note and selects on click', () => {
		const p = props();
		const { target } = mountComponent(VideoTimeline, p);
		const markers = target.querySelectorAll('[data-timeline-marker]');
		expect(markers).toHaveLength(2);
		(markers[1] as HTMLButtonElement).click();
		expect(p.onSelect).toHaveBeenCalledWith(p.notes[1]);
	});

	it('labels the add button with the playhead second', () => {
		const p = props({ playheadMs: 2640 });
		const { target } = mountComponent(VideoTimeline, p);
		const add = target.querySelector('[data-note-at-playhead]') as HTMLButtonElement;
		expect(add.textContent?.replace(/\s+/g, ' ').trim()).toBe('Note at 2.6s');
		add.click();
		expect(p.onAddAtPlayhead).toHaveBeenCalled();
	});

	it('steps the playhead by 0.1s with the arrow keys and 1s with shift', () => {
		const p = props();
		const { target } = mountComponent(VideoTimeline, p);
		const track = target.querySelector('[data-timeline-track]') as HTMLElement;
		track.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
		expect(p.onSeek).toHaveBeenLastCalledWith(2700);
		track.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }));
		expect(p.onSeek).toHaveBeenLastCalledWith(2500);
		track.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', shiftKey: true, bubbles: true }));
		expect(p.onSeek).toHaveBeenLastCalledWith(3600);
	});

	it('exposes the playhead as an accessible slider', () => {
		const { target } = mountComponent(VideoTimeline, props());
		const track = target.querySelector('[data-timeline-track]')!;
		expect(track.getAttribute('role')).toBe('slider');
		expect(track.getAttribute('aria-valuenow')).toBe('2.6');
		expect(track.getAttribute('aria-valuemax')).toBe('5');
	});

	it('shows range handles only for an active range', () => {
		const none = mountComponent(VideoTimeline, props());
		expect(none.target.querySelectorAll('[data-timeline-handle]')).toHaveLength(0);
		none.destroy();
		const some = mountComponent(VideoTimeline, props({ activeRange: { start_ms: 2400, end_ms: 3100 } }));
		expect(some.target.querySelectorAll('[data-timeline-handle]')).toHaveLength(2);
		expect(some.target.querySelector('[data-timeline-range]')).toBeTruthy();
	});

	it('toggles play and loop', () => {
		const p = props({ loopRange: true });
		const { target } = mountComponent(VideoTimeline, p);
		(target.querySelector('[aria-label="Play"]') as HTMLButtonElement).click();
		(target.querySelector('[aria-label="Loop range"]') as HTMLButtonElement).click();
		expect(p.onTogglePlay).toHaveBeenCalled();
		expect(p.onToggleLoop).toHaveBeenCalled();
		expect(target.querySelector('[aria-label="Loop range"]')?.getAttribute('aria-pressed')).toBe('true');
	});

	it('dims resolved markers without losing the number', () => {
		const p = props({ notes: [note('r', 4, { start_ms: 1200, end_ms: 1200 }, 'resolved')] });
		const { target } = mountComponent(VideoTimeline, p);
		expect(target.querySelector('[data-timeline-marker="r"]')?.textContent?.trim()).toBe('4');
	});
});
