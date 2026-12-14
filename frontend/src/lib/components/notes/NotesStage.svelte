<script lang="ts">
	import { stageNotes, visibleStageNotes, type NotesSession, type NotesSessionState, type PinMode } from '$lib/notes/session';
	import type { Size } from '$lib/notes/pin';
	import type { NotePin } from '$lib/types/notes';
	import PinLayer from './PinLayer.svelte';

	let {
		session,
		s,
		media,
		el,
		toolbarClass = 'right-4'
	}: {
		session: NotesSession;
		s: NotesSessionState;
		media: Size | null;
		el?: HTMLImageElement | HTMLVideoElement | undefined;
		toolbarClass?: string;
	} = $props();

	let isVideo = $derived(s.mediaType === 'video');
	let nextNumber = $derived(stageNotes(s).reduce((max, note) => Math.max(max, note.number), 0) + 1);

	let natural = $state<Size | null>(null);

	function readNatural() {
		if (!el) {
			natural = null;
			return;
		}
		const w = el instanceof HTMLVideoElement ? el.videoWidth : el.naturalWidth;
		const h = el instanceof HTMLVideoElement ? el.videoHeight : el.naturalHeight;
		natural = w > 0 && h > 0 ? { w, h } : null;
	}

	$effect(() => {
		const node = el;
		if (!node || media) return;
		readNatural();
		const events = node instanceof HTMLVideoElement ? ['loadedmetadata', 'resize'] : ['load'];
		for (const name of events) node.addEventListener(name, readNatural);
		return () => {
			for (const name of events) node.removeEventListener(name, readNatural);
		};
	});

	function setPin(pin: NotePin | null) {
		session.updateComposer({ pin });
	}

	function setMode(mode: PinMode) {
		const composer = s.composer;
		if (!composer) return;
		const keep = composer.pin && composer.pin.kind === mode ? composer.pin : null;
		session.updateComposer({ mode, pin: keep });
	}
</script>

<PinLayer
	notes={visibleStageNotes(s)}
	selectedId={s.selectedId}
	composer={s.composer}
	{nextNumber}
	media={media ?? natural}
	showPins={s.showPins}
	{isVideo}
	playheadMs={s.playheadMs}
	onSelect={(note) => session.selectNote(note)}
	onPin={setPin}
	onMode={setMode}
	onTogglePins={() => session.togglePins()}
	{toolbarClass}
/>
