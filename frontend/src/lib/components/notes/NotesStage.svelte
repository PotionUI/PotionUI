<script lang="ts">
	import { stageNotes, visibleStageNotes, type NotesSession, type NotesSessionState, type PinMode } from '$lib/notes/session';
	import type { Size } from '$lib/notes/pin';
	import type { NotePin } from '$lib/types/notes';
	import PinLayer from './PinLayer.svelte';

	let {
		session,
		s,
		media,
		toolbarClass = 'right-4'
	}: {
		session: NotesSession;
		s: NotesSessionState;
		media: Size | null;
		toolbarClass?: string;
	} = $props();

	let isVideo = $derived(s.mediaType === 'video');
	let nextNumber = $derived(stageNotes(s).reduce((max, note) => Math.max(max, note.number), 0) + 1);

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
	{media}
	showPins={s.showPins}
	{isVideo}
	playheadMs={s.playheadMs}
	onSelect={(note) => session.selectNote(note)}
	onPin={setPin}
	onMode={setMode}
	onTogglePins={() => session.togglePins()}
	{toolbarClass}
/>
