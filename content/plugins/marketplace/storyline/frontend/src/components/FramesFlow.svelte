<script>
	import { untrack } from 'svelte';
	import AddFramesDialog from './AddFramesDialog.svelte';
	import * as api from '../api.ts';
	import { refresh } from '../store.svelte.ts';
	import { flow } from '../ui.svelte.ts';
	import { mountPicker, toast } from '../host.ts';
	import { blockNumber, sourceOf, thumbOf } from '../board.ts';

	let { storyline } = $props();

	let dialog = $state(null);

	$effect(() => {
		const id = flow.framesFor;
		if (!id) return;
		untrack(() => {
			flow.framesFor = null;
			const block = storyline.blocks.find((b) => b.id === id);
			if (!block) return;
			const stop = mountPicker({
				title: `Add frames to ${blockNumber(block, storyline.blocks)} · ${block.title}`,
				mediaTypes: ['image'],
				mediaType: 'image',
				selectableMediaTypes: ['image'],
				multiple: true,
				confirmLabel: 'Continue',
				onConfirm: (_keys, items) => {
					const picked = items.map((item) => ({ source: sourceOf(item), thumb: thumbOf(item) })).filter((p) => p.source);
					stop();
					if (picked.length) dialog = { blockId: id, items: picked };
				},
				onClose: () => stop()
			});
		});
	});

	const block = $derived(dialog ? (storyline.blocks.find((b) => b.id === dialog.blockId) ?? null) : null);

	async function submit(payload) {
		for (let i = 0; i < payload.items.length; i++) {
			await api.addFrame(dialog.blockId, { role: payload.roles[i], source: payload.items[i].source });
		}
		const count = payload.items.length;
		dialog = null;
		toast('success', count === 1 ? 'Frame added' : `${count} frames added`);
		await refresh();
	}
</script>

{#if dialog && block}
	<AddFramesDialog {block} blocks={storyline.blocks} items={dialog.items} onsubmit={submit} onclose={() => (dialog = null)} />
{/if}
