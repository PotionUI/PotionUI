<script>
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import Glyph from './Glyph.svelte';

	let { storyline, onsave } = $props();

	let editing = $state(false);
	let draft = $state('');
	let busy = $state(false);

	const origin = $derived(storyline.created_by);
	const size = $derived(storyline.width && storyline.height ? `${storyline.width} × ${storyline.height}` : null);

	function start() {
		draft = storyline.brief ?? '';
		editing = true;
	}

	async function save() {
		busy = true;
		try {
			await onsave(draft.trim());
			editing = false;
		} finally {
			busy = false;
		}
	}
</script>

<section class="flex min-w-0 flex-col rounded-lg border border-line bg-surface-1" aria-label="Brief">
	<div class="flex items-center gap-2 border-b border-line px-4 py-2.5">
		<h2 class="text-base font-semibold text-fg">Brief</h2>
		{#if origin.kind === 'agent'}
			<span class="inline-flex items-center gap-1 rounded border border-line-strong px-1.5 font-mono text-sm text-fg-muted"><Glyph name="plug" size={12} />{origin.label}</span>
		{/if}
		<span class="ml-auto">
			{#if editing}
				<span class="flex gap-1.5">
					<HostUi name="Button" props={{ variant: 'ghost', size: 'xs', onclick: () => (editing = false) }}>Cancel</HostUi>
					<HostUi name="Button" props={{ variant: 'primary', size: 'xs', loading: busy, onclick: save }}>Save</HostUi>
				</span>
			{:else}
				<HostUi name="Button" props={{ variant: 'ghost', size: 'xs', onclick: start }}>Edit</HostUi>
			{/if}
		</span>
	</div>
	<div class="flex flex-1 flex-col gap-3 p-4">
		{#if editing}
			<textarea class="min-h-[120px] w-full resize-y rounded border border-field-border bg-field-bg px-3 py-2 text-base text-fg focus:border-signal focus:outline-none" bind:value={draft} aria-label="Brief"></textarea>
		{:else if storyline.brief}
			<p class="whitespace-pre-wrap text-base text-fg-muted">{storyline.brief}</p>
		{:else}
			<p class="text-base text-fg-subtle">No brief yet. Say what this sequence is for and the agent works from it.</p>
		{/if}
		<div class="flex flex-wrap gap-1.5">
			<span class="rounded border border-line-strong bg-surface-2 px-2 py-0.5 font-mono text-sm tabular-nums text-fg-muted">{storyline.aspect}{size ? ` · ${size}` : ''}</span>
		</div>
	</div>
</section>
