<script>
	import { untrack } from 'svelte';
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import Dialog from './Dialog.svelte';
	import { blockCover, checkGroup, defaultClipTitle, sourceOf } from '../board.ts';
	import { formatSeconds } from '../format.ts';
	import { mountPicker } from '../host.ts';

	let { storyline, ids, onsubmit, onclose } = $props();

	const check = $derived(checkGroup(storyline.blocks, storyline.clips, ids));
	const chosen = $derived(storyline.blocks.filter((b) => ids.includes(b.id)).sort((a, b) => a.position - b.position));

	let title = $state(untrack(() => defaultClipTitle(storyline.clips)));
	let mode = $state('agent');
	let attached = $state(null);
	let busy = $state(false);
	let error = $state('');
	let closePicker = null;

	function pick() {
		closePicker?.();
		closePicker = mountPicker({
			title: 'Choose a video for this clip',
			mediaType: 'video',
			selectableMediaTypes: ['video'],
			onPick: (item) => {
				const source = sourceOf(item);
				if (source) attached = { source, name: item.filename ?? 'Selected video' };
				closePicker?.();
			},
			onClose: () => closePicker?.()
		});
	}

	async function submit() {
		if (busy || !check.ok) return;
		if (mode === 'attach' && !attached) {
			error = 'Pick a video first';
			return;
		}
		busy = true;
		error = '';
		try {
			await onsubmit({ title: title.trim() || defaultClipTitle(storyline.clips), source: mode === 'attach' ? attached.source : null });
		} catch (e) {
			error = e?.message || 'Could not group these blocks';
			busy = false;
		}
	}
</script>

<Dialog title="Group into clip" {onclose} width={460}>
	<div class="flex flex-col gap-4">
		<div class="flex items-center gap-3 rounded-lg bg-canvas p-3">
			<div class="flex min-w-0 flex-1 gap-1.5 overflow-hidden">
				{#each chosen.slice(0, 6) as b (b.id)}
					{@const cover = blockCover(b)}
					<span class="h-12 w-8 shrink-0 overflow-hidden rounded bg-surface-2">
						{#if cover}<img src={cover.thumbnail_url ?? cover.url} alt="" class="h-full w-full object-cover" draggable="false" />{/if}
					</span>
				{/each}
			</div>
			<span class="text-right font-mono text-sm tabular-nums text-fg-muted">{check.range}<br />{formatSeconds(check.durationMs)}</span>
		</div>

		{#if !check.ok}
			<p class="text-sm text-danger" role="alert">{check.reason}</p>
		{/if}

		<label class="flex flex-col gap-1.5">
			<span class="text-sm text-fg-muted">Name</span>
			<HostUi name="Input" props={{ value: title, oninput: (e) => (title = e.currentTarget.value), 'aria-label': 'Clip name' }} />
		</label>

		<fieldset class="flex flex-col gap-2">
			<legend class="mb-1 text-sm text-fg-muted">Who makes it</legend>
			<label class="flex cursor-pointer items-start gap-3 rounded-lg border p-3 {mode === 'agent' ? 'border-signal bg-signal/5' : 'border-line hover:border-line-hover'}">
				<input type="radio" name="sl-mode" value="agent" bind:group={mode} class="mt-1 accent-[rgb(var(--signal-solid))]" />
				<span>
					<span class="block text-base text-fg">The agent animates it</span>
					<span class="block text-sm text-fg-muted">
						It picks the clip up on its next check.
						{check.allApproved ? ` All ${check.count} blocks are approved.` : ' Some blocks are not approved yet; the agent animates approved blocks only.'}
					</span>
				</span>
			</label>
			<label class="flex cursor-pointer items-start gap-3 rounded-lg border p-3 {mode === 'attach' ? 'border-signal bg-signal/5' : 'border-line hover:border-line-hover'}">
				<input type="radio" name="sl-mode" value="attach" bind:group={mode} class="mt-1 accent-[rgb(var(--signal-solid))]" />
				<span class="min-w-0 flex-1">
					<span class="block text-base text-fg">Attach a video I already have</span>
					<span class="block text-sm text-fg-muted">Pick a clip from History or Library.</span>
					{#if mode === 'attach'}
						<span class="mt-2 flex items-center gap-2">
							<HostUi name="Button" props={{ variant: 'secondary', size: 'sm', icon: 'video', onclick: pick }}>{attached ? 'Change video' : 'Choose video'}</HostUi>
							{#if attached}<span class="truncate text-sm text-fg-muted">{attached.name}</span>{/if}
						</span>
					{/if}
				</span>
			</label>
		</fieldset>
		{#if error}<p class="text-sm text-danger" role="alert">{error}</p>{/if}
	</div>
	{#snippet footer()}
		<HostUi name="Button" props={{ variant: 'ghost', onclick: onclose }}>Cancel</HostUi>
		<HostUi name="Button" props={{ variant: 'primary', loading: busy, disabled: !check.ok, icon: 'film', onclick: submit }}>Group into clip</HostUi>
	{/snippet}
</Dialog>
