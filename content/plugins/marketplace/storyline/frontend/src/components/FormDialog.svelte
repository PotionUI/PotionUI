<script>
	import { untrack } from 'svelte';
	import HostUi from '../../../../../sdk/HostUi.svelte';
	import Dialog from './Dialog.svelte';

	let { title, fields, submitLabel = 'Save', onsubmit, onclose } = $props();

	let values = $state(untrack(() => Object.fromEntries(fields.map((f) => [f.key, f.value ?? '']))));
	let busy = $state(false);
	let error = $state('');

	const ASPECTS = ['9:16', '16:9', '1:1', '4:5', '3:4', '21:9'];

	async function submit(event) {
		event?.preventDefault();
		if (busy) return;
		const missing = fields.find((f) => f.required && !String(values[f.key] ?? '').trim());
		if (missing) {
			error = `${missing.label} is required`;
			return;
		}
		busy = true;
		error = '';
		try {
			await onsubmit(values);
		} catch (e) {
			error = e?.message || 'Could not save';
			busy = false;
		}
	}
</script>

<Dialog {title} {onclose}>
	<form class="flex flex-col gap-4" onsubmit={submit} id="sl-form">
		{#each fields as field (field.key)}
			<label class="flex flex-col gap-1.5">
				<span class="text-sm text-fg-muted">{field.label}</span>
				{#if field.type === 'textarea'}
					<textarea
						class="min-h-[96px] resize-y rounded border border-field-border bg-field-bg px-3 py-2 text-base text-fg placeholder:text-fg-subtle focus:border-signal focus:outline-none"
						placeholder={field.placeholder ?? ''}
						bind:value={values[field.key]}
					></textarea>
				{:else if field.type === 'aspect'}
					<div class="flex flex-wrap gap-1.5" role="radiogroup" aria-label={field.label}>
						{#each ASPECTS as aspect}
							<button
								type="button"
								role="radio"
								aria-checked={values[field.key] === aspect}
								class="rounded border px-2.5 py-1 font-mono text-sm tabular-nums {values[field.key] === aspect ? 'border-signal bg-signal/10 text-signal' : 'border-line-strong text-fg-muted hover:border-line-hover hover:text-fg'}"
								onclick={() => (values[field.key] = aspect)}
							>
								{aspect}
							</button>
						{/each}
					</div>
				{:else}
					<HostUi
						name="Input"
						props={{
							value: String(values[field.key] ?? ''),
							placeholder: field.placeholder ?? '',
							inputmode: field.type === 'number' ? 'decimal' : undefined,
							oninput: (e) => (values[field.key] = e.currentTarget.value),
							'aria-label': field.label
						}}
					/>
				{/if}
			</label>
		{/each}
		{#if error}
			<p class="text-sm text-danger" role="alert">{error}</p>
		{/if}
		<button type="submit" class="hidden" aria-hidden="true" tabindex="-1"></button>
	</form>
	{#snippet footer()}
		<HostUi name="Button" props={{ variant: 'ghost', onclick: onclose }}>Cancel</HostUi>
		<HostUi name="Button" props={{ variant: 'primary', loading: busy, onclick: submit }}>{submitLabel}</HostUi>
	{/snippet}
</Dialog>
