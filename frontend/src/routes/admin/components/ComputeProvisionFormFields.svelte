<script lang="ts">
	import { Alert, Button, Input, RichSelect, Spinner, Switch } from '$lib/components/ui';
	import { looksLikeAuthFailure, visibleFields } from './computeProvisionForm';
	import type { ComputeProvisionForm } from './computeProvisionForm.svelte';

	let {
		form,
		idPrefix = 'provision',
		submitError = null,
		emptyMessage
	}: {
		form: ComputeProvisionForm;
		idPrefix?: string;
		submitError?: string | null;
		emptyMessage: string;
	} = $props();

	let shownError = $derived(form.error ?? submitError);
	let shownFields = $derived(visibleFields(form.fields, form.values));
</script>

{#if shownError}
	<Alert variant="danger" density="compact">
		{shownError}
		{#if looksLikeAuthFailure(shownError)}
			<p class="mt-1">Check the provider plugin's API key in Admin → Plugins.</p>
		{/if}
		{#if form.fields.length === 0 && form.selectedProviderId}
			<div class="mt-2">
				<Button variant="secondary" size="sm" onclick={() => form.loadFields()}>Retry</Button>
			</div>
		{/if}
	</Alert>
{/if}

{#if form.providersLoading}
	<div class="flex items-center justify-center py-6"><Spinner size="md" /></div>
{:else if form.providersFailed}
	<Alert variant="danger" density="compact">
		Couldn't load compute providers.
		{#snippet actions()}
			<Button variant="secondary" size="sm" onclick={() => form.loadProviders()}>Retry</Button>
		{/snippet}
	</Alert>
{:else if form.providers.length === 0}
	<p class="text-sm text-fg-muted">{emptyMessage}</p>
{:else}
	<div>
		<label for="{idPrefix}-provider" class="label">Provider</label>
		<select
			id="{idPrefix}-provider"
			class="input"
			value={form.selectedProviderId}
			onchange={(e) => form.selectProvider((e.target as HTMLSelectElement).value)}
		>
			{#each form.providers as provider (provider.provider_id)}
				<option value={provider.provider_id}>{provider.label}</option>
			{/each}
		</select>
		{#if form.selectedProvider?.signup_url}
			<p class="text-xs text-fg-subtle mt-1">
				<a
					href={form.selectedProvider.signup_url}
					target="_blank"
					rel="noopener noreferrer"
					class="text-signal hover:underline"
				>
					{form.selectedProvider.signup_note || form.selectedProvider.signup_url}
				</a>
			</p>
		{/if}
	</div>

	{#each shownFields as field (field.key)}
		{#if field.type === 'boolean'}
			<div class="flex items-start justify-between gap-6">
				<div>
					<label for="{idPrefix}-field-{field.key}" class="block text-sm font-medium text-fg">{field.label}</label>
					{#if field.help_text}<p class="mt-0.5 text-sm text-fg-muted">{field.help_text}</p>{/if}
				</div>
				<Switch
					id="{idPrefix}-field-{field.key}"
					label={field.label}
					checked={form.values[field.key] === true}
					onchange={(checked) => (form.values[field.key] = checked)}
				/>
			</div>
		{:else}
		<div>
			<label for="{idPrefix}-field-{field.key}" class="label">
				{field.label}{#if field.required}<span class="text-danger"> *</span>{/if}
			</label>
			{#if field.type === 'select'}
				<RichSelect
					id="{idPrefix}-field-{field.key}"
					label={field.label}
					options={field.options ?? []}
					value={String(form.values[field.key] ?? '')}
					disabled={form.fieldsLoading}
					onchange={(next) => form.setSelectValue(field, next)}
				/>
			{:else if field.type === 'number'}
				<div class="flex items-center gap-2">
					<input
						id="{idPrefix}-field-{field.key}"
						type="number"
						class="input font-mono tabular-nums"
						bind:value={form.values[field.key]}
						onchange={() => form.refreshDependents(field)}
						min={field.min ?? undefined}
						placeholder={field.default != null ? String(field.default) : ''}
						required={field.required}
					/>
					{#if field.unit}
						<span class="w-8 font-mono text-sm tabular-nums text-fg-muted">{field.unit}</span>
					{/if}
				</div>
			{:else}
				<Input
					id="{idPrefix}-field-{field.key}"
					bind:value={form.values[field.key]}
					placeholder={field.default != null ? String(field.default) : ''}
					required={field.required}
				/>
			{/if}
			{#if field.help_text}<p class="text-xs text-fg-subtle mt-1">{field.help_text}</p>{/if}
		</div>
			{/if}
	{/each}
{/if}
