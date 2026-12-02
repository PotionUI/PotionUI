<script lang="ts">
	import { Alert, Button, Input, RichSelect, Spinner, Switch } from '$lib/components/ui';
	import { looksLikeAuthFailure, visibleFields } from './computeProvisionForm';
	import type { ComputeProvisionForm } from './computeProvisionForm.svelte';
	import { packageItemCountLabel, togglePackageId } from './modelPackages';
	import { packagesSectionHref } from './backendsUrlState';
	import { page } from '$app/stores';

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

	<div>
		<span class="label">Model packages</span>
		{#if form.packagesLoading}
			<div class="py-2"><Spinner size="sm" /></div>
		{:else if form.packages.length === 0}
			<p class="text-sm text-fg-muted">
				No model packages yet.
				<a href={packagesSectionHref($page.url.pathname)} class="text-signal hover:underline">Create one</a>
			</p>
		{:else}
			<div class="space-y-0.5 rounded border border-line bg-surface-1 p-1">
				{#each form.packages as pkg (pkg.id)}
					<label for="{idPrefix}-package-{pkg.id}" class="flex cursor-pointer items-center gap-2 rounded px-2 py-1.5 text-sm text-fg hover:bg-surface-2">
						<input
							id="{idPrefix}-package-{pkg.id}"
							type="checkbox"
							class="h-4 w-4 flex-shrink-0 rounded border-line-strong bg-surface-2 text-signal focus:ring-signal"
							checked={form.packageIds.includes(pkg.id)}
							onchange={() => (form.packageIds = togglePackageId(form.packageIds, pkg.id))}
						/>
						<span class="min-w-0 flex-1 truncate">{pkg.name}</span>
						<span class="font-mono text-xs tabular-nums text-fg-subtle">{packageItemCountLabel(pkg.items.length)}</span>
					</label>
				{/each}
			</div>
			<p class="mt-1 text-xs text-fg-subtle">Optional. These models download onto the machine as soon as it starts.</p>
		{/if}
	</div>
{/if}
