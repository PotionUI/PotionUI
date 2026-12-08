<script lang="ts">
	import { Alert, Button, ChoiceCard, SegmentedControl, Spinner, Switch } from '$lib/components/ui';
	import Icon from '$lib/components/Icon.svelte';
	import type { ComputeField, ComputeFieldOption } from '$lib/services/admin-api';
	import { looksLikeAuthFailure, visibleFields } from './computeProvisionForm';
	import type { ComputeProvisionForm } from './computeProvisionForm.svelte';
	import { formatPackageSize, packageItemCountLabel, togglePackageId } from './modelPackages';
	import { adminTabHref } from '../adminTabHref';
	import { packagesSectionHref } from './backendsUrlState';
	import {
		NO_OFFER_FILTERS,
		availableVramSteps,
		filterOffers,
		filtersActive,
		hasStockColumn,
		inStockCount,
		type OfferFilters
	} from './offerTable';
	import ComputeFieldInput from './ComputeFieldInput.svelte';
	import OfferTable from './OfferTable.svelte';
	import { page } from '$app/stores';

	let {
		form,
		idPrefix = 'provision',
		submitError = null,
		emptyMessage,
		summaryFields = true
	}: {
		form: ComputeProvisionForm;
		idPrefix?: string;
		submitError?: string | null;
		emptyMessage: string;
		summaryFields?: boolean;
	} = $props();

	let filters = $state<OfferFilters>({ ...NO_OFFER_FILTERS });
	let advancedOpen = $state(false);

	let shownError = $derived(form.error ?? submitError);
	let shownFields = $derived(visibleFields(form.fields, form.values));
	let offersField = $derived(form.offersField);
	let columns = $derived(offersField?.columns ?? []);
	let allOffers = $derived(offersField?.options ?? []);
	let shownOffers = $derived(offersField ? filterOffers(allOffers, columns, filters) : []);
	let vramSteps = $derived(availableVramSteps(allOffers, columns));
	let connectionFailed = $derived(
		form.fields.length === 0 && !!shownError && looksLikeAuthFailure(shownError)
	);
	let showSkeleton = $derived(form.fieldsLoading && form.fields.length === 0 && !shownError);

	let modeFields = $derived(shownFields.filter((f) => f.group === 'mode'));
	let filterFields = $derived(shownFields.filter((f) => f.group === 'filter'));
	let storageFields = $derived(shownFields.filter((f) => f.group === 'storage'));
	let advancedFields = $derived(shownFields.filter((f) => f.group === 'advanced'));
	let summaryGroupFields = $derived(shownFields.filter((f) => f.group === 'summary'));
	let plainFields = $derived(
		shownFields.filter((f) => f !== offersField && !['mode', 'filter', 'storage', 'advanced', 'summary'].includes(f.group ?? ''))
	);

	let providerItems = $derived(
		form.providers.map((p) => ({
			id: p.provider_id,
			label: p.label,
			count:
				p.provider_id === form.selectedProviderId && offersField
					? (inStockCount(allOffers, columns) ?? allOffers.length)
					: undefined
		}))
	);
	let offerCaption = $derived.by(() => {
		const total = allOffers.length;
		const noun = total === 1 ? 'GPU' : 'GPUs';
		return [`${total} ${noun}`, offersField?.help_text].filter(Boolean).join(' · ');
	});

	function optionDescription(option: ComputeFieldOption): string {
		if (option.badges && option.badges.length > 0) return option.badges.map((b) => b.label).join(' · ');
		return option.detail ?? '';
	}

	function stageProvider(id: string) {
		filters = { ...NO_OFFER_FILTERS };
		advancedOpen = false;
		void form.selectProvider(id);
	}

	function setVram(id: string) {
		filters = { ...filters, minVram: Number(id) };
	}
</script>

{#snippet packagesBlock()}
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
			<div class="space-y-0.5 rounded-lg border border-line bg-surface-1 p-1">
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
						<span class="font-mono text-xs tabular-nums text-fg-subtle">
							{typeof pkg.size_bytes === 'number'
								? formatPackageSize({ size_bytes: pkg.size_bytes, complete: pkg.complete ?? false })
								: packageItemCountLabel(pkg.items.length)}
						</span>
					</label>
				{/each}
			</div>
			<p class="mt-1 text-xs text-fg-subtle">Optional. These models download onto the machine as soon as it starts.</p>
		{/if}
	</div>
{/snippet}

{#snippet storageBlock()}
	<div class="space-y-3">
		<span class="label">Storage</span>
		{#each storageFields as field (field.key)}
			{#if field.type === 'select'}
				<div role="radiogroup" aria-label={field.label} class="space-y-2">
					{#each field.options ?? [] as option (option.value)}
						<ChoiceCard
							checked={form.values[field.key] === option.value}
							title={option.label}
							description={optionDescription(option)}
							onselect={() => form.setSelectValue(field, option.value)}
						/>
					{/each}
				</div>
			{:else}
				<ComputeFieldInput {form} {field} {idPrefix} />
			{/if}
		{/each}
	</div>
{/snippet}

{#snippet inlineFilter(field: ComputeField)}
	{#if field.type === 'boolean'}
		<label class="flex items-center gap-2 text-sm text-fg-muted" for="{idPrefix}-field-{field.key}">
			<Switch
				id="{idPrefix}-field-{field.key}"
				label={field.label}
				checked={form.values[field.key] === true}
				onchange={(checked) => form.setBooleanValue(field, checked)}
			/>
			{field.label}
		</label>
	{:else if field.type === 'select'}
		<label class="flex items-center gap-2 text-sm text-fg-muted" for="{idPrefix}-field-{field.key}">
			{field.label}
			<select
				id="{idPrefix}-field-{field.key}"
				class="input w-auto"
				value={String(form.values[field.key] ?? '')}
				disabled={form.fieldsLoading}
				onchange={(e) => form.setSelectValue(field, (e.target as HTMLSelectElement).value)}
			>
				{#each field.options ?? [] as option (option.value)}
					<option value={option.value}>{option.label}</option>
				{/each}
			</select>
		</label>
	{:else if field.type === 'number'}
		<label class="flex items-center gap-2 text-sm text-fg-muted" for="{idPrefix}-field-{field.key}">
			{field.label.replace(/\s*\(.*\)\s*$/, '')}
			<input
				id="{idPrefix}-field-{field.key}"
				type="number"
				class="input w-24 font-mono tabular-nums"
				bind:value={form.values[field.key]}
				onchange={() => form.refreshDependents(field)}
				min={field.min ?? undefined}
			/>
			{#if field.unit}<span class="font-mono tabular-nums">{field.unit}</span>{/if}
		</label>
	{:else}
		<ComputeFieldInput {form} {field} {idPrefix} />
	{/if}
{/snippet}

{#if shownError && !connectionFailed}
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
	{#if form.providers.length > 1}
		<SegmentedControl
			variant="toggle"
			ariaLabel="Provider"
			items={providerItems}
			selected={form.selectedProviderId}
			onSelect={stageProvider}
		/>
	{/if}

	{#if connectionFailed}
		<Alert variant="danger" title="{form.selectedProvider?.label ?? 'The provider'} isn't connected">
			{shownError}
			{#snippet actions()}
				<Button variant="secondary" size="sm" icon="external-link" href={adminTabHref($page.url.pathname, 'plugins')}>
					Open plugin settings
				</Button>
			{/snippet}
		</Alert>
		{#if form.selectedProvider?.signup_url}
			<p class="text-xs text-fg-subtle">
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
		<div class="rounded-lg border border-line bg-surface-1 px-6 py-10 text-center">
			<p class="font-mono text-xs uppercase tracking-[0.06em] text-fg-subtle">Can't show GPUs</p>
			<p class="mt-2 text-sm text-fg-muted">Live stock needs a working API key.</p>
		</div>
	{:else if showSkeleton}
		<OfferTable
			field={{ key: 'loading', label: 'GPU', type: 'select', required: false, default: null, help_text: null, options: [], depends_on: [], display: 'offers', columns: [{ key: 'gpu', label: 'GPU', kind: 'text' }] }}
			options={[]}
			value=""
			loading={true}
			onSelect={() => {}}
		/>
	{:else if offersField}
		{#each modeFields as field (field.key)}
			<div class="flex flex-wrap items-center gap-3">
				<SegmentedControl
					variant="toggle"
					ariaLabel={field.label}
					items={(field.options ?? []).map((o) => ({ id: o.value, label: o.label }))}
					selected={String(form.values[field.key] ?? '')}
					onSelect={(next) => form.setSelectValue(field, next)}
				/>
				<span class="text-sm text-fg-muted">{field.options?.find((o) => o.value === form.values[field.key])?.detail ?? ''}</span>
			</div>
		{/each}

		<div class="flex flex-wrap items-center gap-x-4 gap-y-2">
			{#if vramSteps.length > 0}
				<SegmentedControl
					variant="toggle"
					ariaLabel="Minimum VRAM"
					items={[{ id: '0', label: 'Any' }, ...vramSteps.map((s) => ({ id: String(s), label: `${s} GB+` }))]}
					selected={String(filters.minVram)}
					onSelect={setVram}
				/>
			{/if}
			{#if hasStockColumn(columns)}
				<label class="flex items-center gap-2 text-sm text-fg-muted" for="{idPrefix}-in-stock">
					<Switch
						id="{idPrefix}-in-stock"
						label="In stock only"
						checked={filters.inStockOnly}
						onchange={(checked) => (filters = { ...filters, inStockOnly: checked })}
					/>
					In stock only
				</label>
			{/if}
			{#each filterFields as field (field.key)}
				{@render inlineFilter(field)}
			{/each}
		</div>

		<OfferTable
			field={offersField}
			options={shownOffers}
			value={String(form.values[offersField.key] ?? '')}
			loading={form.fieldsLoading}
			filtered={filtersActive(filters)}
			caption={offerCaption}
			idPrefix="{idPrefix}-offer"
			onSelect={(next) => form.setSelectValue(offersField, next)}
			onRefresh={() => form.loadFields()}
			onResetFilters={() => (filters = { ...NO_OFFER_FILTERS })}
		/>

		{#each plainFields as field (field.key)}
			<ComputeFieldInput {form} {field} {idPrefix} />
		{/each}

		<div class="grid gap-6 md:grid-cols-2">
			{#if storageFields.length > 0}
				{@render storageBlock()}
			{/if}
			{@render packagesBlock()}
		</div>

		{#if summaryFields}
			{#each summaryGroupFields as field (field.key)}
				<ComputeFieldInput {form} {field} {idPrefix} />
			{/each}
		{/if}

		{#if advancedFields.length > 0}
			<div class="rounded-lg border border-line bg-surface-1">
				<button
					type="button"
					class="flex w-full items-center gap-2 px-4 py-3 text-left text-sm font-medium text-fg"
					aria-expanded={advancedOpen}
					onclick={() => (advancedOpen = !advancedOpen)}
				>
					<Icon name={advancedOpen ? 'chevron-down' : 'chevron-right'} className="h-3.5 w-3.5 text-fg-subtle" />
					Advanced
				</button>
				{#if advancedOpen}
					<div class="space-y-4 border-t border-line px-4 py-4">
						{#each advancedFields as field (field.key)}
							<ComputeFieldInput {form} {field} {idPrefix} />
						{/each}
					</div>
				{/if}
			</div>
		{/if}
	{:else}
		{#if form.selectedProvider?.signup_url}
			<p class="text-xs text-fg-subtle">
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

		{#each shownFields as field (field.key)}
			<ComputeFieldInput {form} {field} {idPrefix} />
		{/each}

		{@render packagesBlock()}
	{/if}
{/if}
