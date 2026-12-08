<script lang="ts">
	import { Input, RichSelect, Switch } from '$lib/components/ui';
	import type { ComputeField } from '$lib/services/admin-api';
	import type { ComputeProvisionForm } from './computeProvisionForm.svelte';

	let {
		form,
		field,
		idPrefix = 'provision'
	}: {
		form: ComputeProvisionForm;
		field: ComputeField;
		idPrefix?: string;
	} = $props();
</script>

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
			onchange={(checked) => form.setBooleanValue(field, checked)}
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
					<span class="min-w-8 font-mono text-sm tabular-nums text-fg-muted">{field.unit}</span>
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
