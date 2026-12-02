<script lang="ts">
	import { Switch, SegmentedControl, Input, RichSelect } from '$lib/components/ui';
	import Tooltip from '$lib/components/Tooltip.svelte';
	import Icon from '$lib/components/Icon.svelte';
	import SliderField from '$lib/components/form-fields/SliderField.svelte';
	import type { PluginSettingSchema } from '$lib/stores/plugins';
	import { getProviderSettingOptions } from '$lib/services/admin-api';
	import {
		addChip,
		clampRange,
		liveSelectOptions,
		parseChips,
		remainingSuggestions,
		removeChip,
		type LiveOption
	} from '../pluginSettingGroups';

	let {
		schema,
		value,
		onchange
	}: {
		schema: PluginSettingSchema;
		value: unknown;
		onchange: (next: unknown) => void;
	} = $props();

	let liveOptions = $state<LiveOption[]>([]);
	let liveLoading = $state(false);
	let liveFailed = $state(false);
	let chipDraft = $state('');

	const hint = $derived(schema.help || schema.description || '');
	const moreInfo = $derived(schema.help && schema.description ? schema.description : '');
	const chips = $derived(parseChips(value));
	const suggestions = $derived(remainingSuggestions(value, schema.suggestions));
	const selectOptions = $derived(liveSelectOptions(liveOptions, value, schema.required));

	$effect(() => {
		if (schema.widget !== 'live_select' || !schema.live_options) return;
		const provider = schema.live_options;
		const name = schema.name;
		let cancelled = false;
		liveLoading = true;
		liveFailed = false;
		getProviderSettingOptions(provider, name)
			.then((response) => {
				if (cancelled) return;
				if (response.success && response.data) liveOptions = response.data.options;
				else liveFailed = true;
			})
			.catch(() => {
				if (!cancelled) liveFailed = true;
			})
			.finally(() => {
				if (!cancelled) liveLoading = false;
			});
		return () => {
			cancelled = true;
		};
	});

	function commitChipDraft() {
		const draft = chipDraft.trim();
		chipDraft = '';
		if (draft) onchange(addChip(value, draft));
	}

	function handleChipKeydown(event: KeyboardEvent) {
		if (event.key !== 'Enter' && event.key !== ',') return;
		event.preventDefault();
		commitChipDraft();
	}

	function inputType(): string {
		if (schema.is_secret) return 'password';
		return schema.type === 'number' ? 'number' : 'text';
	}
</script>

{#if schema.widget === 'range'}
	<SliderField
		name={schema.name}
		config={{
			title: schema.label,
			description: schema.help || schema.description,
			min: schema.min,
			max: schema.max,
			step: schema.step ?? undefined,
			default: schema.default,
			unit: schema.unit ?? '',
			legend: false
		}}
		value={clampRange(value, schema)}
		onChange={(_, next) => onchange(next)}
	/>
{:else}
	<div>
		<div class="mb-1 flex items-center gap-1.5">
			<label for={schema.name} class="block text-sm font-medium text-fg-muted">
				{schema.label}
				{#if schema.required}
					<span class="text-danger">*</span>
				{/if}
			</label>
			{#if moreInfo}
				<Tooltip text={moreInfo} position="top">
					<span class="inline-flex cursor-help items-center text-fg-subtle">
						<Icon name="info" className="h-3.5 w-3.5" />
					</span>
				</Tooltip>
			{/if}
		</div>
		{#if hint}
			<p class="mb-1.5 text-xs text-fg-subtle">{hint}</p>
		{/if}

		{#if schema.type === 'boolean'}
			<Switch
				checked={value === true}
				onchange={(next) => onchange(next)}
				label={schema.label}
				id={schema.name}
			/>
		{:else if schema.type === 'select'}
			<SegmentedControl
				variant="toggle"
				ariaLabel={schema.label}
				items={(schema.options ?? []).map((o) => ({ id: o.value, label: o.label }))}
				selected={String(value ?? schema.default ?? '')}
				onSelect={(next) => onchange(next)}
			/>
		{:else if schema.widget === 'chips'}
			<div class="flex flex-wrap items-center gap-1.5">
				{#each chips as chip (chip)}
					<span class="inline-flex items-center gap-1 rounded border border-line-strong bg-surface-2 py-0.5 pl-2 pr-1 font-mono text-xs tabular-nums text-fg">
						{chip}
						<button
							type="button"
							class="inline-flex h-4 w-4 items-center justify-center rounded text-fg-subtle hover:bg-surface-3 hover:text-fg"
							aria-label="Remove {chip}"
							onclick={() => onchange(removeChip(value, chip))}
						>
							<Icon name="x" className="h-3 w-3" />
						</button>
					</span>
				{/each}
				{#if chips.length === 0}
					<span class="text-xs text-fg-subtle">None, any value is accepted.</span>
				{/if}
			</div>
			<div class="mt-2 flex flex-wrap items-center gap-1.5">
				{#each suggestions as suggestion (suggestion)}
					<button
						type="button"
						class="rounded border border-line px-2 py-0.5 font-mono text-xs tabular-nums text-fg-muted hover:border-line-hover hover:text-fg"
						onclick={() => onchange(addChip(value, suggestion))}
					>
						+ {suggestion}
					</button>
				{/each}
				<Input
					id={schema.name}
					class="!w-28 !py-0.5 text-xs"
					bind:value={chipDraft}
					placeholder="Add value"
					aria-label="Add a value to {schema.label}"
					onkeydown={handleChipKeydown}
					onblur={commitChipDraft}
				/>
			</div>
		{:else if schema.widget === 'live_select' && !liveFailed}
			<RichSelect
				id={schema.name}
				label={schema.label}
				options={selectOptions}
				value={typeof value === 'string' ? value : ''}
				placeholder={liveLoading ? 'Loading…' : 'Select…'}
				disabled={liveLoading}
				onchange={(next) => onchange(next)}
			/>
		{:else}
			<div class="flex items-center gap-2">
				<Input
					id={schema.name}
					type={inputType()}
					value={String(value ?? '')}
					oninput={(event: Event) => onchange((event.target as HTMLInputElement).value)}
					placeholder={schema.default !== undefined ? `Default: ${schema.default}` : 'Enter value...'}
				/>
				{#if schema.unit}
					<span class="font-mono text-xs text-fg-subtle">{schema.unit}</span>
				{/if}
			</div>
			{#if schema.widget === 'live_select' && liveFailed}
				<p class="mt-1 text-xs text-fg-subtle">The list could not be loaded, so type a value instead.</p>
			{/if}
		{/if}
	</div>
{/if}
