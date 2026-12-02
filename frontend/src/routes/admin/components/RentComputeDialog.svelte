<script lang="ts">
	import { onMount } from 'svelte';
	import { Input } from '$lib/components/ui';
	import ConfirmDialog from '$lib/components/modals/ConfirmDialog.svelte';
	import { getApiErrorMessage } from '$lib/utils/logger';
	import { toasts } from '$lib/stores/toast';
	import { getSettings, rentCompute } from '$lib/services/admin-api';
	import type { ProvisionedCompute } from '$lib/services/admin-api';
	import ComputeFieldInput from './ComputeFieldInput.svelte';
	import ComputeProvisionFormFields from './ComputeProvisionFormFields.svelte';
	import RentalSummaryPane from './RentalSummaryPane.svelte';
	import { footerSummary } from './rentalSummary';
	import { IDLE_DEFAULT_CHOICE, idleStopOptions, idleStopPayload, visibleFields } from './computeProvisionForm';
	import { IDLE_STOP_KEY, normalizeIdleStopMinutes } from './settings/idleStop';
	import { ComputeProvisionForm } from './computeProvisionForm.svelte';

	let {
		onRented,
		onCancel
	}: {
		onRented: (row: ProvisionedCompute) => void;
		onCancel: () => void;
	} = $props();

	const form = new ComputeProvisionForm();
	let name = $state('');
	let renting = $state(false);
	let rentError = $state<string | null>(null);
	let idleChoice = $state(IDLE_DEFAULT_CHOICE);
	let globalIdleMinutes = $state(0);
	let idleOptions = $derived(idleStopOptions(globalIdleMinutes));

	let canRent = $derived(!renting && form.canSubmit && form.providers.length > 0);
	let offersLayout = $derived(form.offersField !== null);
	let summaryFields = $derived(visibleFields(form.fields, form.values).filter((f) => f.group === 'summary'));
	let waiting = $derived(form.values.keep_trying === true);
	let confirmLabel = $derived(form.summary.outOfStock && waiting ? 'Rent when available' : 'Rent GPU');

	onMount(() => {
		void form.loadProviders();
		void form.loadPackages();
		void loadGlobalIdle();
	});

	async function loadGlobalIdle() {
		try {
			const response = await getSettings();
			if (response.success && response.data) globalIdleMinutes = normalizeIdleStopMinutes(response.data[IDLE_STOP_KEY]);
		} catch {
			globalIdleMinutes = 0;
		}
	}

	async function submit() {
		if (!canRent) return;
		renting = true;
		rentError = null;
		try {
			const trimmed = name.trim();
			const response = await rentCompute({
				provider_id: form.selectedProviderId,
				...(trimmed ? { name: trimmed } : {}),
				values: form.submittedValues,
				...idleStopPayload(idleChoice),
				...(form.submittedPackageIds.length ? { package_ids: form.submittedPackageIds } : {})
			});
			if (response.success && response.data) {
				toasts.info(`Bringing up "${response.data.profile_name}"…`);
				onRented(response.data);
			} else {
				rentError = response.message || 'Failed to rent a GPU';
			}
		} catch (e: unknown) {
			rentError = getApiErrorMessage(e, 'Failed to rent a GPU');
		} finally {
			renting = false;
		}
	}
</script>

<ConfirmDialog
	isOpen={true}
	title="Rent GPU"
	subtitle="Rents a GPU and adds it as a backend."
	sizeClass="md:w-[min(1600px,92vw)] md:h-[90vh]"
	busy={renting}
	{confirmLabel}
	confirmDisabled={!canRent}
	summary={offersLayout ? footerSummary(form.summary) : undefined}
	onConfirm={submit}
	{onCancel}
>
	<div class="grid md:h-full md:grid-cols-[minmax(0,1fr)_20rem] md:grid-rows-[minmax(0,1fr)]">
		<div class="min-w-0 space-y-4 px-6 py-5 md:overflow-y-auto">
			<ComputeProvisionFormFields
				{form}
				idPrefix="rent"
				submitError={rentError}
				summaryFields={false}
				emptyMessage="No compute providers are available. Enable a provider plugin in Admin → Plugins."
			/>
		</div>
		{#if form.providers.length > 0}
			<aside class="border-t border-line bg-surface-1 px-6 py-5 md:overflow-y-auto md:border-l md:border-t-0">
				<RentalSummaryPane
					summary={offersLayout ? form.summary : null}
					{waiting}
					emptyText={form.fields.length === 0 ? 'Add a key to see GPUs and prices.' : 'Pick a GPU to see what it costs.'}
				>
					{#each summaryFields as field (field.key)}
						<ComputeFieldInput {form} {field} idPrefix="rent" />
					{/each}
					<div>
						<label for="rent-name" class="label">Name</label>
						<Input id="rent-name" bind:value={name} placeholder="Optional" />
						<p class="mt-1 text-xs text-fg-subtle">Leave empty to name it automatically.</p>
					</div>
					<div>
						<label for="rent-idle-stop" class="label">Stop when idle</label>
						<select id="rent-idle-stop" class="input w-full" bind:value={idleChoice}>
							{#each idleOptions as option (option.value)}
								<option value={option.value}>{option.label}</option>
							{/each}
						</select>
						<p class="mt-1 text-xs text-fg-subtle">Stops the GPU so it only bills storage.</p>
					</div>
					<p class="text-sm text-fg-muted">
						The GPU is billed by the provider until you stop or terminate it.
					</p>
				</RentalSummaryPane>
			</aside>
		{/if}
	</div>
</ConfirmDialog>
