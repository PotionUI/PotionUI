<script lang="ts">
	import { onMount } from 'svelte';
	import { Input } from '$lib/components/ui';
	import ConfirmDialog from '$lib/components/modals/ConfirmDialog.svelte';
	import { getApiErrorMessage } from '$lib/utils/logger';
	import { toasts } from '$lib/stores/toast';
	import { rentCompute } from '$lib/services/admin-api';
	import type { ProvisionedCompute } from '$lib/services/admin-api';
	import ComputeProvisionFormFields from './ComputeProvisionFormFields.svelte';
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

	let canRent = $derived(!renting && form.canSubmit && form.providers.length > 0);

	onMount(() => {
		void form.loadProviders();
		void form.loadPackages();
	});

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
	sizeClass="md:max-w-xl md:w-full"
	busy={renting}
	confirmLabel="Rent GPU"
	confirmDisabled={!canRent}
	onConfirm={submit}
	{onCancel}
>
	<div class="space-y-4 px-6 py-4">
		<ComputeProvisionFormFields
			{form}
			idPrefix="rent"
			submitError={rentError}
			emptyMessage="No compute providers are available. Enable a provider plugin in Admin → Plugins."
		/>
		{#if form.providers.length > 0}
			<div>
				<label for="rent-name" class="label">Name</label>
				<Input id="rent-name" bind:value={name} placeholder="Optional" />
				<p class="text-xs text-fg-subtle mt-1">Leave empty to name it automatically.</p>
			</div>
			<p class="text-sm text-fg-muted">
				The GPU is billed by the provider until you stop or terminate it.
			</p>
		{/if}
	</div>
</ConfirmDialog>
