import { getApiErrorMessage } from '$lib/utils/logger';
import { toasts } from '$lib/stores/toast';
import { getComputeProviders, getProviderFields, listModelPackages } from '$lib/services/admin-api';
import type { ComputeField, ComputeProvider, ModelPackage } from '$lib/services/admin-api';
import { resolveFieldValues, requiredFieldsFilled, submitValues, type ProvisionValues } from './computeProvisionForm';
import { selectablePackageIds } from './modelPackages';

export class ComputeProvisionForm {
	providers = $state<ComputeProvider[]>([]);
	providersLoading = $state(false);
	providersFailed = $state(false);
	selectedProviderId = $state('');
	fields = $state<ComputeField[]>([]);
	fieldsLoading = $state(false);
	values = $state<ProvisionValues>({});
	error = $state<string | null>(null);
	packages = $state<ModelPackage[]>([]);
	packagesLoading = $state(false);
	packageIds = $state<string[]>([]);

	selectedProvider = $derived(this.providers.find((p) => p.provider_id === this.selectedProviderId) ?? null);

	submittedValues = $derived(submitValues(this.fields, this.values));

	canSubmit = $derived(
		!this.fieldsLoading &&
			this.selectedProviderId !== '' &&
			requiredFieldsFilled(this.fields, this.values)
	);

	submittedPackageIds = $derived(selectablePackageIds(this.packageIds, this.packages));

	async loadPackages() {
		this.packagesLoading = true;
		try {
			this.packages = await listModelPackages();
		} catch {
			this.packages = [];
		} finally {
			this.packagesLoading = false;
		}
	}

	async loadProviders() {
		this.providersLoading = true;
		this.providersFailed = false;
		try {
			const response = await getComputeProviders();
			if (response.success && response.data) {
				this.providers = response.data.providers;
				if (this.providers[0]) await this.selectProvider(this.providers[0].provider_id);
			} else {
				this.providersFailed = true;
			}
		} catch (e: unknown) {
			this.providersFailed = true;
			toasts.error(getApiErrorMessage(e, 'Failed to load compute providers'));
		} finally {
			this.providersLoading = false;
		}
	}

	async selectProvider(providerId: string) {
		this.selectedProviderId = providerId;
		this.values = {};
		this.fields = [];
		await this.loadFields();
	}

	async loadFields(depth = 0) {
		if (!this.selectedProviderId) return;
		this.fieldsLoading = true;
		this.error = null;
		try {
			const response = await getProviderFields(this.selectedProviderId, this.values);
			if (response.success && response.data) {
				const next = response.data.fields;
				const resolved = resolveFieldValues(next, this.values);
				this.fields = next;
				this.values = resolved.values;
				if (resolved.changed && depth === 0) {
					await this.loadFields(1);
					return;
				}
			} else {
				this.error = response.message || 'Failed to load provider fields';
			}
		} catch (e: unknown) {
			this.error = getApiErrorMessage(e, 'Failed to load provider fields');
		} finally {
			this.fieldsLoading = false;
		}
	}

	setSelectValue(field: ComputeField, value: string) {
		this.values[field.key] = value;
		this.refreshDependents(field);
	}

	refreshDependents(field: ComputeField) {
		if (this.fields.some((f) => f.depends_on.includes(field.key))) {
			void this.loadFields();
		}
	}
}
