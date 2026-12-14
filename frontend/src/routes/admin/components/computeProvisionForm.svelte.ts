import { getApiErrorMessage } from '$lib/utils/logger';
import { toasts } from '$lib/stores/toast';
import { formatBytesShort } from '$lib/utils/format';
import { getComputeProviders, getProviderFields, listModelPackages } from '$lib/services/admin-api';
import type { ComputeField, ComputeProvider, ModelPackage } from '$lib/services/admin-api';
import { resolveFieldValues, requiredFieldsFilled, submitValues, type ProvisionValues } from './computeProvisionForm';
import { selectablePackageIds } from './modelPackages';
import { findOffersField, isOutOfStock } from './offerTable';
import { buildRentalSummary } from './rentalSummary';

const KEEP_TRYING_KEY = 'keep_trying';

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
	waitingForCapacity = $state(false);

	selectedProvider = $derived(this.providers.find((p) => p.provider_id === this.selectedProviderId) ?? null);

	submittedValues = $derived(submitValues(this.fields, this.values));

	offersField = $derived(findOffersField(this.fields));

	summary = $derived(buildRentalSummary(this.fields, this.values, this.selectedPackageLabel()));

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

	selectedPackageLabel(): string | null {
		const chosen = this.packages.filter((p) => this.packageIds.includes(p.id));
		if (chosen.length === 0) return null;
		const label = chosen.length === 1 ? chosen[0].name : `${chosen[0].name} +${chosen.length - 1}`;
		const sized = chosen.every((p) => typeof p.size_bytes === 'number');
		const total = chosen.reduce((sum, p) => sum + (p.size_bytes ?? 0), 0);
		return sized && total > 0 ? `${label} · ${formatBytesShort(total)}` : label;
	}

	async selectProvider(providerId: string) {
		this.selectedProviderId = providerId;
		this.values = {};
		this.fields = [];
		this.waitingForCapacity = false;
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
				const offers = findOffersField(next);
				if (offers) this.syncWaiting(String(this.values[offers.key] ?? ''));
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
		if (field === this.offersField) this.syncWaiting(value);
		this.refreshDependents(field);
	}

	setBooleanValue(field: ComputeField, value: boolean) {
		this.values[field.key] = value;
		this.refreshDependents(field);
	}

	private syncWaiting(offerValue: string) {
		const field = this.offersField;
		if (!field || !this.fields.some((f) => f.key === KEEP_TRYING_KEY)) return;
		const option = field.options?.find((o) => o.value === offerValue);
		const out = option ? isOutOfStock(option, field.columns ?? []) : false;
		if (out) {
			this.values[KEEP_TRYING_KEY] = true;
			this.waitingForCapacity = true;
		} else if (this.waitingForCapacity) {
			this.values[KEEP_TRYING_KEY] = false;
			this.waitingForCapacity = false;
		}
	}

	refreshDependents(field: ComputeField) {
		if (this.fields.some((f) => f.depends_on.includes(field.key))) {
			void this.loadFields();
		}
	}
}
