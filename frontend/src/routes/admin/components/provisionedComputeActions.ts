import { toasts } from '$lib/stores/toast';
import { getApiErrorMessage } from '$lib/utils/logger';
import {
	changeProvisionedComputeBid,
	cloneProvisionedCompute,
	startProvisionedCompute,
	stopProvisionedCompute,
	terminateProvisionedCompute
} from '$lib/services/admin-api';
import type { ProvisionedCompute } from '$lib/services/admin-api';
import { formatBid, isComputeGone } from './provisionedComputeView';

export async function stopCompute(row: ProvisionedCompute): Promise<ProvisionedCompute | null> {
	try {
		const response = await stopProvisionedCompute(row.id);
		if (response.success && response.data) {
			toasts.success(`"${response.data.profile_name}" stopped`);
			return response.data;
		}
		toasts.error(response.message || 'Failed to stop compute');
	} catch (e: unknown) {
		toasts.error(getApiErrorMessage(e, 'Failed to stop compute'));
	}
	return null;
}

export async function terminateCompute(row: ProvisionedCompute): Promise<boolean> {
	try {
		const response = await terminateProvisionedCompute(row.id);
		if (response.success) {
			toasts.success(`"${row.profile_name}" terminated`);
			return true;
		}
		if (isComputeGone(response)) {
			toasts.info(`"${row.profile_name}" was already removed`);
			return true;
		}
		toasts.error(response.message || 'Failed to terminate compute');
	} catch (e: unknown) {
		toasts.error(getApiErrorMessage(e, 'Failed to terminate compute'));
	}
	return false;
}

export async function startCompute(row: ProvisionedCompute): Promise<ProvisionedCompute | null> {
	try {
		const response = await startProvisionedCompute(row.id);
		if (response.success && response.data) {
			toasts.info(`Starting "${response.data.profile_name}"…`);
			return response.data;
		}
		toasts.error(response.message || 'Failed to start compute');
	} catch (e: unknown) {
		toasts.error(getApiErrorMessage(e, 'Failed to start compute'));
	}
	return null;
}

export async function cloneCompute(row: ProvisionedCompute): Promise<ProvisionedCompute | null> {
	try {
		const response = await cloneProvisionedCompute(row.id);
		if (response.success && response.data) {
			toasts.info(`Bringing up "${response.data.profile_name}"…`);
			return response.data;
		}
		toasts.error(response.message || 'Failed to rent another GPU');
	} catch (e: unknown) {
		toasts.error(getApiErrorMessage(e, 'Failed to rent another GPU'));
	}
	return null;
}

export async function changeBid(row: ProvisionedCompute, price: number): Promise<ProvisionedCompute | null> {
	try {
		const response = await changeProvisionedComputeBid(row.id, price);
		if (response.success && response.data) {
			toasts.success(`Bid for "${response.data.profile_name}" is now ${formatBid(price)}`);
			return response.data;
		}
		toasts.error(response.message || 'Failed to change the bid');
	} catch (e: unknown) {
		toasts.error(getApiErrorMessage(e, 'Failed to change the bid'));
	}
	return null;
}
