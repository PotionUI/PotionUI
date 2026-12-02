import { toasts } from '$lib/stores/toast';
import { getApiErrorMessage } from '$lib/utils/logger';
import { setComputeIdleStop } from '$lib/services/admin-api';
import type { ProvisionedCompute } from '$lib/services/admin-api';

export async function setIdleStop(row: ProvisionedCompute, minutes: number | null): Promise<ProvisionedCompute | null> {
	try {
		const response = await setComputeIdleStop(row.id, minutes);
		if (response.success && response.data) return response.data;
		toasts.error(response.message || 'Failed to change stop-when-idle');
	} catch (e: unknown) {
		toasts.error(getApiErrorMessage(e, 'Failed to change stop-when-idle'));
	}
	return null;
}
