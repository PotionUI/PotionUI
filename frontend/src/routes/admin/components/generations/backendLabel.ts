export const REMOVED_BACKEND_LABEL = 'Removed backend';
export const NO_BACKEND_LABEL = '—';

export type BackendNames = Record<string, string>;

export function backendNamesFrom(backends: ReadonlyArray<{ id: string; name: string }>): BackendNames {
	return Object.fromEntries(backends.map((b) => [b.id, b.name]));
}

export function backendLabel(id: string | null | undefined, names: BackendNames | null): string {
	if (!id) return NO_BACKEND_LABEL;
	if (!names) return NO_BACKEND_LABEL;
	return names[id] ?? REMOVED_BACKEND_LABEL;
}

export async function loadBackendNames(
	fetchBackends: () => Promise<{ success: boolean; data?: ReadonlyArray<{ id: string; name: string }> | null }>
): Promise<BackendNames | null> {
	try {
		const response = await fetchBackends();
		return response.success && response.data ? backendNamesFrom(response.data) : null;
	} catch {
		return null;
	}
}
