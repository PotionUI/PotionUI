import type { ComputeField } from '$lib/services/admin-api';

export type ProvisionValues = Record<string, any>;

export function resolveFieldValues(
	fields: ComputeField[],
	current: ProvisionValues
): { values: ProvisionValues; changed: boolean } {
	const values: ProvisionValues = {};
	let changed = false;
	for (const field of fields) {
		const existing = current[field.key];
		const resolved = existing !== undefined ? existing : (field.default ?? '');
		values[field.key] = resolved;
		if (resolved !== existing) changed = true;
	}
	return { values, changed };
}

export function requiredFieldsFilled(fields: ComputeField[], values: ProvisionValues): boolean {
	return fields.every((f) => !f.required || (values[f.key] !== '' && values[f.key] != null));
}

export function looksLikeAuthFailure(message: string): boolean {
	return /api key|unauthoriz|forbidden|\b401\b|\b403\b|credential/i.test(message);
}
