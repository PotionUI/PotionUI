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
		const offered = field.type !== 'select' || !field.options || field.options.some((o) => o.value === existing);
		const resolved = existing !== undefined && offered ? existing : (field.default ?? '');
		values[field.key] = resolved;
		if (resolved !== existing) changed = true;
	}
	return { values, changed };
}

export function isFieldVisible(field: ComputeField, values: ProvisionValues): boolean {
	const rule = field.visible_when;
	return !rule || values[rule.key] === rule.equals;
}

export function visibleFields(fields: ComputeField[], values: ProvisionValues): ComputeField[] {
	return fields.filter((f) => isFieldVisible(f, values));
}

export function submitValues(fields: ComputeField[], values: ProvisionValues): ProvisionValues {
	const hidden = new Set(fields.filter((f) => !isFieldVisible(f, values)).map((f) => f.key));
	return Object.fromEntries(Object.entries(values).filter(([key]) => !hidden.has(key)));
}

export function requiredFieldsFilled(fields: ComputeField[], values: ProvisionValues): boolean {
	return visibleFields(fields, values).every(
		(f) => !f.required || (values[f.key] !== '' && values[f.key] != null)
	);
}

export function looksLikeAuthFailure(message: string): boolean {
	return /api key|unauthoriz|forbidden|\b401\b|\b403\b|credential/i.test(message);
}
