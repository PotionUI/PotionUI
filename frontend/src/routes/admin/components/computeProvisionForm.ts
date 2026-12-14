import type { ComputeField } from '$lib/services/admin-api';
import { IDLE_CHOICES } from './computeCost';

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

export const IDLE_DEFAULT_CHOICE = '';

export interface IdleStopOption {
	value: string;
	label: string;
}

function idleLabel(minutes: number): string {
	return minutes > 0 ? `After ${minutes} min` : 'Never';
}

export function idleStopOptions(globalMinutes: number): IdleStopOption[] {
	const minutes = globalMinutes > 0 && !IDLE_CHOICES.includes(globalMinutes) ? [...IDLE_CHOICES, globalMinutes].sort((a, b) => a - b) : IDLE_CHOICES;
	return [
		{ value: IDLE_DEFAULT_CHOICE, label: `Default · ${idleLabel(globalMinutes)}` },
		...minutes.map((m) => ({ value: String(m), label: idleLabel(m) })),
		{ value: '0', label: 'Never' }
	];
}

export function idleStopPayload(choice: string): { idle_stop_minutes: number } | Record<string, never> {
	if (choice === IDLE_DEFAULT_CHOICE) return {};
	const minutes = Number(choice);
	return Number.isFinite(minutes) && minutes >= 0 ? { idle_stop_minutes: Math.floor(minutes) } : {};
}
