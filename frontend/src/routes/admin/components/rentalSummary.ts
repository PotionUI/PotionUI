import type { ComputeField, ComputeFieldOption } from '$lib/services/admin-api';
import type { ProvisionValues } from './computeProvisionForm';
import { columnOfKind, findOffersField, formatMoney, isOutOfStock, numberCell, cellValue } from './offerTable';

export const HOURS_PER_MONTH = 730;
export const HOURS_PER_DAY = 24;

export interface RentalSummaryLine {
	label: string;
	value: string;
}

export interface RentalSummary {
	offer: ComputeFieldOption | null;
	name: string;
	pricePerHour: number | null;
	priceNote: string | null;
	perDay: number | null;
	stoppedPerHour: number | null;
	outOfStock: boolean;
	lines: RentalSummaryLine[];
}

function shortLabel(label: string): string {
	return label.replace(/\s*\(.*\)\s*$/, '').trim();
}

function selectedOption(field: ComputeField, values: ProvisionValues): ComputeFieldOption | null {
	const value = values[field.key];
	return field.options?.find((o) => o.value === value) ?? null;
}

function storageFields(fields: ComputeField[], values: ProvisionValues): ComputeField[] {
	return fields.filter((f) => f.group === 'storage' && (!f.visible_when || values[f.visible_when.key] === f.visible_when.equals));
}

function sizeGb(storage: ComputeField[], values: ProvisionValues): number | null {
	const pinned = storage
		.filter((f) => f.type === 'select')
		.map((f) => selectedOption(f, values))
		.find((o) => typeof o?.cells?.size_gb === 'number');
	if (pinned) return pinned.cells!.size_gb as number;
	const numeric = storage.find((f) => f.type === 'number');
	const raw = numeric ? Number(values[numeric.key]) : NaN;
	return Number.isFinite(raw) && raw > 0 ? raw : null;
}

function storageRate(
	storage: ComputeField[],
	values: ProvisionValues,
	offer: ComputeFieldOption | null
): number | null {
	const choices = storage.filter((f) => f.type === 'select');
	if (choices.length > 0) {
		const option = selectedOption(choices[0], values);
		const rate = option?.cells?.storage_gb_month;
		if (typeof rate === 'number') return rate;
		return option ? 0 : null;
	}
	const rate = offer?.cells?.storage_gb_month;
	return typeof rate === 'number' ? rate : null;
}

function storageLine(storage: ComputeField[], values: ProvisionValues): RentalSummaryLine | null {
	const choice = storage.find((f) => f.type === 'select');
	const size = sizeGb(storage, values);
	const numeric = storage.find((f) => f.type === 'number');
	if (choice) {
		const option = selectedOption(choice, values);
		if (!option) return null;
		const detail = size !== null && option.cells?.storage_gb_month !== undefined ? ` · ${size} GB` : '';
		return { label: shortLabel(choice.label), value: `${option.label}${detail}` };
	}
	if (numeric && size !== null) return { label: shortLabel(numeric.label), value: `${size} GB` };
	return null;
}

export function buildRentalSummary(
	fields: ComputeField[],
	values: ProvisionValues,
	packageLabel: string | null = null
): RentalSummary {
	const offersField = findOffersField(fields);
	const columns = offersField?.columns ?? [];
	const offer = offersField ? selectedOption(offersField, values) : null;
	const priceColumn = columnOfKind(columns, 'money_hr');
	const vramColumn = columnOfKind(columns, 'gb');
	const pricePerHour = offer ? numberCell(offer, priceColumn) : null;
	const vram = offer ? numberCell(offer, vramColumn) : null;
	const gpuCell = offer ? cellValue(offer, columns[0]?.key) : null;
	const gpuName = offer ? (typeof gpuCell === 'string' ? gpuCell : offer.label) : '';
	const storage = storageFields(fields, values);

	const lines: RentalSummaryLine[] = [];
	if (offer) lines.push({ label: 'GPU', value: vram !== null ? `${gpuName} · ${vram} GB` : gpuName });
	const place = fields.find((f) => f.group === 'filter' && f.type === 'select');
	const placeOption = place ? selectedOption(place, values) : null;
	if (place && placeOption) lines.push({ label: place.label, value: placeOption.label });
	const stored = storageLine(storage, values);
	if (stored) lines.push(stored);
	if (packageLabel) lines.push({ label: 'Models', value: packageLabel });

	const rate = storageRate(storage, values, offer);
	const size = sizeGb(storage, values);
	const stoppedPerHour = rate !== null && size !== null ? (rate * size) / HOURS_PER_MONTH : null;
	if (stoppedPerHour !== null) {
		lines.push({
			label: 'While stopped',
			value: stoppedPerHour > 0 ? `${formatStopped(stoppedPerHour)}/hr storage` : 'Nothing'
		});
	}

	return {
		offer,
		name: gpuName,
		pricePerHour,
		priceNote: priceColumn && priceColumn.label !== 'From' && priceColumn.label !== 'Price' ? priceColumn.label.toLowerCase() : null,
		perDay: pricePerHour !== null ? pricePerHour * HOURS_PER_DAY : null,
		stoppedPerHour,
		outOfStock: offer ? isOutOfStock(offer, columns) : false,
		lines
	};
}

export function formatStopped(perHour: number): string {
	return perHour < 0.01 ? `$${perHour.toFixed(3)}` : formatMoney(perHour);
}

export function footerSummary(summary: RentalSummary): string {
	if (!summary.offer) return 'Pick a GPU to continue';
	const price = summary.pricePerHour !== null ? `${formatMoney(summary.pricePerHour)}/hr${summary.priceNote ? ` ${summary.priceNote}` : ''} · ` : '';
	return `${price}${summary.name}`;
}
