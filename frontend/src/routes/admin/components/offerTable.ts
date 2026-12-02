import type {
	ComputeCellValue,
	ComputeColumnKind,
	ComputeField,
	ComputeFieldColumn,
	ComputeFieldGroup,
	ComputeFieldOption
} from '$lib/services/admin-api';

export type StockLevel = 'high' | 'medium' | 'low' | 'out';

export interface OfferFilters {
	minVram: number;
	inStockOnly: boolean;
}

export interface OfferSort {
	key: string | null;
	direction: 'asc' | 'desc';
}

export interface OfferGroupView {
	key: string;
	label: string;
	detail: string | null;
	tone: 'success' | 'danger' | 'neutral';
	rows: ComputeFieldOption[];
}

export const NO_OFFER_FILTERS: OfferFilters = { minVram: 0, inStockOnly: false };
export const DEFAULT_OFFER_SORT: OfferSort = { key: null, direction: 'asc' };
export const VRAM_STEPS = [24, 48, 80];
export const MAX_CHIPS = 2;

const STOCK_LEVELS: Record<StockLevel, { bars: number; label: string }> = {
	high: { bars: 3, label: 'High' },
	medium: { bars: 2, label: 'Medium' },
	low: { bars: 1, label: 'Low' },
	out: { bars: 0, label: 'Out of stock' }
};

export function isOffersField(field: ComputeField): boolean {
	return field.type === 'select' && field.display === 'offers' && (field.columns?.length ?? 0) > 0;
}

export function findOffersField(fields: ComputeField[]): ComputeField | null {
	return fields.find(isOffersField) ?? null;
}

export function columnOfKind(columns: ComputeFieldColumn[], kind: ComputeColumnKind): ComputeFieldColumn | null {
	return columns.find((c) => c.kind === kind) ?? null;
}

export function cellValue(option: ComputeFieldOption, key: string | undefined): ComputeCellValue | undefined {
	return key ? option.cells?.[key] : undefined;
}

export function numberCell(option: ComputeFieldOption, column: ComputeFieldColumn | null): number | null {
	const value = cellValue(option, column?.key);
	return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function stockLevel(value: ComputeCellValue | undefined): StockLevel {
	return typeof value === 'string' && value in STOCK_LEVELS ? (value as StockLevel) : 'out';
}

export function stockBars(level: StockLevel): number {
	return STOCK_LEVELS[level].bars;
}

export function stockLabel(level: StockLevel): string {
	return STOCK_LEVELS[level].label;
}

export function isOutOfStock(option: ComputeFieldOption, columns: ComputeFieldColumn[]): boolean {
	const stock = columnOfKind(columns, 'stock');
	return stock ? stockLevel(option.cells?.[stock.key]) === 'out' : false;
}

export function hasStockColumn(columns: ComputeFieldColumn[]): boolean {
	return columnOfKind(columns, 'stock') !== null;
}

function trimNumber(value: number, digits: number): string {
	return value.toFixed(digits).replace(/\.0+$/, '');
}

export function formatMoney(value: number): string {
	return `$${value.toFixed(2)}`;
}

export function formatCell(kind: ComputeColumnKind, value: ComputeCellValue | undefined): string {
	if (value === null || value === undefined || value === '') return '—';
	if (Array.isArray(value)) return value.join(', ');
	if (typeof value !== 'number') return String(value);
	if (kind === 'gb') return `${trimNumber(value, 1)} GB`;
	if (kind === 'money_hr') return formatMoney(value);
	if (kind === 'percent') return `${trimNumber(value * 100, 1)}%`;
	if (kind === 'rate') return value >= 1000 ? `${trimNumber(value / 1000, 1)} Gbps` : `${Math.round(value)} Mbps`;
	return String(value);
}

export function chipParts(value: ComputeCellValue | undefined, max = MAX_CHIPS): { shown: string[]; more: number } {
	const all = Array.isArray(value) ? value : [];
	return { shown: all.slice(0, max), more: Math.max(0, all.length - max) };
}

export function availableVramSteps(options: ComputeFieldOption[], columns: ComputeFieldColumn[]): number[] {
	const vram = columnOfKind(columns, 'gb');
	if (!vram) return [];
	const largest = Math.max(0, ...options.map((o) => numberCell(o, vram) ?? 0));
	return VRAM_STEPS.filter((step) => step <= largest);
}

export function filterOffers(
	options: ComputeFieldOption[],
	columns: ComputeFieldColumn[],
	filters: OfferFilters
): ComputeFieldOption[] {
	const vram = columnOfKind(columns, 'gb');
	return options.filter((option) => {
		if (filters.inStockOnly && isOutOfStock(option, columns)) return false;
		if (filters.minVram > 0 && vram && (numberCell(option, vram) ?? 0) < filters.minVram) return false;
		return true;
	});
}

export function filtersActive(filters: OfferFilters): boolean {
	return filters.minVram > 0 || filters.inStockOnly;
}

function sortValue(option: ComputeFieldOption, column: ComputeFieldColumn): number | string | null {
	const value = cellValue(option, column.key);
	if (column.kind === 'stock') return stockBars(stockLevel(value));
	if (column.kind === 'chips') return Array.isArray(value) ? value.length : null;
	if (typeof value === 'number') return value;
	if (typeof value === 'string') return value.toLowerCase();
	return null;
}

function compareValues(a: number | string | null, b: number | string | null, direction: 'asc' | 'desc'): number {
	if (a === null && b === null) return 0;
	if (a === null) return 1;
	if (b === null) return -1;
	const result = typeof a === 'number' && typeof b === 'number' ? a - b : String(a).localeCompare(String(b));
	return direction === 'asc' ? result : -result;
}

export function sortOffers(
	options: ComputeFieldOption[],
	columns: ComputeFieldColumn[],
	sort: OfferSort
): ComputeFieldOption[] {
	const column = sort.key
		? (columns.find((c) => c.key === sort.key) ?? null)
		: columnOfKind(columns, 'money_hr');
	if (!column) return options;
	const direction = sort.key ? sort.direction : 'asc';
	return options
		.map((option, index) => ({ option, index }))
		.sort(
			(a, b) =>
				compareValues(sortValue(a.option, column), sortValue(b.option, column), direction) || a.index - b.index
		)
		.map((entry) => entry.option);
}

export function nextSort(current: OfferSort, key: string): OfferSort {
	if (current.key !== key) return { key, direction: 'asc' };
	if (current.direction === 'asc') return { key, direction: 'desc' };
	return DEFAULT_OFFER_SORT;
}

function groupTone(rows: ComputeFieldOption[], columns: ComputeFieldColumn[]): OfferGroupView['tone'] {
	if (!hasStockColumn(columns) || rows.length === 0) return 'neutral';
	if (rows.every((row) => isOutOfStock(row, columns))) return 'danger';
	if (rows.every((row) => !isOutOfStock(row, columns))) return 'success';
	return 'neutral';
}

export function groupOffers(
	field: ComputeField,
	options: ComputeFieldOption[],
	sort: OfferSort
): OfferGroupView[] {
	const columns = field.columns ?? [];
	const declared: ComputeFieldGroup[] = field.groups ?? [];
	const sorted = sortOffers(options, columns, sort);
	if (declared.length === 0) {
		return [{ key: '', label: '', detail: null, tone: 'neutral', rows: sorted }];
	}
	const known = new Set(declared.map((g) => g.key));
	const views = declared.map((group) => {
		const rows = sorted.filter((o) => o.group === group.key);
		return { key: group.key, label: group.label, detail: group.detail, tone: groupTone(rows, columns), rows };
	});
	const loose = sorted.filter((o) => !o.group || !known.has(o.group));
	if (loose.length > 0) views.push({ key: '', label: '', detail: null, tone: 'neutral', rows: loose });
	return views.filter((view) => view.rows.length > 0);
}

export function inStockCount(options: ComputeFieldOption[], columns: ComputeFieldColumn[]): number | null {
	if (!hasStockColumn(columns)) return null;
	return options.filter((option) => !isOutOfStock(option, columns)).length;
}
