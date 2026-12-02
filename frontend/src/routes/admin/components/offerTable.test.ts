import { describe, it, expect } from 'vitest';
import type { ComputeField, ComputeFieldColumn, ComputeFieldOption } from '$lib/services/admin-api';
import {
	NO_OFFER_FILTERS,
	availableVramSteps,
	chipParts,
	filterOffers,
	formatCell,
	groupOffers,
	inStockCount,
	isOffersField,
	isOutOfStock,
	nextSort,
	sortOffers,
	stockLevel
} from './offerTable';

const columns: ComputeFieldColumn[] = [
	{ key: 'gpu', label: 'GPU', kind: 'text' },
	{ key: 'vram_gb', label: 'VRAM', kind: 'gb' },
	{ key: 'price', label: 'Price', kind: 'money_hr' },
	{ key: 'stock', label: 'Availability', kind: 'stock' },
	{ key: 'dcs', label: 'Data centers', kind: 'chips' }
];

function offer(value: string, cells: Record<string, string | number | string[] | null>, group?: string): ComputeFieldOption {
	return { value, label: value, detail: null, cells, group };
}

const options = [
	offer('b200', { gpu: 'B200', vram_gb: 180, price: 5.98, stock: 'out', dcs: [] }, 'out_of_stock'),
	offer('a6000', { gpu: 'A6000', vram_gb: 48, price: 0.49, stock: 'low', dcs: ['US-GA-2'] }, 'in_stock'),
	offer('4090', { gpu: 'RTX 4090', vram_gb: 24, price: 0.34, stock: 'high', dcs: ['US-TX-3', 'EU-RO-1', 'EU-CZ-1'] }, 'in_stock'),
	offer('h200', { gpu: 'H200', vram_gb: 141, price: 3.59, stock: 'out', dcs: ['US-TX-3'] }, 'out_of_stock'),
	offer('noprice', { gpu: 'Mystery', vram_gb: 24, price: null, stock: 'medium', dcs: [] }, 'in_stock')
];

const field: ComputeField = {
	key: 'gpu_type_id',
	label: 'GPU',
	type: 'select',
	required: true,
	default: null,
	help_text: null,
	options,
	depends_on: [],
	display: 'offers',
	columns,
	groups: [
		{ key: 'in_stock', label: 'In stock', detail: null },
		{ key: 'out_of_stock', label: 'Out of stock', detail: 'Can wait for capacity' }
	]
};

describe('isOffersField', () => {
	it('needs display offers, a select type and columns', () => {
		expect(isOffersField(field)).toBe(true);
		expect(isOffersField({ ...field, display: undefined })).toBe(false);
		expect(isOffersField({ ...field, columns: [] })).toBe(false);
		expect(isOffersField({ ...field, type: 'text' })).toBe(false);
	});
});

describe('formatCell', () => {
	it('formats each column kind', () => {
		expect(formatCell('gb', 24)).toBe('24 GB');
		expect(formatCell('gb', 23.99)).toBe('24 GB');
		expect(formatCell('gb', 11.5)).toBe('11.5 GB');
		expect(formatCell('money_hr', 0.341)).toBe('$0.34');
		expect(formatCell('percent', 0.989)).toBe('98.9%');
		expect(formatCell('percent', 0.99)).toBe('99%');
		expect(formatCell('rate', 940)).toBe('940 Mbps');
		expect(formatCell('rate', 1200)).toBe('1.2 Gbps');
		expect(formatCell('text', 63)).toBe('63');
		expect(formatCell('chips', ['US', 'DE'])).toBe('US, DE');
	});

	it('shows a dash for a missing value', () => {
		expect(formatCell('gb', null)).toBe('—');
		expect(formatCell('money_hr', undefined)).toBe('—');
	});
});

describe('stock and chips', () => {
	it('maps unknown stock values to out of stock', () => {
		expect(stockLevel('high')).toBe('high');
		expect(stockLevel('weird')).toBe('out');
		expect(stockLevel(undefined)).toBe('out');
	});

	it('limits chips and counts the rest', () => {
		expect(chipParts(['A', 'B', 'C', 'D'])).toEqual({ shown: ['A', 'B'], more: 2 });
		expect(chipParts(['A'])).toEqual({ shown: ['A'], more: 0 });
		expect(chipParts(null)).toEqual({ shown: [], more: 0 });
	});

	it('flags out of stock only when the field has a stock column', () => {
		expect(isOutOfStock(options[0], columns)).toBe(true);
		expect(isOutOfStock(options[1], columns)).toBe(false);
		expect(isOutOfStock(options[0], columns.filter((c) => c.kind !== 'stock'))).toBe(false);
		expect(inStockCount(options, columns)).toBe(3);
		expect(inStockCount(options, columns.filter((c) => c.kind !== 'stock'))).toBeNull();
	});
});

describe('filterOffers', () => {
	it('filters by minimum VRAM', () => {
		const result = filterOffers(options, columns, { ...NO_OFFER_FILTERS, minVram: 48 });
		expect(result.map((o) => o.value)).toEqual(['b200', 'a6000', 'h200']);
	});

	it('filters out of stock rows', () => {
		const result = filterOffers(options, columns, { ...NO_OFFER_FILTERS, inStockOnly: true });
		expect(result.map((o) => o.value)).toEqual(['a6000', '4090', 'noprice']);
	});

	it('offers only the VRAM steps the list reaches', () => {
		expect(availableVramSteps(options, columns)).toEqual([24, 48, 80]);
		expect(availableVramSteps(options.slice(2, 3), columns)).toEqual([24]);
	});
});

describe('sorting', () => {
	it('defaults to price ascending with unpriced rows last', () => {
		const sorted = sortOffers(options, columns, { key: null, direction: 'asc' });
		expect(sorted.map((o) => o.value)).toEqual(['4090', 'a6000', 'h200', 'b200', 'noprice']);
	});

	it('sorts by a clicked column in both directions', () => {
		expect(sortOffers(options, columns, { key: 'vram_gb', direction: 'desc' })[0].value).toBe('b200');
		expect(sortOffers(options, columns, { key: 'gpu', direction: 'asc' })[0].value).toBe('a6000');
		expect(sortOffers(options, columns, { key: 'dcs', direction: 'desc' })[0].value).toBe('4090');
	});

	it('cycles asc, desc, default on repeated clicks', () => {
		const first = nextSort({ key: null, direction: 'asc' }, 'vram_gb');
		expect(first).toEqual({ key: 'vram_gb', direction: 'asc' });
		const second = nextSort(first, 'vram_gb');
		expect(second).toEqual({ key: 'vram_gb', direction: 'desc' });
		expect(nextSort(second, 'vram_gb')).toEqual({ key: null, direction: 'asc' });
	});
});

describe('groupOffers', () => {
	it('keeps the declared group order and sorts within each group', () => {
		const groups = groupOffers(field, options, { key: null, direction: 'asc' });
		expect(groups.map((g) => g.key)).toEqual(['in_stock', 'out_of_stock']);
		expect(groups[0].rows.map((o) => o.value)).toEqual(['4090', 'a6000', 'noprice']);
		expect(groups[1].rows.map((o) => o.value)).toEqual(['h200', 'b200']);
		expect(groups[1].detail).toBe('Can wait for capacity');
	});

	it('tones a group by the stock of its rows', () => {
		const groups = groupOffers(field, options, { key: null, direction: 'asc' });
		expect(groups.map((g) => g.tone)).toEqual(['success', 'danger']);
	});

	it('drops groups emptied by a filter and keeps rows of unknown groups', () => {
		const filtered = filterOffers(options, columns, { ...NO_OFFER_FILTERS, inStockOnly: true });
		expect(groupOffers(field, filtered, { key: null, direction: 'asc' }).map((g) => g.key)).toEqual(['in_stock']);
		const stray = [offer('x', { gpu: 'X', price: 1 }, 'mystery')];
		const groups = groupOffers(field, stray, { key: null, direction: 'asc' });
		expect(groups).toHaveLength(1);
		expect(groups[0].label).toBe('');
		expect(groups[0].rows).toHaveLength(1);
	});

	it('renders one unlabelled group when the field declares none', () => {
		const groups = groupOffers({ ...field, groups: undefined }, options, { key: null, direction: 'asc' });
		expect(groups).toHaveLength(1);
		expect(groups[0].label).toBe('');
		expect(groups[0].rows).toHaveLength(options.length);
	});
});
