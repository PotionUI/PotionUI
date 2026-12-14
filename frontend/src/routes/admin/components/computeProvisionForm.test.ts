import { describe, it, expect } from 'vitest';
import { resolveFieldValues, requiredFieldsFilled, looksLikeAuthFailure, isFieldVisible, submitValues } from './computeProvisionForm';
import type { ComputeField } from '$lib/services/admin-api';

function field(key: string, extra: Partial<ComputeField> = {}): ComputeField {
	return {
		key,
		label: key,
		type: 'text',
		required: false,
		default: null,
		help_text: null,
		options: null,
		depends_on: [],
		...extra
	};
}

describe('resolveFieldValues', () => {
	it('fills an unset field from its default and flags the change', () => {
		const { values, changed } = resolveFieldValues([field('gpu', { default: 'a100' })], {});
		expect(values).toEqual({ gpu: 'a100' });
		expect(changed).toBe(true);
	});

	it('falls back to an empty string with no default', () => {
		expect(resolveFieldValues([field('name')], {}).values).toEqual({ name: '' });
	});

	it('keeps a value the admin already entered, including 0 and empty', () => {
		const fields = [field('a', { default: 5 }), field('b', { default: 'x' })];
		const { values, changed } = resolveFieldValues(fields, { a: 0, b: '' });
		expect(values).toEqual({ a: 0, b: '' });
		expect(changed).toBe(false);
	});

	it('resets a select value the refreshed options no longer offer', () => {
		const gpu = field('gpu', {
			type: 'select',
			default: 'b',
			options: [{ value: 'b', label: 'B', detail: null }]
		});
		const { values, changed } = resolveFieldValues([gpu], { gpu: 'a' });
		expect(values).toEqual({ gpu: 'b' });
		expect(changed).toBe(true);
	});

	it('keeps a select value the options still offer', () => {
		const gpu = field('gpu', {
			type: 'select',
			default: 'b',
			options: [
				{ value: 'a', label: 'A', detail: null },
				{ value: 'b', label: 'B', detail: null }
			]
		});
		expect(resolveFieldValues([gpu], { gpu: 'a' }).values).toEqual({ gpu: 'a' });
	});

	it('drops values for fields no longer offered', () => {
		expect(resolveFieldValues([field('a')], { a: '1', gone: 'x' }).values).toEqual({ a: '1' });
	});
});

describe('requiredFieldsFilled', () => {
	it('blocks when a required field is empty or null', () => {
		expect(requiredFieldsFilled([field('a', { required: true })], { a: '' })).toBe(false);
		expect(requiredFieldsFilled([field('a', { required: true })], { a: null })).toBe(false);
	});

	it('passes when required fields hold a value, 0 included', () => {
		expect(requiredFieldsFilled([field('a', { required: true })], { a: 0 })).toBe(true);
		expect(requiredFieldsFilled([field('a'), field('b', { required: true })], { a: '', b: 'x' })).toBe(true);
	});

	it('passes a form with no fields', () => {
		expect(requiredFieldsFilled([], {})).toBe(true);
	});
});

describe('looksLikeAuthFailure', () => {
	it('recognises credential problems only', () => {
		expect(looksLikeAuthFailure('Invalid API key')).toBe(true);
		expect(looksLikeAuthFailure('HTTP 401')).toBe(true);
		expect(looksLikeAuthFailure('No capacity in this region')).toBe(false);
	});
});

describe('visible_when', () => {
	const gated = field('every', { required: true, visible_when: { key: 'keep', equals: true } });

	it('is visible only while the controlling value equals the expected one', () => {
		expect(isFieldVisible(gated, { keep: true })).toBe(true);
		expect(isFieldVisible(gated, { keep: false })).toBe(false);
		expect(isFieldVisible(field('plain'), {})).toBe(true);
	});

	it('drops hidden fields from the submitted values', () => {
		expect(submitValues([gated], { keep: false, every: 30 })).toEqual({ keep: false });
		expect(submitValues([gated], { keep: true, every: 30 })).toEqual({ keep: true, every: 30 });
	});

	it('does not require a hidden field', () => {
		expect(requiredFieldsFilled([gated], { keep: false, every: '' })).toBe(true);
		expect(requiredFieldsFilled([gated], { keep: true, every: '' })).toBe(false);
	});
});
