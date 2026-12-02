import assert from 'node:assert/strict';

export function expect(actual: unknown) {
	return {
		toBe: (expected: unknown) => assert.equal(actual, expected),
		toEqual: (expected: unknown) => assert.deepEqual(actual, expected),
		toBeNull: () => assert.equal(actual, null),
		toHaveLength: (length: number) => assert.equal((actual as { length: number }).length, length),
		toBeCloseTo: (expected: number, digits = 2) =>
			assert.ok(Math.abs((actual as number) - expected) < 10 ** -digits / 2, `${actual} is not close to ${expected}`),
		toBeLessThanOrEqual: (limit: number) => assert.ok((actual as number) <= limit, `${actual} > ${limit}`)
	};
}
