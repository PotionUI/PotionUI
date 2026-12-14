import { test } from 'node:test';
import assert from 'node:assert/strict';
import { backendHref, backendIdsByName, billingNotice, deleteWarning, formatMoney } from './volumes.js';

test('formatMoney always shows cents', () => {
	assert.equal(formatMoney(14), '$14.00');
	assert.equal(formatMoney(undefined), '$0.00');
});

test('billingNotice names the total and only mentions unused volumes when there are some', () => {
	assert.equal(
		billingNotice(24.5, 3, 1),
		'Volumes bill every hour, even with no GPU running. About $24.50/mo across 3 volumes. 1 is unused.'
	);
	assert.equal(
		billingNotice(14, 1, 0),
		'Volumes bill every hour, even with no GPU running. About $14.00/mo across 1 volume.'
	);
	assert.match(billingNotice(21, 3, 2), /2 are unused\.$/);
});

test('backendIdsByName maps a rental profile to its backend and skips unlinked rows', () => {
	const rows = [
		{ profile_name: 'runpod-4090-eu', backend_id: 'b1' },
		{ profile_name: 'orphan', backend_id: null },
		{ backend_id: 'b3' }
	];
	assert.deepEqual(backendIdsByName(rows), { 'runpod-4090-eu': 'b1' });
	assert.deepEqual(backendIdsByName(undefined), {});
});

test('backendHref opens the backend in the Backends tab', () => {
	assert.equal(backendHref('a b'), '/admin?tab=backends&backend=a%20b');
});

test('deleteWarning states what is lost', () => {
	const text = deleteWarning({ name: 'old-test', size_gb: 50, data_center_id: 'US-KS-2' });
	assert.match(text, /old-test/);
	assert.match(text, /50 GB in US-KS-2/);
	assert.match(text, /cannot be recovered/);
});
