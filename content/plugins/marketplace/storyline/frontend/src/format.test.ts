import { test } from 'node:test';
import assert from 'node:assert/strict';
import { formatDuration, formatTimecode, formatSeconds, parseSeconds, relativeTime, frameLetter, pluralize } from './format.ts';

test('formatDuration shows minutes, seconds and a tenth only when present', () => {
	assert.equal(formatDuration(39500), '0:39.5');
	assert.equal(formatDuration(3000), '0:03');
	assert.equal(formatDuration(72000), '1:12');
	assert.equal(formatDuration(-5), '0:00');
});

test('formatTimecode uses hundredths', () => {
	assert.equal(formatTimecode(3200), '00:03.20');
	assert.equal(formatTimecode(65430), '01:05.43');
});

test('formatSeconds and parseSeconds round trip', () => {
	assert.equal(formatSeconds(4000), '4s');
	assert.equal(formatSeconds(4500), '4.5s');
	assert.equal(parseSeconds('4.5 s'), 4500);
	assert.equal(parseSeconds('3,5'), 3500);
	assert.equal(parseSeconds('abc'), null);
	assert.equal(parseSeconds('-2'), null);
});

test('relativeTime buckets', () => {
	const now = Date.parse('2026-12-02T12:00:00Z');
	assert.equal(relativeTime('2026-12-02T11:59:50Z', now), 'just now');
	assert.equal(relativeTime('2026-12-02T11:58:00Z', now), '2 min ago');
	assert.equal(relativeTime('2026-12-02T09:00:00Z', now), '3 h ago');
	assert.equal(relativeTime('2026-11-30T12:00:00Z', now), '2 d ago');
	assert.equal(relativeTime('garbage', now), '');
});

test('frameLetter goes A..Z then AA', () => {
	assert.equal(frameLetter(0), 'A');
	assert.equal(frameLetter(25), 'Z');
	assert.equal(frameLetter(26), 'AA');
});

test('pluralize', () => {
	assert.equal(pluralize(1, 'block'), '1 block');
	assert.equal(pluralize(3, 'block'), '3 blocks');
});
