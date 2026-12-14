import { test } from 'node:test';
import assert from 'node:assert/strict';
import { nextDelay, socketUrl, ticketFrom } from './socket.ts';

test('ticketFrom reads the enveloped and bare shapes', () => {
	assert.equal(ticketFrom({ data: { ticket: 'abc' } }), 'abc');
	assert.equal(ticketFrom({ ticket: 'abc' }), 'abc');
	assert.equal(ticketFrom({ data: {} }), null);
	assert.equal(ticketFrom(null), null);
});

test('socketUrl follows the page scheme and encodes the ticket', () => {
	assert.equal(socketUrl({ protocol: 'https:', host: 'a.b:1' }, 'x y'), 'wss://a.b:1/ws/plugins/storyline?ticket=x%20y');
	assert.equal(socketUrl({ protocol: 'http:', host: 'h' }, 't'), 'ws://h/ws/plugins/storyline?ticket=t');
});

test('nextDelay backs off and caps', () => {
	assert.equal(nextDelay(0), 1500);
	assert.equal(nextDelay(2), 6000);
	assert.equal(nextDelay(20), 30000);
});
