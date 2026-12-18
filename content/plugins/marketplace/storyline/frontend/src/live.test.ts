import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createLive, sameData, type Outcome } from './live.ts';

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

function setup(outcome: Outcome = 'ok') {
	const calls = { list: 0, current: [] as string[], missing: 0 };
	let sockets = 0;
	let emit: any = null;
	let state: any = null;
	const live = createLive({
		fetchList: async () => void calls.list++,
		fetchCurrent: async (id) => (calls.current.push(id), outcome),
		onMissing: () => void calls.missing++,
		openSocket: (onMessage, onState) => {
			sockets++;
			emit = onMessage;
			state = onState;
			return () => {};
		},
		debounceMs: 5,
		pollMs: 20,
		visible: () => true
	});
	return { live, calls, emit: (m: any) => emit(m), state: (u: boolean) => state(u), sockets: () => sockets };
}

test('any storyline update refreshes the list, debounced', async () => {
	const s = setup();
	s.live.start();
	s.state(true);
	s.emit({ type: 'storyline_updated', storyline_id: 'x' });
	s.emit({ type: 'storyline_updated', storyline_id: 'y' });
	await wait(30);
	assert.equal(s.calls.list, 1);
	assert.deepEqual(s.calls.current, []);
	s.live.stop();
});

test('update for the open storyline refetches it', async () => {
	const s = setup();
	s.live.start();
	s.state(true);
	s.live.setCurrent('a');
	s.emit({ type: 'storyline_updated', storyline_id: 'a' });
	s.emit({ type: 'storyline_updated', storyline_id: 'a' });
	await wait(30);
	assert.deepEqual(s.calls.current, ['a']);
	assert.equal(s.calls.list, 1);
	s.emit({ type: 'storyline_updated', storyline_id: 'b' });
	await wait(30);
	assert.deepEqual(s.calls.current, ['a']);
	s.live.stop();
});

test('other message types are ignored', async () => {
	const s = setup();
	s.live.start();
	s.state(true);
	await wait(20);
	const base = s.calls.list;
	s.emit({ type: 'pong' });
	s.emit(null);
	await wait(20);
	assert.equal(s.calls.list, base);
	s.live.stop();
});

test('a missing open storyline reports once and stops tracking it', async () => {
	const s = setup('missing');
	s.live.start();
	s.state(true);
	s.live.setCurrent('a');
	s.emit({ type: 'storyline_updated', storyline_id: 'a' });
	await wait(30);
	assert.equal(s.calls.missing, 1);
	s.emit({ type: 'storyline_updated', storyline_id: 'a' });
	await wait(30);
	assert.equal(s.calls.missing, 1);
	s.live.stop();
});

test('one socket, polling only while it is down, catch-up on reconnect', async () => {
	const s = setup();
	s.live.start();
	assert.equal(s.sockets(), 1);
	await wait(50);
	assert.ok(s.calls.list >= 1);
	s.state(true);
	await wait(30);
	const afterUp = s.calls.list;
	await wait(60);
	assert.equal(s.calls.list, afterUp);
	s.state(false);
	await wait(60);
	assert.ok(s.calls.list > afterUp);
	s.live.stop();
});

test('no socket factory means polling', async () => {
	const calls = { list: 0 };
	const live = createLive({ fetchList: async () => void calls.list++, fetchCurrent: async () => 'ok', onMissing() {}, openSocket: null, pollMs: 10, visible: () => true });
	live.start();
	await wait(45);
	live.stop();
	assert.ok(calls.list >= 2);
});

test('sameData treats an identical refetch as unchanged', () => {
	assert.equal(sameData({ a: [1, { b: 2 }] }, { a: [1, { b: 2 }] }), true);
	assert.equal(sameData({ a: 1 }, { a: 2 }), false);
	assert.equal(sameData(null, { a: 1 }), false);
	assert.equal(sameData(null, null), true);
	assert.equal(sameData([], []), true);
});
