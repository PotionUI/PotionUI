import { test } from 'node:test';
import assert from 'node:assert/strict';
import { applyPatch, buildQuery, parseRoute, viewOf } from './nav.ts';

test('parse and build round trip', () => {
	const state = parseRoute('?storyline=s1&block=b1&frame=f1&compare=r1,r2');
	assert.deepEqual(state.compare, ['r1', 'r2']);
	assert.equal(buildQuery(state), '?storyline=s1&block=b1&frame=f1&compare=r1%2Cr2');
});

test('without a storyline nothing else is kept', () => {
	assert.equal(buildQuery(parseRoute('?block=b1')), '');
	assert.equal(viewOf(parseRoute('')), 'list');
});

test('views', () => {
	assert.equal(viewOf(parseRoute('?storyline=s')), 'board');
	assert.equal(viewOf(parseRoute('?storyline=s&block=b')), 'block');
	assert.equal(viewOf(parseRoute('?storyline=s&block=b&compare=1,2')), 'block');
	assert.equal(viewOf(parseRoute('?storyline=s&animatic=1')), 'animatic');
	assert.equal(viewOf(parseRoute('?storyline=s&clip=c')), 'clip');
});

test('patching a different storyline resets the rest', () => {
	const state = parseRoute('?storyline=s&block=b&animatic=1');
	const next = applyPatch(state, { storyline: 't' });
	assert.equal(next.block, null);
	assert.equal(next.animatic, false);
	const closed = applyPatch(state, { block: null, animatic: null });
	assert.equal(closed.storyline, 's');
	assert.equal(closed.block, null);
	assert.equal(closed.animatic, false);
});
