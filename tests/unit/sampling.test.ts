import { test } from 'node:test';
import assert from 'node:assert/strict';
import { draw, filter, sampler } from '../../src/sampling';

const logits = [2, 1, 0.5, -1];
const open = { temperature: 1, topK: 0, topP: 1 };

test('greedy picks the argmax', () => {
  const p = filter(logits, { ...open, temperature: 0 });
  assert.deepEqual(Array.from(p), [1, 0, 0, 0]);
});

test('top-k keeps exactly k tokens and renormalises', () => {
  const p = filter(logits, { ...open, topK: 2 });
  assert.equal(p.filter((x) => x > 0).length, 2);
  assert.ok(Math.abs(p.reduce((a, b) => a + b, 0) - 1) < 1e-9);
});

test('top-p keeps the smallest nucleus that reaches p', () => {
  const full = filter(logits, open);
  const p = filter(logits, { ...open, topP: 0.5 });
  const kept = p.filter((x) => x > 0).length;
  assert.ok(kept >= 1 && kept < 4);
  const mass = Array.from(full)
    .sort((a, b) => b - a)
    .slice(0, kept)
    .reduce((a, b) => a + b, 0);
  assert.ok(mass >= 0.5);
});

test('higher temperature flattens the distribution', () => {
  const cold = filter(logits, { ...open, temperature: 0.5 });
  const hot = filter(logits, { ...open, temperature: 2 });
  assert.ok((cold[0] ?? 0) > (hot[0] ?? 0));
});

test('sampling frequencies match the distribution (seeded, large sample)', () => {
  const probs = filter([Math.log(0.6), Math.log(0.3), Math.log(0.1)], open);
  const next = sampler(11);
  const counts = [0, 0, 0];
  const n = 20000;
  for (let i = 0; i < n; i++) {
    const k = draw(probs, next());
    counts[k] = (counts[k] ?? 0) + 1;
  }
  const expected = [0.6, 0.3, 0.1];
  let chi2 = 0;
  counts.forEach((c, i) => {
    chi2 += (c - n * (expected[i] ?? 0)) ** 2 / (n * (expected[i] ?? 1));
  });
  // chi-square with 2 degrees of freedom: the 99.9th percentile is about 13.8
  assert.ok(chi2 < 13.8, `chi2 = ${chi2.toFixed(2)}`);
});

test('draw never returns a token with zero probability', () => {
  const probs = new Float64Array([0, 1, 0]);
  for (const u of [0, 0.3, 0.999]) assert.equal(draw(probs, u), 1);
});
