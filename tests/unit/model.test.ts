import { test } from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_CONFIG, forward, initWeights } from '../../src/model';

const config = { vocab: 256, dModel: 16, heads: 2, layers: 2, ctx: 12 };

test('forward pass is deterministic for a given seed', () => {
  const a = forward(initWeights(config, 5), [104, 105, 33]);
  const b = forward(initWeights(config, 5), [104, 105, 33]);
  assert.deepEqual(Array.from(a.logits), Array.from(b.logits));
});

test('different seeds give different predictions', () => {
  const a = forward(initWeights(config, 1), [1, 2, 3]);
  const b = forward(initWeights(config, 2), [1, 2, 3]);
  assert.notDeepEqual(Array.from(a.logits), Array.from(b.logits));
});

test('attention rows sum to one and ignore future positions', () => {
  const t = forward(initWeights(config, 9), [10, 20, 30, 40, 50]);
  for (const layer of t.layers) {
    for (const head of layer.attention) {
      const T = head.rows;
      for (let i = 0; i < T; i++) {
        let sum = 0;
        for (let j = 0; j < T; j++) {
          const p = head.data[i * T + j] ?? 0;
          sum += p;
          if (j > i) assert.ok(p < 1e-6, `future attention at row ${i}, col ${j}`);
        }
        assert.ok(Math.abs(sum - 1) < 1e-5);
      }
    }
  }
});

test('probabilities sum to one and there is one logit per vocabulary entry', () => {
  const t = forward(initWeights(config, 3), [1]);
  assert.equal(t.logits.length, config.vocab);
  assert.ok(Math.abs(t.probs.reduce((a, b) => a + b, 0) - 1) < 1e-9);
});

test('shape of the trace matches the configuration', () => {
  const t = forward(initWeights(config, 4), [1, 2, 3, 4]);
  assert.equal(t.layers.length, config.layers);
  assert.equal(t.layers[0]?.attention.length, config.heads);
  assert.equal(t.embeddings.rows, 4);
  assert.equal(t.embeddings.cols, config.dModel);
});

test('rejects empty input and input longer than the context', () => {
  const w = initWeights(config);
  assert.throws(() => forward(w, []), RangeError);
  assert.throws(() => forward(w, Array(config.ctx + 1).fill(1)), RangeError);
});

test('default configuration is usable', () => {
  const t = forward(initWeights(DEFAULT_CONFIG), [72, 105]);
  assert.equal(t.logits.length, 256);
});
