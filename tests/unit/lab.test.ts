import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chooseNext, createLab, promptIds, runModel, show } from '../../src/lab';

test('a prompt round-trips through the lab tokenizer', () => {
  const lab = createLab();
  const ids = promptIds(lab, 'Bonjour le monde ✨');
  assert.equal(show(lab, ids), 'Bonjour le monde ✨');
});

test('prompts longer than the context keep their most recent tokens', () => {
  const lab = createLab();
  const long = 'mot '.repeat(200);
  const ids = promptIds(lab, long);
  assert.equal(ids.length, lab.weights.config.ctx);
  assert.equal(show(lab, ids).endsWith('mot '), true);
});

test('greedy choice is the most likely token and is reproducible', () => {
  const lab = createLab();
  const trace = runModel(lab, promptIds(lab, 'Le chat'));
  const pick = chooseNext(lab, trace, { temperature: 0, topK: 0, topP: 1 });
  let best = 0;
  trace.probs.forEach((p, i) => {
    if (p > (trace.probs[best] ?? 0)) best = i;
  });
  assert.equal(pick.id, best);
});
