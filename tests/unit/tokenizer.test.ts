import { test } from 'node:test';
import assert from 'node:assert/strict';
import { decode, encode, tokenLabel, train } from '../../src/tokenizer';

const corpus = 'the cat sat on the mat. the cat ate the rat. le chat dort sur le tapis.'.repeat(4);

test('round-trips arbitrary unicode, including emoji and combining marks', () => {
  const model = train(corpus, 40);
  for (const s of ['', 'hello', 'héllo wörld', '日本語のテキスト', '😀🚀 mixed ∑ text', 'é', 'line\nbreak\ttab']) {
    assert.equal(decode(model, encode(model, s)), s);
  }
});

test('merges shorten the encoding of the training text', () => {
  const plain = train(corpus, 0);
  const merged = train(corpus, 40);
  assert.ok(encode(merged, corpus).length < encode(plain, corpus).length);
});

test('training is deterministic', () => {
  const a = train(corpus, 30);
  const b = train(corpus, 30);
  assert.deepEqual(a.merges, b.merges);
});

test('every merge id is a fresh vocabulary entry built from its parts', () => {
  const model = train(corpus, 20);
  model.merges.forEach((m, i) => {
    assert.equal(m.id, 256 + i);
    const expected = [...(model.vocab[m.left] ?? []), ...(model.vocab[m.right] ?? [])];
    assert.deepEqual(Array.from(model.vocab[m.id] ?? []), expected);
  });
});

test('tokenLabel shows partial UTF-8 bytes as hex', () => {
  const model = train('', 0);
  assert.equal(tokenLabel(model, 0xc3), '\\xc3');
  assert.equal(tokenLabel(model, 0x20), '·');
});
