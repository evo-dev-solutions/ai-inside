import { test } from 'node:test';
import assert from 'node:assert/strict';
import { addRow, layerNorm, mat, matmul, rng, softmax, softmaxRows, transpose } from '../../src/tensor';

function naive(
  a: { rows: number; cols: number; data: Float32Array },
  b: { rows: number; cols: number; data: Float32Array },
): number[] {
  const out: number[] = [];
  for (let i = 0; i < a.rows; i++)
    for (let j = 0; j < b.cols; j++) {
      let s = 0;
      for (let k = 0; k < a.cols; k++) s += (a.data[i * a.cols + k] ?? 0) * (b.data[k * b.cols + j] ?? 0);
      out.push(s);
    }
  return out;
}

test('matmul agrees with a naive reference on random matrices', () => {
  const r = rng(3);
  const fill = (rows: number, cols: number) =>
    mat(
      rows,
      cols,
      Float32Array.from({ length: rows * cols }, () => r() * 2 - 1),
    );
  for (const [m, k, n] of [
    [1, 1, 1],
    [3, 4, 5],
    [7, 2, 6],
  ] as const) {
    const a = fill(m, k);
    const b = fill(k, n);
    const got = matmul(a, b).data;
    const want = naive(a, b);
    got.forEach((v, i) => assert.ok(Math.abs(v - (want[i] ?? 0)) < 1e-5));
  }
});

test('matmul rejects mismatched shapes', () => {
  assert.throws(() => matmul(mat(2, 3), mat(2, 3)), RangeError);
});

test('softmax sums to one and is stable for large inputs', () => {
  const p = softmax([1000, 1001, 999]);
  const sum = p.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-12);
  assert.ok(p.every((x) => Number.isFinite(x)));
});

test('softmaxRows: every row sums to one', () => {
  const m = softmaxRows(
    mat(
      3,
      4,
      Float32Array.from({ length: 12 }, (_, i) => i * 0.3 - 1),
    ),
  );
  for (let i = 0; i < 3; i++) {
    let s = 0;
    for (let j = 0; j < 4; j++) s += m.data[i * 4 + j] ?? 0;
    assert.ok(Math.abs(s - 1) < 1e-6);
  }
});

test('transpose twice is the identity', () => {
  const a = mat(2, 3, Float32Array.from([1, 2, 3, 4, 5, 6]));
  assert.deepEqual(Array.from(transpose(transpose(a)).data), Array.from(a.data));
});

test('layerNorm gives zero mean and unit variance per row', () => {
  const x = mat(1, 4, Float32Array.from([1, 2, 3, 10]));
  const y = layerNorm(x, mat(1, 4, new Float32Array(4).fill(1)), mat(1, 4));
  const mean = Array.from(y.data).reduce((a, b) => a + b, 0) / 4;
  const variance = Array.from(y.data).reduce((a, b) => a + (b - mean) ** 2, 0) / 4;
  assert.ok(Math.abs(mean) < 1e-5);
  assert.ok(Math.abs(variance - 1) < 1e-3);
});

test('addRow broadcasts the bias across rows', () => {
  const y = addRow(mat(2, 2, Float32Array.from([1, 1, 2, 2])), mat(1, 2, Float32Array.from([10, 20])));
  assert.deepEqual(Array.from(y.data), [11, 21, 12, 22]);
});

test('rng is deterministic for a seed and stays in [0, 1)', () => {
  const a = rng(42);
  const b = rng(42);
  for (let i = 0; i < 100; i++) {
    const x = a();
    assert.equal(x, b());
    assert.ok(x >= 0 && x < 1);
  }
});
