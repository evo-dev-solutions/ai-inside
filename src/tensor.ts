// Minimal dense matrix maths on Float32Array. No dependencies, no hidden allocation tricks.

export interface Mat {
  readonly rows: number;
  readonly cols: number;
  readonly data: Float32Array;
}

export function mat(rows: number, cols: number, data?: Float32Array): Mat {
  const d = data ?? new Float32Array(rows * cols);
  if (d.length !== rows * cols) throw new RangeError(`expected ${rows * cols} values, got ${d.length}`);
  return { rows, cols, data: d };
}

export function at(m: Mat, r: number, c: number): number {
  return m.data[r * m.cols + c] ?? 0;
}

/** C = A · B. */
export function matmul(a: Mat, b: Mat): Mat {
  if (a.cols !== b.rows) throw new RangeError(`shape mismatch ${a.rows}x${a.cols} · ${b.rows}x${b.cols}`);
  const out = mat(a.rows, b.cols);
  for (let i = 0; i < a.rows; i++) {
    for (let k = 0; k < a.cols; k++) {
      const aik = a.data[i * a.cols + k] ?? 0;
      if (aik === 0) continue;
      for (let j = 0; j < b.cols; j++) {
        out.data[i * b.cols + j] = (out.data[i * b.cols + j] ?? 0) + aik * (b.data[k * b.cols + j] ?? 0);
      }
    }
  }
  return out;
}

export function transpose(a: Mat): Mat {
  const out = mat(a.cols, a.rows);
  for (let i = 0; i < a.rows; i++) for (let j = 0; j < a.cols; j++) out.data[j * a.rows + i] = a.data[i * a.cols + j] ?? 0;
  return out;
}

export function addMat(a: Mat, b: Mat): Mat {
  if (a.rows !== b.rows || a.cols !== b.cols) throw new RangeError('shape mismatch in add');
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < out.data.length; i++) out.data[i] = (a.data[i] ?? 0) + (b.data[i] ?? 0);
  return out;
}

/** Adds a row vector (1 × cols) to every row of a. */
export function addRow(a: Mat, bias: Mat): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < a.rows; i++)
    for (let j = 0; j < a.cols; j++) out.data[i * a.cols + j] = (a.data[i * a.cols + j] ?? 0) + (bias.data[j] ?? 0);
  return out;
}

/** Numerically stable softmax applied to each row. */
export function softmaxRows(a: Mat): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < a.rows; i++) {
    let max = -Infinity;
    for (let j = 0; j < a.cols; j++) max = Math.max(max, a.data[i * a.cols + j] ?? 0);
    let sum = 0;
    for (let j = 0; j < a.cols; j++) {
      const e = Math.exp((a.data[i * a.cols + j] ?? 0) - max);
      out.data[i * a.cols + j] = e;
      sum += e;
    }
    for (let j = 0; j < a.cols; j++) out.data[i * a.cols + j] = (out.data[i * a.cols + j] ?? 0) / sum;
  }
  return out;
}

/** Softmax over a plain vector. */
export function softmax(v: ArrayLike<number>): Float64Array {
  const out = new Float64Array(v.length);
  let max = -Infinity;
  for (let i = 0; i < v.length; i++) max = Math.max(max, v[i] ?? 0);
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    const e = Math.exp((v[i] ?? 0) - max);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < out.length; i++) out[i] = (out[i] ?? 0) / sum;
  return out;
}

/** Layer normalisation per row, with learned gain and bias (vectors of length cols). */
export function layerNorm(a: Mat, gain: Mat, bias: Mat, eps = 1e-5): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < a.rows; i++) {
    let mean = 0;
    for (let j = 0; j < a.cols; j++) mean += a.data[i * a.cols + j] ?? 0;
    mean /= a.cols;
    let variance = 0;
    for (let j = 0; j < a.cols; j++) {
      const d = (a.data[i * a.cols + j] ?? 0) - mean;
      variance += d * d;
    }
    const inv = 1 / Math.sqrt(variance / a.cols + eps);
    for (let j = 0; j < a.cols; j++) {
      const x = ((a.data[i * a.cols + j] ?? 0) - mean) * inv;
      out.data[i * a.cols + j] = x * (gain.data[j] ?? 1) + (bias.data[j] ?? 0);
    }
  }
  return out;
}

/** GELU, tanh approximation. */
export function gelu(a: Mat): Mat {
  const out = mat(a.rows, a.cols);
  const k = Math.sqrt(2 / Math.PI);
  for (let i = 0; i < a.data.length; i++) {
    const x = a.data[i] ?? 0;
    out.data[i] = 0.5 * x * (1 + Math.tanh(k * (x + 0.044715 * x * x * x)));
  }
  return out;
}

/** Columns [from, to) of a matrix, copied. */
export function sliceCols(a: Mat, from: number, to: number): Mat {
  const width = to - from;
  const out = mat(a.rows, width);
  for (let i = 0; i < a.rows; i++) for (let j = 0; j < width; j++) out.data[i * width + j] = a.data[i * a.cols + from + j] ?? 0;
  return out;
}

/** Writes block into a at column offset. */
export function setCols(a: Mat, block: Mat, offset: number): void {
  for (let i = 0; i < block.rows; i++)
    for (let j = 0; j < block.cols; j++) a.data[i * a.cols + offset + j] = block.data[i * block.cols + j] ?? 0;
}

/** Scales every element. */
export function scale(a: Mat, s: number): Mat {
  const out = mat(a.rows, a.cols);
  for (let i = 0; i < a.data.length; i++) out.data[i] = (a.data[i] ?? 0) * s;
  return out;
}

/** Deterministic PRNG (mulberry32). Returns floats in [0, 1). */
export function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
