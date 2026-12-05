// A tiny decoder-only transformer. The forward pass is written out explicitly so every intermediate
// value can be shown in the interface. Weights come from a seeded generator: the network is real,
// but untrained, so its predictions are a demonstration of the mechanics, not of language.

import {
  addMat,
  addRow,
  gelu,
  layerNorm,
  mat,
  matmul,
  rng,
  scale,
  setCols,
  sliceCols,
  softmax,
  softmaxRows,
  transpose,
  type Mat,
} from './tensor';

export interface Config {
  readonly vocab: number;
  readonly dModel: number;
  readonly heads: number;
  readonly layers: number;
  readonly ctx: number;
}

export interface Block {
  readonly ln1g: Mat;
  readonly ln1b: Mat;
  readonly wqkv: Mat;
  readonly wo: Mat;
  readonly ln2g: Mat;
  readonly ln2b: Mat;
  readonly w1: Mat;
  readonly b1: Mat;
  readonly w2: Mat;
  readonly b2: Mat;
}

export interface Weights {
  readonly config: Config;
  readonly tok: Mat;
  readonly pos: Mat;
  readonly blocks: readonly Block[];
  readonly lnfg: Mat;
  readonly lnfb: Mat;
}

export interface LayerTrace {
  /** attention[h] is a T×T matrix of weights; each row sums to 1 and is zero above the diagonal */
  readonly attention: readonly Mat[];
  /** output of the residual stream after attention (T×D) */
  readonly afterAttention: Mat;
  /** output of the residual stream after the feed-forward block (T×D) */
  readonly afterMlp: Mat;
}

export interface Trace {
  readonly embeddings: Mat;
  readonly layers: readonly LayerTrace[];
  readonly hidden: Mat;
  /** logits for the last position */
  readonly logits: Float64Array;
  readonly probs: Float64Array;
}

export const DEFAULT_CONFIG: Config = { vocab: 256, dModel: 32, heads: 4, layers: 2, ctx: 48 };

export function initWeights(config: Config, seed = 7): Weights {
  const r = rng(seed);
  const rand = (rows: number, cols: number, amp: number): Mat => {
    const d = new Float32Array(rows * cols);
    for (let i = 0; i < d.length; i++) d[i] = (r() * 2 - 1) * amp;
    return mat(rows, cols, d);
  };
  const ones = (cols: number): Mat => mat(1, cols, new Float32Array(cols).fill(1));
  const zeros = (cols: number): Mat => mat(1, cols);
  const { vocab, dModel, layers, ctx } = config;
  const blocks: Block[] = [];
  for (let l = 0; l < layers; l++) {
    blocks.push({
      ln1g: ones(dModel),
      ln1b: zeros(dModel),
      wqkv: rand(dModel, 3 * dModel, 0.25 / Math.sqrt(dModel)),
      wo: rand(dModel, dModel, 0.25 / Math.sqrt(dModel)),
      ln2g: ones(dModel),
      ln2b: zeros(dModel),
      w1: rand(dModel, 4 * dModel, 0.25 / Math.sqrt(dModel)),
      b1: zeros(4 * dModel),
      w2: rand(4 * dModel, dModel, 0.25 / Math.sqrt(4 * dModel)),
      b2: zeros(dModel),
    });
  }
  return {
    config,
    tok: rand(vocab, dModel, 0.5),
    pos: rand(ctx, dModel, 0.1),
    blocks,
    lnfg: ones(dModel),
    lnfb: zeros(dModel),
  };
}

function causalSoftmax(scores: Mat): Mat {
  const masked = mat(scores.rows, scores.cols);
  for (let i = 0; i < scores.rows; i++)
    for (let j = 0; j < scores.cols; j++)
      masked.data[i * scores.cols + j] = j > i ? -1e9 : (scores.data[i * scores.cols + j] ?? 0);
  return softmaxRows(masked);
}

/** Runs the network on a token sequence and returns every intermediate value. */
export function forward(w: Weights, tokens: readonly number[]): Trace {
  const { config } = w;
  const T = tokens.length;
  if (T === 0) throw new RangeError('empty input');
  if (T > config.ctx) throw new RangeError(`context is ${config.ctx} tokens, got ${T}`);
  const D = config.dModel;
  const H = config.heads;
  const dh = D / H;

  // Embedding: token vector plus position vector.
  let x = mat(T, D);
  for (let t = 0; t < T; t++) {
    const id = tokens[t] ?? 0;
    for (let j = 0; j < D; j++) x.data[t * D + j] = (w.tok.data[id * D + j] ?? 0) + (w.pos.data[t * D + j] ?? 0);
  }
  const embeddings = x;

  const layerTraces: LayerTrace[] = [];
  for (const b of w.blocks) {
    // Multi-head causal self-attention.
    const h1 = layerNorm(x, b.ln1g, b.ln1b);
    const qkv = matmul(h1, b.wqkv);
    const q = sliceCols(qkv, 0, D);
    const k = sliceCols(qkv, D, 2 * D);
    const v = sliceCols(qkv, 2 * D, 3 * D);
    const concat = mat(T, D);
    const attention: Mat[] = [];
    for (let head = 0; head < H; head++) {
      const qh = sliceCols(q, head * dh, (head + 1) * dh);
      const kh = sliceCols(k, head * dh, (head + 1) * dh);
      const vh = sliceCols(v, head * dh, (head + 1) * dh);
      const probs = causalSoftmax(scale(matmul(qh, transpose(kh)), 1 / Math.sqrt(dh)));
      attention.push(probs);
      setCols(concat, matmul(probs, vh), head * dh);
    }
    x = addMat(x, matmul(concat, b.wo));
    const afterAttention = x;

    // Feed-forward block.
    const h2 = layerNorm(x, b.ln2g, b.ln2b);
    const ff = matmul(gelu(addRow(matmul(h2, b.w1), b.b1)), b.w2);
    x = addRow(addMat(x, ff), b.b2);
    layerTraces.push({ attention, afterAttention, afterMlp: x });
  }

  const hidden = layerNorm(x, w.lnfg, w.lnfb);
  const last = mat(1, D, hidden.data.slice((T - 1) * D, T * D));
  // Output projection shares weights with the token embedding (weight tying).
  const logitsMat = matmul(last, transpose(w.tok));
  const logits = Float64Array.from(logitsMat.data);
  return { embeddings, layers: layerTraces, hidden, logits, probs: softmax(logits) };
}
