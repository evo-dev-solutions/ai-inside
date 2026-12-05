// Turning a probability distribution into one chosen token.

import { rng } from './tensor';

export interface SamplingOptions {
  /** 0 means greedy; values above 1 flatten the distribution */
  readonly temperature: number;
  /** keep only the k most likely tokens (0 = no limit) */
  readonly topK: number;
  /** keep the smallest set whose probability reaches p (1 = no limit) */
  readonly topP: number;
}

/** Applies temperature, then top-k, then top-p, and returns the renormalised distribution. */
export function filter(logits: ArrayLike<number>, opts: SamplingOptions): Float64Array {
  const n = logits.length;
  const out = new Float64Array(n);
  if (opts.temperature <= 0) {
    let best = 0;
    for (let i = 1; i < n; i++) if ((logits[i] ?? 0) > (logits[best] ?? 0)) best = i;
    out[best] = 1;
    return out;
  }
  let max = -Infinity;
  for (let i = 0; i < n; i++) max = Math.max(max, (logits[i] ?? 0) / opts.temperature);
  let total = 0;
  for (let i = 0; i < n; i++) {
    out[i] = Math.exp((logits[i] ?? 0) / opts.temperature - max);
    total += out[i] ?? 0;
  }
  for (let i = 0; i < n; i++) out[i] = (out[i] ?? 0) / total;

  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => (out[b] ?? 0) - (out[a] ?? 0) || a - b);
  const keep = new Uint8Array(n);
  let cumulative = 0;
  for (let rank = 0; rank < n; rank++) {
    const i = order[rank] ?? 0;
    if (opts.topK > 0 && rank >= opts.topK) break;
    if (opts.topP < 1 && cumulative >= opts.topP) break;
    keep[i] = 1;
    cumulative += out[i] ?? 0;
  }
  let kept = 0;
  for (let i = 0; i < n; i++) if (keep[i]) kept += out[i] ?? 0;
  for (let i = 0; i < n; i++) out[i] = keep[i] ? (out[i] ?? 0) / kept : 0;
  return out;
}

/** Draws an index from a distribution with a uniform random number in [0, 1). */
export function draw(probs: ArrayLike<number>, u: number): number {
  let acc = 0;
  let last = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = probs[i] ?? 0;
    if (p <= 0) continue;
    acc += p;
    last = i;
    if (u < acc) return i;
  }
  return last;
}

/** Seeded sampler: same seed and same inputs give the same token. */
export function sampler(seed: number): () => number {
  return rng(seed);
}
