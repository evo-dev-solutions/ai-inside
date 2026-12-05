// Ties the pieces together: a tokenizer learned from the corpus, a model with seeded weights, and the sampler.

import { CORPUS } from './corpus';
import { decode, encode, train, type BpeModel } from './tokenizer';
import { DEFAULT_CONFIG, forward, initWeights, type Config, type Trace, type Weights } from './model';
import { draw, filter, sampler, type SamplingOptions } from './sampling';

export interface Lab {
  readonly bpe: BpeModel;
  readonly weights: Weights;
  readonly next: () => number;
}

export const MERGES = 80;

export function createLab(config: Config = DEFAULT_CONFIG, seed = 7): Lab {
  const bpe = train(CORPUS, MERGES);
  // The model vocabulary must cover every token id the tokenizer can produce.
  const vocab = Math.max(config.vocab, bpe.vocab.length);
  const weights = initWeights({ ...config, vocab }, seed);
  return { bpe, weights, next: sampler(seed + 1) };
}

/** Tokens for a prompt, cut to the context window from the left so the most recent text is kept. */
export function promptIds(lab: Lab, text: string): number[] {
  const ids = encode(lab.bpe, text);
  const ctx = lab.weights.config.ctx;
  return ids.length > ctx ? ids.slice(ids.length - ctx) : ids;
}

export function runModel(lab: Lab, ids: readonly number[]): Trace {
  return forward(lab.weights, ids.length > lab.weights.config.ctx ? ids.slice(-lab.weights.config.ctx) : ids);
}

/** Chooses the next token with the given sampling options. Returns the token id and the distribution it came from. */
export function chooseNext(lab: Lab, trace: Trace, opts: SamplingOptions): { id: number; probs: Float64Array } {
  const probs = filter(trace.logits, opts);
  return { id: draw(probs, lab.next()), probs };
}

export function show(lab: Lab, ids: readonly number[]): string {
  return decode(lab.bpe, ids);
}
