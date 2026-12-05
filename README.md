# AI Inside

[![CI](https://github.com/evo-dev-solutions/ai-inside/actions/workflows/ci.yml/badge.svg)](https://github.com/evo-dev-solutions/ai-inside/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178c6.svg)](tsconfig.json)
[![Zero runtime dependencies](https://img.shields.io/badge/runtime%20dependencies-0-brightgreen.svg)](package.json)

**AI Inside shows, step by step, how a language model reads your text and picks the next token**: byte-pair tokens, embeddings, multi-head causal attention and sampling with temperature, top-k and top-p. Everything runs in your browser with a tiny transformer written from scratch in TypeScript.

> This is an educational simulation. The network's weights are generated from a fixed seed and are **not trained**, so its predictions demonstrate the mechanics, not good language.

Live demo: <https://evo-dev-solutions.netlify.app/ai-inside/> (English by default, French via the **FR** button or `?lang=fr`).

![AI Inside in English](docs/screenshots/desktop.png)

![AI Inside in French](docs/screenshots/desktop-fr.png)

## What you can see

1. **Tokens.** Your text is encoded as UTF-8 bytes and merged with byte-pair encoding learned from a small built-in corpus. Click a token to select it.
2. **Embedding.** The selected token's vector (token embedding plus position) shown dimension by dimension.
3. **Attention.** A causal attention matrix for any layer and head. Each row sums to 1 and cells above the diagonal are zero.
4. **Next token.** The ten most likely tokens with their probabilities. Sample one, and it is appended to the text; temperature, top-k and top-p change the distribution.

## Quick start

```bash
npm ci
npm run dev        # watch build into dist/
npm run build      # production build
npm test           # unit tests (node:test)
npm run test:e2e   # browser tests (Playwright; set CHROME_PATH to use a local Chrome)
npm run check      # typecheck, lint, unit tests, build, e2e
```

Serve `dist/` with any static server. The app has no runtime dependencies and makes no network requests.

## Design

| Part      | File                         | Notes                                                                         |
| --------- | ---------------------------- | ----------------------------------------------------------------------------- |
| Tensors   | `src/tensor.ts`              | matmul, softmax, layer norm, GELU on `Float32Array`; seeded PRNG              |
| Tokenizer | `src/tokenizer.ts`           | byte-level BPE; every string round-trips, including emoji and combining marks |
| Model     | `src/model.ts`               | decoder-only transformer with explicit forward pass and a full trace          |
| Sampling  | `src/sampling.ts`            | temperature, top-k, top-p, greedy, seeded draw                                |
| Lab       | `src/lab.ts`                 | learns merges from `src/corpus.ts` at load and wires the pieces together      |
| Interface | `src/main.ts`, `src/i18n.ts` | four steps; all text is set with `textContent`                                |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the data flow and the test plan.

## Limits

- The model is untrained by design. Predictions are deterministic for a given prompt and seed, and they are not meaningful text.
- The tokenizer is trained on a few kilobytes of text at page load (80 merges). It is a real algorithm on a small corpus, not a production vocabulary.
- Attention is recomputed for the whole prompt at each step (no KV cache), which keeps the code readable.

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) and run `npm run check` first. Security reports: see [SECURITY.md](SECURITY.md).

## Licence

MIT. See [LICENSE](LICENSE).

Open source by Evo Dev Solutions: Engineering the extraordinary.
