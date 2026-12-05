# Architecture

## Data flow

```
prompt text ──► tokenizer.encode ──► token ids (≤ ctx)
                                       │
                         model.forward (embedding → N blocks → unembedding)
                                       │
                         Trace: embeddings, attention per head, logits, probs
                                       │
              views: tokens · embedding bars · attention table · next-token bars
                                       │
         sampling.filter (temperature → top-k → top-p) → draw → append token
```

## Model

- Decoder-only transformer. Default configuration: vocabulary 256 (bytes) plus merges, model width 32, 4 heads, 2 layers, context 48.
- Pre-norm blocks: layer norm, causal multi-head self-attention, residual; layer norm, GELU feed-forward, residual.
- Output projection is tied to the token embedding.
- Weights come from a seeded generator (`initWeights(config, 7)`). They are deterministic and untrained.

## Tokenizer

- Base alphabet: the 256 bytes of the UTF-8 encoding. Merges are learned on the built-in corpus: the most frequent adjacent pair is merged, with ties broken by the smaller pair so the result is reproducible.
- Decoding concatenates bytes before decoding UTF-8, so characters split across tokens are restored exactly.

## Tests

| Layer              | What it checks                                                                                                |
| ------------------ | ------------------------------------------------------------------------------------------------------------- |
| Unit: tensor       | matmul against a naive reference, softmax stability, layer norm statistics, PRNG determinism                  |
| Unit: tokenizer    | round trip of emoji, CJK, combining marks and control characters; merges shorten text; determinism            |
| Unit: model        | determinism for a seed, causal attention (zero above the diagonal, rows sum to 1), trace shapes, input limits |
| Unit: sampling     | greedy, top-k, top-p, temperature, chi-square check of sampling frequencies                                   |
| Unit: i18n and lab | equal dictionary keys, prompt round trip, context trimming, greedy choice                                     |
| E2E                | boot without console errors, tokenization, sampling appends text, French switch persists, token selection     |

## Risks

- The model is not trained, so output text is not meaningful. The interface says so.
- Attention is recomputed for each step, which costs time on long prompts; the context is capped at 48 tokens.
