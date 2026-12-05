# Launch kit (drafts, never auto-posted)

Each block is a draft for a human to review and post by hand.

## One-line description

AI Inside: watch a tiny transformer read your text, step by step, from tokens to the next-token choice.

## Short post (English)

I built AI Inside, an open-source page that shows how a language model reads text: byte-pair tokens, embeddings, causal attention and sampling. It is an educational simulation with untrained weights, and the page says so. Live: https://evo-dev-solutions.netlify.app/ai-inside/ Code: https://github.com/evo-dev-solutions/ai-inside

## Short post (French)

J'ai publié AI Inside, une page open source qui montre comment un modèle de langage lit un texte : jetons, plongements, attention et échantillonnage. C'est une simulation pédagogique avec des poids non entraînés, et la page l'indique. En ligne : https://evo-dev-solutions.netlify.app/ai-inside/ Code : https://github.com/evo-dev-solutions/ai-inside

## Talking points

- Zero runtime dependencies; the maths is written by hand and unit-tested.
- Every intermediate value is visible: tokens, vectors, attention weights, probabilities.
- Honest about its limits: no training, no KV cache, short context.
