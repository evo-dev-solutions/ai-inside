// Text used to learn the byte-pair merges shown in the tokenizer step. It is small on purpose: it is read at load time.
export const CORPUS = [
  'Language models read text as tokens. A token is often a common piece of a word, such as "ing" or "the".',
  'The model looks at the tokens so far and guesses which token comes next. It does this again and again.',
  'Attention lets each position look back at earlier positions and decide which ones matter for the guess.',
  'Embeddings turn each token into a list of numbers. Similar tokens tend to end up with similar lists.',
  'Temperature makes the guesses bolder or more careful. A low temperature picks the most likely token.',
  'Les modèles de langage lisent le texte sous forme de morceaux appelés jetons. Chaque jeton a un identifiant.',
  'Le modèle regarde les jetons déjà écrits et calcule une probabilité pour chaque jeton possible.',
  'L attention permet à chaque position de regarder les positions précédentes et de choisir celles qui comptent.',
  'Une phrase simple : le chat dort sur le tapis, et le chien joue dans le jardin avec les enfants.',
  'Le ciel est bleu et la mer est grande. Les oiseaux chantent le matin, et les arbres sont verts.',
  'The quick brown fox jumps over the lazy dog. Numbers like 1, 2, 3 and 42 are tokens too.',
  'Code examples: const x = 1; function add(a, b) { return a + b; } and for (let i = 0; i < n; i++).',
].join('\n');
