// English is the default. French is available with ?lang=fr, from the switch, or from the saved choice.

export type Lang = 'en' | 'fr';

const DICTS: Record<Lang, Record<string, string>> = {
  en: {
    title: 'AI Inside',
    tagline: 'How a language model reads your text and picks the next token.',
    notice:
      'Educational simulation. The weights are seeded and untrained, so the predictions show the mechanics, not good language.',
    stepTokens: '1 · Tokens',
    stepTokensHelp: 'Your text is split into byte-pair tokens. Each chip is one token and its id.',
    prompt: 'Your text',
    promptPlaceholder: 'Type a sentence…',
    stepEmbed: '2 · Embedding',
    stepEmbedHelp: 'Each token becomes a vector of numbers. Here are the first dimensions of the selected token.',
    selectToken: 'Token',
    stepAttn: '3 · Attention',
    stepAttnHelp: 'Each row is a position that looks back at the positions on its left. Darker cells get more weight.',
    layer: 'Layer',
    head: 'Head',
    stepNext: '4 · Next token',
    stepNextHelp: 'The network scores every token in the vocabulary. Sampling turns those scores into one choice.',
    temperature: 'Temperature',
    topK: 'Top-k',
    topP: 'Top-p',
    sample: 'Sample next token',
    reset: 'Reset prompt',
    chosen: 'Chosen',
    probability: 'probability',
    realOutput: 'Model output (untrained weights)',
    langSwitch: 'FR',
    langLabel: 'Language',
    noTokens: 'Type something to see tokens.',
    rows: 'query',
    cols: 'key',
  },
  fr: {
    title: 'AI Inside',
    tagline: 'Comment un modèle de langage lit votre texte et choisit le jeton suivant.',
    notice:
      'Simulation pédagogique. Les poids sont fixés par une graine et non entraînés : les prédictions montrent le mécanisme, pas une bonne langue.',
    stepTokens: '1 · Jetons',
    stepTokensHelp: 'Votre texte est découpé en jetons (paires d octets). Chaque pastille est un jeton et son identifiant.',
    prompt: 'Votre texte',
    promptPlaceholder: 'Tapez une phrase…',
    stepEmbed: '2 · Plongement',
    stepEmbedHelp: 'Chaque jeton devient un vecteur de nombres. Voici les premières dimensions du jeton choisi.',
    selectToken: 'Jeton',
    stepAttn: '3 · Attention',
    stepAttnHelp: 'Chaque ligne est une position qui regarde les positions à sa gauche. Les cases foncées pèsent davantage.',
    layer: 'Couche',
    head: 'Tête',
    stepNext: '4 · Jeton suivant',
    stepNextHelp: 'Le réseau note chaque jeton du vocabulaire. L échantillonnage transforme ces notes en un choix.',
    temperature: 'Température',
    topK: 'Top-k',
    topP: 'Top-p',
    sample: 'Échantillonner le jeton suivant',
    reset: 'Réinitialiser',
    chosen: 'Choisi',
    probability: 'probabilité',
    realOutput: 'Sortie du modèle (poids non entraînés)',
    langSwitch: 'EN',
    langLabel: 'Langue',
    noTokens: 'Tapez du texte pour voir les jetons.',
    rows: 'requête',
    cols: 'clé',
  },
};

const KEY = 'ai-inside:lang';
let current: Lang = 'en';
const listeners: Array<() => void> = [];

export function detectLang(search = location.search, stored = safeGet()): Lang {
  const q = new URLSearchParams(search).get('lang');
  if (q === 'fr' || q === 'en') return q;
  if (stored === 'fr' || stored === 'en') return stored;
  return 'en';
}

function safeGet(): string | null {
  try {
    return localStorage.getItem(KEY);
  } catch {
    return null;
  }
}

export function setLang(lang: Lang): void {
  current = lang;
  try {
    localStorage.setItem(KEY, lang);
  } catch {
    // storage may be blocked; the choice then lasts for this page only
  }
  document.documentElement.lang = lang;
  listeners.forEach((fn) => fn());
}

export function lang(): Lang {
  return current;
}

export function onLang(fn: () => void): void {
  listeners.push(fn);
}

export function t(key: string): string {
  return DICTS[current][key] ?? DICTS.en[key] ?? key;
}

/** Translates every element with data-i18n (text) and data-i18n-attr="attr:key" (attribute). */
export function applyStatic(root: ParentNode = document): void {
  root.querySelectorAll<HTMLElement>('[data-i18n]').forEach((el) => {
    el.textContent = t(el.dataset['i18n'] ?? '');
  });
  root.querySelectorAll<HTMLElement>('[data-i18n-attr]').forEach((el) => {
    for (const pair of (el.dataset['i18nAttr'] ?? '').split(';')) {
      const [attr, key] = pair.split(':');
      if (attr && key) el.setAttribute(attr, t(key));
    }
  });
}

export function fmtPct(p: number): string {
  return new Intl.NumberFormat(current === 'fr' ? 'fr-FR' : 'en-US', { style: 'percent', maximumFractionDigits: 1 }).format(p);
}

/** Dictionary keys are identical in both languages; the unit tests check it. */
export const KEYS = Object.keys(DICTS.en);
export const DICT_FOR_TESTS = DICTS;
