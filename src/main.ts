// Interface: four steps (tokens, embedding, attention, next token). All text is set with textContent.

import { applyStatic, detectLang, fmtPct, lang, onLang, setLang, t } from './i18n';
import { createLab, chooseNext, promptIds, runModel, show, type Lab } from './lab';
import { tokenLabel } from './tokenizer';
import type { Trace } from './model';
import type { SamplingOptions } from './sampling';

interface State {
  lab: Lab;
  ids: number[];
  trace: Trace;
  layer: number;
  head: number;
  token: number;
  opts: SamplingOptions;
  lastChosen: number | null;
}

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing #${id}`);
  return el as T;
};

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className?: string, text?: string): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

let state: State;

/** Placeholder trace used while there is no prompt; no view reads it when there are no tokens. */
const emptyTrace: Trace = {
  embeddings: { rows: 0, cols: 0, data: new Float32Array(0) },
  layers: [],
  hidden: { rows: 0, cols: 0, data: new Float32Array(0) },
  logits: new Float64Array(0),
  probs: new Float64Array(0),
};

function fresh(text: string): void {
  const ids = promptIds(state.lab, text);
  state.ids = ids;
  state.trace = ids.length > 0 ? runModel(state.lab, ids) : emptyTrace;
  state.token = Math.max(0, ids.length - 1);
  state.lastChosen = null;
  render();
}

function renderTokens(): void {
  const box = $('tokens');
  box.replaceChildren();
  if (state.ids.length === 0) {
    box.append(el('p', 'muted', t('noTokens')));
    return;
  }
  state.ids.forEach((id, i) => {
    const chip = el('button', 'chip' + (i === state.token ? ' chip-on' : '') + (i === state.lastChosen ? ' chip-new' : ''));
    chip.type = 'button';
    chip.setAttribute('aria-pressed', String(i === state.token));
    chip.title = `#${i} · id ${id}`;
    chip.append(el('span', 'chip-text', tokenLabel(state.lab.bpe, id)), el('span', 'chip-id', String(id)));
    chip.addEventListener('click', () => {
      state.token = i;
      render();
    });
    box.append(chip);
  });
}

function renderEmbedding(): void {
  const box = $('embedding');
  box.replaceChildren();
  const D = state.trace.embeddings.cols;
  const row = state.token;
  const dims = Math.min(12, D);
  for (let j = 0; j < dims; j++) {
    const v = state.trace.embeddings.data[row * D + j] ?? 0;
    const line = el('div', 'bar-row');
    line.append(el('span', 'bar-label', `d${j}`));
    const track = el('span', 'bar-track');
    const fill = el('span', v >= 0 ? 'bar-fill pos' : 'bar-fill neg');
    fill.style.width = `${Math.min(100, Math.abs(v) * 100)}%`;
    track.append(fill);
    line.append(track, el('span', 'bar-value', v.toFixed(3)));
    box.append(line);
  }
}

function renderAttention(): void {
  const box = $('attention');
  box.replaceChildren();
  const layer = state.trace.layers[state.layer];
  const head = layer?.attention[state.head];
  if (!head) return;
  const T = head.rows;
  const labels = state.ids.slice(-T).map((id) => tokenLabel(state.lab.bpe, id));
  const table = el('table', 'attn');
  table.setAttribute('aria-label', `${t('stepAttn')} ${state.layer + 1}.${state.head + 1}`);
  const head0 = el('tr');
  head0.append(el('th', '', ''));
  labels.forEach((l) => head0.append(el('th', 'attn-col', l)));
  table.append(head0);
  for (let i = 0; i < T; i++) {
    const tr = el('tr');
    tr.append(el('th', 'attn-row', labels[i] ?? ''));
    for (let j = 0; j < T; j++) {
      const p = head.data[i * T + j] ?? 0;
      const td = el('td', 'attn-cell', p >= 0.005 ? p.toFixed(2) : '');
      td.style.background = `rgba(37, 99, 235, ${Math.min(0.92, p * 1.1).toFixed(3)})`;
      td.style.color = p > 0.5 ? '#fff' : 'inherit';
      td.title = `${labels[i]} → ${labels[j]}: ${fmtPct(p)}`;
      tr.append(td);
    }
    table.append(tr);
  }
  box.append(table);
}

function renderNext(): void {
  const box = $('next');
  box.replaceChildren();
  const order =
    state.ids.length === 0
      ? []
      : Array.from(state.trace.probs, (p, id) => ({ id, p }))
          .sort((a, b) => b.p - a.p || a.id - b.id)
          .slice(0, 10);
  for (const { id, p } of order) {
    const line = el('div', 'bar-row');
    line.append(el('span', 'bar-label bar-token', tokenLabel(state.lab.bpe, id)));
    const track = el('span', 'bar-track');
    const fill = el('span', 'bar-fill pos');
    fill.style.width = `${(p * 100).toFixed(2)}%`;
    track.append(fill);
    line.append(track, el('span', 'bar-value', fmtPct(p)));
    box.append(line);
  }
  const out = $('continuation');
  out.textContent = show(state.lab, state.ids);
  const info = $('chosen');
  info.textContent = state.lastChosen === null ? '' : `${t('chosen')}: ${tokenLabel(state.lab.bpe, state.lastChosen)}`;
}

function sampleNext(): void {
  if (state.ids.length === 0) return;
  if (state.ids.length >= state.lab.weights.config.ctx) {
    state.ids = state.ids.slice(1);
  }
  const { id } = chooseNext(state.lab, state.trace, state.opts);
  state.ids.push(id);
  state.lastChosen = id;
  state.trace = runModel(state.lab, state.ids);
  state.token = state.ids.length - 1;
  render();
}

function syncControls(): void {
  const cfg = state.lab.weights.config;
  $<HTMLSelectElement>('layer').replaceChildren(
    ...Array.from({ length: cfg.layers }, (_, i) => new Option(String(i + 1), String(i))),
  );
  $<HTMLSelectElement>('layer').value = String(state.layer);
  $<HTMLSelectElement>('head').replaceChildren(
    ...Array.from({ length: cfg.heads }, (_, i) => new Option(String(i + 1), String(i))),
  );
  $<HTMLSelectElement>('head').value = String(state.head);
  $<HTMLOutputElement>('temperature-out').textContent = state.opts.temperature.toFixed(2);
  $<HTMLOutputElement>('topk-out').textContent = state.opts.topK === 0 ? '∞' : String(state.opts.topK);
  $<HTMLOutputElement>('topp-out').textContent = state.opts.topP.toFixed(2);
}

function render(): void {
  syncControls();
  renderTokens();
  renderEmbedding();
  renderAttention();
  renderNext();
}

function bindControls(): void {
  $<HTMLTextAreaElement>('prompt').addEventListener('input', (e) => fresh((e.target as HTMLTextAreaElement).value));
  $<HTMLSelectElement>('layer').addEventListener('change', (e) => {
    state.layer = Number((e.target as HTMLSelectElement).value);
    render();
  });
  $<HTMLSelectElement>('head').addEventListener('change', (e) => {
    state.head = Number((e.target as HTMLSelectElement).value);
    render();
  });
  $<HTMLInputElement>('temperature').addEventListener('input', (e) => {
    state.opts = { ...state.opts, temperature: Number((e.target as HTMLInputElement).value) };
    render();
  });
  $<HTMLInputElement>('topk').addEventListener('input', (e) => {
    state.opts = { ...state.opts, topK: Number((e.target as HTMLInputElement).value) };
    render();
  });
  $<HTMLInputElement>('topp').addEventListener('input', (e) => {
    state.opts = { ...state.opts, topP: Number((e.target as HTMLInputElement).value) };
    render();
  });
  $('sample').addEventListener('click', sampleNext);
  $('reset').addEventListener('click', () => {
    $<HTMLTextAreaElement>('prompt').value = $<HTMLTextAreaElement>('prompt').defaultValue;
    fresh($<HTMLTextAreaElement>('prompt').value);
  });
  $('lang').addEventListener('click', () => setLang(lang() === 'en' ? 'fr' : 'en'));
}

function boot(): void {
  setLang(detectLang());
  const lab = createLab();
  state = {
    lab,
    ids: [],
    trace: emptyTrace,
    layer: 0,
    head: 0,
    token: 0,
    opts: { temperature: 0.8, topK: 40, topP: 0.95 },
    lastChosen: null,
  };
  applyStatic();
  onLang(() => {
    applyStatic();
    render();
  });
  bindControls();
  fresh($<HTMLTextAreaElement>('prompt').value);
  document.body.dataset['ready'] = 'true';
}

boot();
