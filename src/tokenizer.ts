// Byte-level BPE. The base alphabet is the 256 UTF-8 bytes, so every string round-trips exactly.
// Merges are learned from a corpus by repeatedly joining the most frequent adjacent pair.

export interface Merge {
  readonly left: number;
  readonly right: number;
  readonly id: number;
}

export interface BpeModel {
  readonly merges: readonly Merge[];
  /** token id -> the bytes it stands for */
  readonly vocab: readonly Uint8Array[];
}

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8');

function baseVocab(): Uint8Array[] {
  return Array.from({ length: 256 }, (_, i) => Uint8Array.of(i));
}

/** Learns up to `numMerges` merges from `text`. Ties are broken by the smaller pair, so training is deterministic. */
export function train(text: string, numMerges: number): BpeModel {
  let ids: number[] = Array.from(encoder.encode(text));
  const vocab = baseVocab();
  const merges: Merge[] = [];
  for (let m = 0; m < numMerges; m++) {
    const counts = new Map<string, number>();
    for (let i = 0; i + 1 < ids.length; i++) {
      const key = `${ids[i]},${ids[i + 1]}`;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    let best: string | null = null;
    let bestCount = 1;
    for (const [key, count] of counts) {
      if (count > bestCount || (count === bestCount && best !== null && key < best)) {
        best = key;
        bestCount = count;
      }
    }
    if (best === null) break;
    const [left, right] = best.split(',').map(Number) as [number, number];
    const id = vocab.length;
    const bytes = new Uint8Array([...(vocab[left] ?? []), ...(vocab[right] ?? [])]);
    vocab.push(bytes);
    merges.push({ left, right, id });
    const next: number[] = [];
    for (let i = 0; i < ids.length; i++) {
      if (ids[i] === left && ids[i + 1] === right) {
        next.push(id);
        i++;
      } else next.push(ids[i] as number);
    }
    ids = next;
  }
  return { merges, vocab };
}

/** Encodes text by applying merges in the order they were learned. */
export function encode(model: BpeModel, text: string): number[] {
  let ids: number[] = Array.from(encoder.encode(text));
  for (const merge of model.merges) {
    const next: number[] = [];
    for (let i = 0; i < ids.length; i++) {
      if (ids[i] === merge.left && ids[i + 1] === merge.right) {
        next.push(merge.id);
        i++;
      } else next.push(ids[i] as number);
    }
    ids = next;
  }
  return ids;
}

/** Bytes of one token. */
export function tokenBytes(model: BpeModel, id: number): Uint8Array {
  return model.vocab[id] ?? new Uint8Array();
}

/** Decodes a sequence of tokens back to text. Multi-byte characters split across tokens are rejoined. */
export function decode(model: BpeModel, ids: readonly number[]): string {
  const parts: number[] = [];
  for (const id of ids) parts.push(...tokenBytes(model, id));
  return decoder.decode(Uint8Array.from(parts));
}

/** Readable form of one token, with control characters and partial UTF-8 shown visibly. */
export function tokenLabel(model: BpeModel, id: number): string {
  const bytes = tokenBytes(model, id);
  const text = decoder.decode(bytes);
  if (text.length === 0 || text.includes('�')) {
    return Array.from(bytes, (b) => `\\x${b.toString(16).padStart(2, '0')}`).join('');
  }
  return text.replace(/\n/g, '↵').replace(/ /g, '·').replace(/\t/g, '⇥');
}
