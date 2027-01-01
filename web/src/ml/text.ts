// TF-IDF + ridge text scorer. Mirrors sklearn TfidfVectorizer(sublinear_tf, l2) + Ridge.
export interface TextModel { vocab: string[]; idf: number[]; coef: number[]; intercept: number }

const TOKEN_RE = /[a-z]+/g;
export function tokenize(text: string): string[] {
  return (text || "").toLowerCase().match(TOKEN_RE) ?? [];
}

const indexCache = new WeakMap<TextModel, Map<string, number>>();
function index(m: TextModel) {
  let idx = indexCache.get(m);
  if (!idx) { idx = new Map(m.vocab.map((w, i) => [w, i])); indexCache.set(m, idx); }
  return idx;
}

export interface TextScore { score: number; contributions: { word: string; effect: number }[] }

export function scoreText(m: TextModel, text: string): TextScore {
  const idx = index(m);
  const tf = new Map<number, number>();
  for (const tok of tokenize(text)) {
    const i = idx.get(tok);
    if (i !== undefined) tf.set(i, (tf.get(i) ?? 0) + 1);
  }
  const w = new Map<number, number>();
  let norm = 0;
  for (const [i, c] of tf) { const v = (1 + Math.log(c)) * m.idf[i]; w.set(i, v); norm += v * v; }
  norm = Math.sqrt(norm) || 1;
  let score = m.intercept;
  const contributions: { word: string; effect: number }[] = [];
  for (const [i, v] of w) {
    const e = (v / norm) * m.coef[i];
    score += e;
    contributions.push({ word: m.vocab[i], effect: e });
  }
  contributions.sort((a, b) => Math.abs(b.effect) - Math.abs(a.effect));
  return { score, contributions };
}
