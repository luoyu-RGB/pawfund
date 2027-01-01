// Minimal LightGBM evaluator for the compact dump produced by src/gbm_export.py.
export interface Tree { f: number[]; t: number[]; c: (number[] | null)[]; d: number[]; l: number[]; r: number[]; v: number[] }
export interface GbmModel { num_class: number; feature_names: string[]; trees: Tree[] }

function goLeft(tree: Tree, i: number, x: number): boolean {
  const flags = tree.d[i];
  const defaultLeft = (flags & 1) === 1;
  const missingType = flags >> 1; // 0 None, 1 Zero, 2 NaN
  const cats = tree.c[i];
  if (cats) {
    if (Number.isNaN(x) || x < 0) return false;
    return cats.includes(Math.trunc(x));
  }
  if (Number.isNaN(x)) {
    if (missingType === 2) return defaultLeft;
    x = 0;
  }
  if (missingType === 1 && Math.abs(x) <= 1e-35) return defaultLeft;
  return x <= tree.t[i];
}

function predictTree(tree: Tree, row: number[]): number {
  if (tree.f.length === 0) return tree.v[0];
  let node = 0;
  for (;;) {
    const next = goLeft(tree, node, row[tree.f[node]]) ? tree.l[node] : tree.r[node];
    if (next < 0) return tree.v[~next];
    node = next;
  }
}

/** Returns class probabilities (softmax for multiclass, sigmoid for binary num_class=1). */
export function predictProba(model: GbmModel, row: number[]): number[] {
  const k = model.num_class;
  if (k === 1) {
    let raw = 0;
    for (const t of model.trees) raw += predictTree(t, row);
    const p = 1 / (1 + Math.exp(-raw));
    return [1 - p, p];
  }
  const raw = new Array(k).fill(0);
  model.trees.forEach((t, i) => { raw[i % k] += predictTree(t, row); });
  const m = Math.max(...raw);
  const e = raw.map((s) => Math.exp(s - m));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((s) => s / z);
}

export function rowFromRecord(model: GbmModel, rec: Record<string, number>): number[] {
  return model.feature_names.map((n) => (n in rec ? rec[n] : NaN));
}
