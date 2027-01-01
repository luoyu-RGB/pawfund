// Client-side linear heads evaluated on the ONNX backbone embedding.
export interface LinearHead { coef: number[]; intercept: number }
export interface PhotoHeads {
  backbone: string;
  embed_dim: number;
  input_size: number;
  mean: number[];
  std: number[];
  scaler_mean: number[];
  scaler_scale: number[];
  pawpularity: LinearHead;
  dog_prob: LinearHead;
  flags: Record<string, LinearHead>;
}

export interface PhotoAnalysis {
  pawScore: number; // 1–100
  petProb: number; // 0–1 (ImageNet dog+cat mass)
  dogProb: number; // 0–1
  flags: Record<string, number>; // probability 0–1
  tips: { title: string; detail: string; impact: "high" | "medium" | "ok" }[];
}

function dot(head: LinearHead, z: Float32Array): number {
  let s = head.intercept;
  const c = head.coef;
  for (let i = 0; i < c.length; i++) s += c[i] * z[i];
  return s;
}

function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

export function standardize(embed: Float32Array, heads: PhotoHeads): Float32Array {
  const z = new Float32Array(embed.length);
  const m = heads.scaler_mean;
  const s = heads.scaler_scale;
  for (let i = 0; i < embed.length; i++) z[i] = (embed[i] - m[i]) / (s[i] || 1);
  return z;
}

export function scoreEmbedding(
  embed: Float32Array,
  petProb: number,
  heads: PhotoHeads
): PhotoAnalysis {
  const z = standardize(embed, heads);
  const pawRaw = dot(heads.pawpularity, z);
  const pawScore = Math.max(1, Math.min(100, pawRaw));
  const dogProb = sigmoid(dot(heads.dog_prob, z));

  const flags: Record<string, number> = {};
  for (const [k, h] of Object.entries(heads.flags)) {
    flags[k] = sigmoid(dot(h, z));
  }

  const tips: PhotoAnalysis["tips"] = [];
  if (petProb < 0.25) {
    tips.push({
      title: "Low pet confidence",
      detail: "The model isn't confident a dog or cat is clearly visible. Try cropping closer to your pet.",
      impact: "high",
    });
  }
  if ((flags.blur ?? 0) > 0.45) {
    tips.push({
      title: "Reduce motion blur",
      detail: "Slightly soft or blurry photo detected. Retake in brighter natural daylight with steady hands.",
      impact: "high",
    });
  }
  if ((flags.eyes ?? 1) < 0.5) {
    tips.push({
      title: "Show both eyes clearly",
      detail: "Photos with clear eye contact consistently score higher on engagement.",
      impact: "high",
    });
  }
  if ((flags.face ?? 1) < 0.55) {
    tips.push({
      title: "Angle toward the face",
      detail: "A front-facing portrait helps donors connect emotionally faster.",
      impact: "medium",
    });
  }
  if ((flags.near ?? 1) < 0.45) {
    tips.push({
      title: "Move closer to the subject",
      detail: "Filling more of the frame with your pet reduces distracting background clutter.",
      impact: "medium",
    });
  }
  if ((flags.collage ?? 0) > 0.35) {
    tips.push({
      title: "Avoid collages as the main photo",
      detail: "Use one strong single portrait as the hero photo; upload extra photos separately.",
      impact: "medium",
    });
  }
  if ((flags.occlusion ?? 0) > 0.45) {
    tips.push({
      title: "Remove cage bars or obstructions",
      detail: "If possible, take the photo outside a carrier or cage for a warmer first impression.",
      impact: "medium",
    });
  }
  if (tips.length === 0) {
    tips.push({
      title: "Strong hero photo!",
      detail: "Clear eyes, good focus, and clean framing. Add 2–3 extra photos to boost adoption speed further.",
      impact: "ok",
    });
  }

  return { pawScore, petProb, dogProb, flags, tips };
}
