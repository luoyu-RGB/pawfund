// Client-side Shelter Twin visual retrieval (PCA-32 cosine similarity) + Collectible Card PNG.
export interface TwinPet {
  id: string;
  name: string;
  type: number;
  breed: string;
  age_months: number;
  state: string;
  exp_days: number;
  goal_rm: number;
  med_gap_rm: number;
  image: string;
  vec: number[];
}

export interface TwinIndex {
  dim: number;
  pca_mean: number[];
  pca_components: number[][];
  paw_quantiles: number[]; // 21 values: 0%, 5%, ..., 100%
  pets: TwinPet[];
}

export interface TwinMatch extends TwinPet {
  similarity: number; // cosine similarity (-1..1)
  matchPct: number;   // human-friendly 0..99%
}

export function projectAndNormalize(embed: Float32Array, index: TwinIndex): Float32Array {
  const d = index.dim;
  const mean = index.pca_mean;
  const comps = index.pca_components;
  const z = new Float32Array(d);
  let normSq = 0;
  for (let k = 0; k < d; k++) {
    const row = comps[k];
    let s = 0;
    for (let j = 0; j < embed.length; j++) {
      s += row[j] * (embed[j] - mean[j]);
    }
    z[k] = s;
    normSq += s * s;
  }
  const norm = Math.sqrt(normSq) || 1;
  for (let k = 0; k < d; k++) z[k] /= norm;
  return z;
}

export function findShelterTwins(
  embed: Float32Array,
  index: TwinIndex,
  topK = 3
): { matches: TwinMatch[]; searchMs: number } {
  const t0 = performance.now();
  const z = projectAndNormalize(embed, index);
  const scored: TwinMatch[] = index.pets.map((p) => {
    let dot = 0;
    for (let k = 0; k < z.length; k++) dot += z[k] * p.vec[k];
    // Map realistic cosine similarity (0.1..0.9) cleanly to 45..99%
    const matchPct = Math.max(40, Math.min(99, Math.round(50 + dot * 55)));
    return { ...p, similarity: dot, matchPct };
  });
  scored.sort((a, b) => b.similarity - a.similarity);
  const searchMs = Math.round((performance.now() - t0) * 100) / 100;
  return { matches: scored.slice(0, topK), searchMs };
}

export function pawPercentile(score: number, quantiles: number[]): number {
  if (!quantiles.length) return 50;
  for (let i = 0; i < quantiles.length; i++) {
    if (score <= quantiles[i]) return Math.min(99, Math.max(1, i * 5));
  }
  return 99;
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number, y: number, w: number, h: number, r: number
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

async function loadImg(url: string): Promise<HTMLImageElement | null> {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

export interface CollectibleCardOptions {
  petName: string;
  photoUrl: string;
  speciesLabel: string;
  pawScore: number;
  percentile: number;
  traits: string[];
  twin: TwinMatch;
  unlocked: boolean;
}

export async function renderCollectibleCard(o: CollectibleCardOptions): Promise<string> {
  const W = 900, H = 1200;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas unavailable");

  // Warm magazine card gradient background
  const bg = ctx.createLinearGradient(0, 0, W, H);
  bg.addColorStop(0, "#0b4f4a");
  bg.addColorStop(0.55, "#0f766e");
  bg.addColorStop(1, "#134e4a");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);

  // Outer gold foil frame
  roundRect(ctx, 28, 28, W - 56, H - 56, 30);
  ctx.strokeStyle = "#f5d08a";
  ctx.lineWidth = 4;
  ctx.stroke();

  // Masthead
  ctx.fillStyle = "#f5d08a";
  ctx.font = "800 26px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("PAWFUND COLLECTIBLE EDITION", 64, 88);
  ctx.fillStyle = "rgba(255,255,255,0.85)";
  ctx.font = "600 22px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(o.speciesLabel.toUpperCase(), W - 160, 88);

  // Main owner pet photo
  const px = 64, py = 114, pw = W - 128, ph = 560;
  ctx.save();
  roundRect(ctx, px, py, pw, ph, 24);
  ctx.clip();
  ctx.fillStyle = "#1f2421";
  ctx.fillRect(px, py, pw, ph);
  const ownerImg = await loadImg(o.photoUrl);
  if (ownerImg) {
    const s = Math.max(pw / ownerImg.width, ph / ownerImg.height);
    const dw = ownerImg.width * s, dh = ownerImg.height * s;
    ctx.drawImage(ownerImg, px + (pw - dw) / 2, py + (ph - dh) / 2, dw, dh);
  }
  ctx.restore();

  // Score pill
  roundRect(ctx, px + 22, py + 22, 270, 56, 28);
  ctx.fillStyle = "rgba(15, 23, 42, 0.82)";
  ctx.fill();
  ctx.fillStyle = "#f5d08a";
  ctx.font = "800 26px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(`★ ${Math.round(o.pawScore)} / 100  (Top ${Math.max(1, 100 - o.percentile)}%)`, px + 42, py + 58);

  // Pet name + traits
  ctx.fillStyle = "#ffffff";
  ctx.font = "800 58px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(o.petName || "My Best Friend", 64, 746);

  ctx.fillStyle = "#ccfbf1";
  ctx.font = "600 24px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(o.traits.slice(0, 3).join("  •  ") || "Certified Good Boy / Girl", 64, 788);

  // Shelter Twin match banner box
  roundRect(ctx, 64, 826, W - 128, 224, 24);
  ctx.fillStyle = "rgba(255,255,255,0.96)";
  ctx.fill();

  const twinImg = await loadImg(o.twin.image);
  ctx.save();
  roundRect(ctx, 88, 850, 176, 176, 18);
  ctx.clip();
  ctx.fillStyle = "#e5dfd3";
  ctx.fillRect(88, 850, 176, 176);
  if (twinImg) {
    const s = Math.max(176 / twinImg.width, 176 / twinImg.height);
    ctx.drawImage(twinImg, 88 + (176 - twinImg.width * s) / 2, 850 + (176 - twinImg.height * s) / 2, twinImg.width * s, twinImg.height * s);
  }
  ctx.restore();

  ctx.fillStyle = "#0f766e";
  ctx.font = "800 20px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(`SHELTER TWIN MATCH  •  ${o.twin.matchPct}% VISUAL SIMILARITY`, 290, 886);

  ctx.fillStyle = "#1f2421";
  ctx.font = "800 38px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(`Sponsoring ${o.twin.name}`, 290, 936);

  ctx.fillStyle = "#5c655f";
  ctx.font = "500 23px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(`${o.twin.breed}  •  ${o.twin.age_months} mo  •  ${o.twin.state}`, 290, 976);
  ctx.fillText(`Est. ${Math.round(o.twin.exp_days)}d wait  •  Goal RM ${o.twin.goal_rm}`, 290, 1012);

  // Footer
  ctx.fillStyle = "rgba(255,255,255,0.85)";
  ctx.font = "600 21px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(
    o.unlocked
      ? "✓ HD Sponsor Badge Unlocked  •  PawFund (PetFinder.my AI Fur Good)"
      : "Preview Edition  •  Donate RM 10 to sponsor your Shelter Twin & unlock HD",
    64,
    1122
  );

  // Watermark overlay if locked
  if (!o.unlocked) {
    ctx.save();
    ctx.translate(W / 2, H / 2 - 40);
    ctx.rotate(-0.42);
    ctx.fillStyle = "rgba(255, 255, 255, 0.32)";
    ctx.font = "900 72px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("PREVIEW — SPONSOR TWIN", 0, 0);
    ctx.restore();
  }

  return canvas.toDataURL("image/png");
}
