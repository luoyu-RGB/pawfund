// Parity test: JS ports must reproduce Python predictions across all 4 exported models.
import { readFileSync } from "node:fs";
import { predictProba, rowFromRecord, type GbmModel } from "../src/ml/gbm.ts";
import { scoreText, type TextModel } from "../src/ml/text.ts";
import { scoreEmbedding, type PhotoHeads } from "../src/ml/photo.ts";
import { findShelterTwins, type TwinIndex } from "../src/ml/twin.ts";

const root = new URL("../../", import.meta.url);
const gbm: GbmModel = JSON.parse(readFileSync(new URL("web/public/models/adoption_lgbm.json", root), "utf8"));
const tm: TextModel = JSON.parse(readFileSync(new URL("web/public/models/text_model.json", root), "utf8"));
const golden = JSON.parse(readFileSync(new URL("artifacts/golden_adoption.json", root), "utf8"));

let maxP = 0, maxT = 0;
golden.rows.forEach((rec: Record<string, number | null>, i: number) => {
  const clean: Record<string, number> = {};
  for (const [k, v] of Object.entries(rec)) clean[k] = v === null ? NaN : v;
  const p = predictProba(gbm, rowFromRecord(gbm, clean));
  p.forEach((v, k) => { maxP = Math.max(maxP, Math.abs(v - golden.proba[i][k])); });
  const t = scoreText(tm, golden.texts[i]).score;
  maxT = Math.max(maxT, Math.abs(t - golden.text_scores[i]));
});

const fraudGbm: GbmModel = JSON.parse(readFileSync(new URL("web/public/models/fraud_lgbm.json", root), "utf8"));
const gFraud = JSON.parse(readFileSync(new URL("artifacts/golden_fraud.json", root), "utf8"));
let maxF = 0;
gFraud.rows.forEach((rec: Record<string, number>, i: number) => {
  const p = predictProba(fraudGbm, rowFromRecord(fraudGbm, rec))[1];
  maxF = Math.max(maxF, Math.abs(p - gFraud.proba[i]));
});

const heads: PhotoHeads = JSON.parse(readFileSync(new URL("web/public/models/photo_heads.json", root), "utf8"));
const gPhoto = JSON.parse(readFileSync(new URL("artifacts/golden_photo_heads.json", root), "utf8"));
let maxPaw = 0, maxBlur = 0, maxEyes = 0;
gPhoto.feats.forEach((f: number[], i: number) => {
  const res = scoreEmbedding(Float32Array.from(f), 0.9, heads);
  maxPaw = Math.max(maxPaw, Math.abs(res.pawScore - gPhoto.paw[i]));
  maxBlur = Math.max(maxBlur, Math.abs((res.flags.blur ?? 0) - gPhoto.blur[i]));
  maxEyes = Math.max(maxEyes, Math.abs((res.flags.eyes ?? 0) - gPhoto.eyes[i]));
});

const twinIdx: TwinIndex = JSON.parse(readFileSync(new URL("web/public/models/twin_index.json", root), "utf8"));
const gTwin = JSON.parse(readFileSync(new URL("artifacts/golden_twin.json", root), "utf8"));
let maxTwin = 0, twinHits = 0;
gTwin.embeds.forEach((e: number[], i: number) => {
  const top = findShelterTwins(Float32Array.from(e), twinIdx, 1).matches[0];
  if (top.id === gTwin.top_id[i]) twinHits++;
  maxTwin = Math.max(maxTwin, Math.abs(top.similarity - gTwin.top_sim[i]));
});

console.log(
  `adoption=${maxP.toExponential(2)} text=${maxT.toExponential(2)} fraud=${maxF.toExponential(2)} ` +
  `paw=${maxPaw.toExponential(2)} blur=${maxBlur.toExponential(2)} eyes=${maxEyes.toExponential(2)} ` +
  `twin_sim=${maxTwin.toExponential(2)} (${twinHits}/${gTwin.embeds.length} exact top1)`
);
if (maxP > 1e-3 || maxT > 1e-3 || maxF > 1e-3 || maxPaw > 1e-2 || maxBlur > 1e-3 || maxEyes > 1e-3 || maxTwin > 1e-2) {
  console.error("PARITY FAILED");
  process.exit(1);
}
console.log("PARITY OK");
