# PawFund: Zero-Cost, Browser-Side Multimodal AI Fundraising for Shelters

- **Live Demo:** https://luoyu-rgb.github.io/pawfund/
- **Embeddable PetFinder.my Widget Mode:** https://luoyu-rgb.github.io/pawfund/?embed=1
- **GitHub Repository (MIT License):** https://github.com/luoyu-RGB/pawfund
- **Public Kaggle Notebook (executed with plots):** `<ATTACH notebooks/pawfund_pipeline.ipynb>`
- **Demo Video (≤3 min, YouTube):** `<PASTE YOUTUBE URL>`

---

## 1. The Problem

Small shelters and independent rescuers rarely have the marketing time or cloud budget to run effective digital fundraising campaigns. A lonely "Donate Now" button gives donors no concrete anchor for *why* an animal needs a specific amount, while cloud AI tools built on paid vision/LLM APIs can cost more to operate than grassroots rescues raise.

**PawFund** turns any pet photo and listing into an evidence-based sponsorship campaign, shareable URL, and downloadable WhatsApp/Instagram poster—**running 100% inside the user's browser at \$0.00 monthly server/inference cost**.

---

## 2. System Architecture & Key Features

Built as a static React + TypeScript + `onnxruntime-web` app (zero backend database, MIT-licensed) that runs standalone on GitHub/Cloudflare Pages or embeds as a widget (`?embed=1`) on PetFinder.my:

1. **Rescuer Studio**: Upload a photo and fill a pet profile. Instantly on-device:
   - **Vision Coach (`efficientnet_b0`, 20.15 MB ONNX WASM)**: Scores photo appeal (*Pawpularity* 1–100), estimates pet confidence & dog/cat probability, and predicts 12 composition flags for retake tips (blur, eyes, face angle, framing, occlusion, collage).
   - **Multimodal Adoption Forecast (LightGBM + TF-IDF Ridge, ~1.0 MB JSON)**: Fuses tabular attributes, Malaysian `State`, text signals, and **the vision model's outputs** (NaN-safe for instant cold start before ONNX loads) to predict adoption speed (`0` same day → `4` 100+ days).
   - **What-If Counterfactual Simulator**: Calls the live browser LightGBM model on modified inputs (+3 photos, complete vaccine/neuter, richer story) to quantify exact expected day reductions.
   - **Serverless Distribution**: Generates an evidence-based RM/USD goal, **one-click downloadable 1080×1350 PNG poster** (Canvas, ready for WhatsApp/IG Stories), and a **zero-backend `#campaign=` URL link** opening that exact sponsor page.
2. **Donor Feed**: 24 real starter-dataset pets (zero live scraping) ranked by urgency, medical gap, senior status, or funding progress, with medical-need filters and simulated checkouts.
3. **Bot & Abuse Shield**: Interactive client-side LightGBM abuse detector protecting matching funds from bot floods, stealth bots, and card-testing without blocking viral spikes.
4. **Models & Cost**: Embedded SVG calibration curve, confusion matrix, SHAP global importance bars, ablation table, and unit economics.

---

## 3. Data Science, Validation & Honest Negative Results

Trained strictly on the provided Kaggle starter datasets (`petfinder-adoption-prediction`, `petfinder-pawpularity-score`) plus documented synthetic traffic logs. Every JS/ONNX port is verified against Python golden vectors (`node web/tests/parity.ts`).

### A. Multimodal Adoption-Speed Ablation (5-Fold `GroupKFold` by `RescuerID`)
Grouped by `RescuerID` (14,993 listings, 5,595 rescuers) so a rescuer's listings never leak across train/validation. Text scores use nested out-of-fold TF-IDF + Ridge.

| Stage / Baseline | # Feats | QWK (argmax) | QWK (thresholded) | Log-loss | MAE (days) |
|---|---:|---:|---:|---:|---:|
| Prior baseline | 0 | 0.0000 | — | 1.4654 | 49.84 |
| Logistic regression | 25 | 0.2309 | — | 1.3974 | 48.22 |
| LightGBM (`tabular_only`) | 24 | 0.3261 | 0.3850 | 1.3451 | 45.10 |
| LightGBM (`+text`) | 25 | 0.3344 | 0.3939 | 1.3445 | 44.83 |
| LightGBM (`+state`) | 26 | 0.3434 | 0.3955 | 1.3416 | 44.68 |
| **LightGBM (`+image`, deployed)** | **35** | **0.3772** | **0.4284** | **1.3280** | **43.76** |

- **Proof of real multimodal lift:** Adding our on-device vision features produces the biggest jump (**+0.0329 QWK**, **−0.92 days MAE**). In global SHAP analysis, **`img_paw_score` ranks #4 overall** (`0.1274`), behind only `rescuer_listings` (`0.1874`), `Breed1` (`0.1661`), and `Age` (`0.1622`).
- **JS↔Python parity:** `max|Δp| = 2.58e-6` (LightGBM), `max|Δs| = 1.31e-6` (text Ridge).
- **Error analysis:** Class 0 (same day, 2.7% of listings) is rare and under-predicted by argmax; threshold optimization lifts QWK from `0.3772` to `0.4284`. Class 4 is right-censored at 100 days (mapped to 150d).

### B. Photo Quality Coach & Fine-Tuning Negative Result (9,912 Photos)
Mean baseline *Pawpularity* RMSE: **20.5910**.

| Backbone / Method | RMSE | Spearman r | Mean 12-Flag AUC | Dog/Cat AUC |
|---|---:|---:|---:|---:|
| `mobilenetv3_large_100` (frozen + Ridge, 5-fold) | 18.7979 | 0.3602 | 0.8478 | 0.9966 |
| **`efficientnet_b0` (frozen + Ridge, deployed)** | **18.6856** | **0.3696** | **0.8438** | **0.9973** |
| `efficientnet_b0` (fine-tuned, Fold 0 only) | 19.4443 | 0.3446 | — | — |

We tested 6-epoch end-to-end fine-tuning on an RTX 4060 GPU; it overfit the noisy target (Fold-0 RMSE `19.4443` vs frozen `18.7386`), so our promotion gate **automatically kept the stronger regularized frozen-embedding model**.
- **ONNX parity (`20.15 MB`):** `max|Δembed| = 1.13e-6`, `max|Δpet_prob| = 0.00e+00`.
- **Linear head JS parity (`393 KB`):** `paw Δ ≤ 1.25e-4`, `blur Δ ≤ 2.05e-5`, `eyes Δ ≤ 1.09e-5`.

### C. Realistic Noisy Bot & Abuse Shield (30,000 Events, ~6.5% Abuse)
Rather than an unrealistic `ROC-AUC = 1.000` toy dataset, we inject overlapping distributions and **35% stealth bots** mimicking human dwell times:

| Detector | ROC-AUC | PR-AUC | P@5% | F1 | Recall@2% Viral FPR | Viral FPR |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic rule baseline | 0.8851 | 0.4390 | 50.7% | 0.4629 | 25.0% | 40.9% |
| IsolationForest | 0.7978 | 0.3517 | 41.3% | 0.3696 | 33.5% | 2.8% |
| **LightGBM (deployed)** | **0.9814** | **0.8568** | **87.2%** | **0.7614** | **61.0%** | **4.4%** |

LightGBM cuts false blocks on genuine viral spikes by **nearly 10×** versus naive IP-rate rules (`40.9% → 4.4%`). JS parity: `max|Δp| = 8.79e-7`.

---

## 4. Operating Cost & Unit Economics (per 1,000 Active Users / Month)

| Cost Item | PawFund | Typical Cloud AI Stack | PawFund $/mo |
|---|---|---|---:|
| Static hosting | GitHub Pages / Cloudflare Pages | Container + CDN | **\$0.00** |
| Vision inference | Browser WASM (`onnxruntime-web`) | Cloud GPU / Vision LLM API | **\$0.00** |
| Tabular / text / fraud ML | Pure TS evaluators (~1.3 MB) | Serverless Python API | **\$0.00** |
| **Total AI + infra / 1k users** | **Zero marginal cost** | ~\$18 – \$85+ / mo | **\$0.00** |

At a conservative **2.5% conversion rate** (25 sponsors / 1k users) and **RM 50 (~\$11) average gift**, expected gross raised is **~\$275 USD / 1k users** with **~97% net margin** after payment gateway fees (~2.9%). In live deployment, payments route directly to PetFinder.my or verified shelters via FPX/Stripe.

---

## 5. Honest Limitations & Simulated Components

- **Simulated payments:** All checkout flows and receipts are simulated; no real cards are charged.
- **Synthetic abuse benchmark:** Must be recalibrated on real transaction logs and paired with free edge protections (Cloudflare WAF / Turnstile) in production.
- **Cost & censoring assumptions:** Daily shelter rates vary regionally; AdoptionSpeed class `4` is right-censored at 100 days.
- **First-load size:** The 20.15 MB ONNX model + WASM runtime cache locally after the first visit; the tabular/text/goal workflow remains instant even if vision fails to load.
- **Zero live scraping:** Built strictly on provided Kaggle starter data. Open-source under **MIT License** (code/models) and **CC BY 4.0** (writeup).
