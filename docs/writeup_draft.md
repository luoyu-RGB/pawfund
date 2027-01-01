# PawFund: Zero-Cost, Browser-Side Multimodal AI Fundraising for Shelters & Pet Owners

- **Live Demo:** https://luoyu-rgb.github.io/pawfund/
- **Embeddable PetFinder.my Widget Mode:** https://luoyu-rgb.github.io/pawfund/?embed=1
- **GitHub Repository (MIT License):** https://github.com/luoyu-RGB/pawfund
- **Public Kaggle Notebook (100% self-contained & executed):** `<ATTACH notebooks/pawfund_pipeline.ipynb>`
- **Demo Video (≤3 min, YouTube):** `<PASTE YOUTUBE URL>`

---

## 1. The Problem: Why Most Digital Pet Fundraising Fails

Small shelters and independent rescuers face two structural bottlenecks:
1. **Donor hesitation:** A lonely *"Donate Now"* button gives supporters no concrete anchor for *why* a specific animal needs a specific amount, and only reaches people already looking for charity pages.
2. **Unsustainable cloud AI bills:** Vision or LLM APIs can easily cost more per 1,000 visitors than grassroots rescues raise.

**PawFund** solves both problems in a single static web app running **100% inside the user's browser at \$0.00 monthly server/inference cost**—serving **both** shelters (evidence-based campaign creation) and **everyday pet owners** (a fun, shareable viral micro-donation hook).

---

## 2. How PawFund Turns User Activity into Sustainable Funding

Built with React, TypeScript, and `onnxruntime-web` (zero backend database, MIT-licensed), PawFund runs standalone on GitHub/Cloudflare Pages or embeds as a lightweight widget (`?embed=1`) on PetFinder.my across five views:

1. **★ Shelter Twin & Collectible Pet Card (Consumer Viral Revenue Engine)**: Everyday pet owners upload a photo of *their own* dog or cat. Reusing the exact same `efficientnet_b0` ONNX embedding already loaded in the browser, PawFund instantly computes their pet's *Pawpularity* percentile (*"Top 8% of 9,912 pets!"*), runs a **`< 1 ms` PCA-32 cosine similarity search** against 96 starter-dataset shelter pets to reveal their pet's **visual "Shelter Twin"**, and renders a shareable magazine-style collectible card PNG. Owners get a watermarked preview free—or donate **RM 10 (~\$2.20)** to sponsor their pet's Shelter Twin and unlock the **watermark-free HD card** (simulated checkout).
2. **Rescuer Studio (Shelter Workflow)**: Rescuers upload a pet photo and enter profile details to get:
   - **On-Device Photo Coach (`efficientnet_b0`, 20.15 MB ONNX WASM)**: Scores photo appeal (1–100), verifies pet confidence & species, and flags composition issues (blur, eyes, face framing, occlusion, collage). If a non-pet photo is uploaded (`pet_prob < 0.20`), a safety guard automatically excludes vision features so garbage inputs never skew the fundraising goal.
   - **Multimodal Adoption Forecast (LightGBM + TF-IDF Ridge, ~1.0 MB JSON)**: Fuses tabular attributes, Malaysian `State`, text signals, and on-device vision outputs to predict adoption speed (`0` same day → `4` 100+ days) and show live browser latency (ms).
   - **What-If Counterfactual Simulator**: Calls the live browser LightGBM model on counterfactual edits (retaking a clearer photo, +3 photos, completing vaccine/neuter, enriching the story) to show exact expected day reductions.
   - **Evidence-Based Goal & Zero-Backend Sharing**: Converts expected stay × conservative Malaysian care rates (RM 12/d dog, RM 7.50/d cat) + missing medical items (vaccine RM 65, deworming RM 25, spay/neuter RM 180/110, injury care) into a target, a **1080×1350 WhatsApp/Instagram PNG poster**, and a serverless `#campaign=` URL link.
3. **Donor Feed**: 24 real starter-dataset pets (zero live scraping) ranked transparently by urgency, medical gap, senior status, or funding progress, with medical-need filters (vaccine / neuter / injured) and simulated sponsorship tiers.
4. **Bot & Abuse Shield**: Client-side LightGBM detector protecting sponsor matching funds from bot floods, stealth bots, and card-testing without blocking legitimate viral spikes.
5. **Models & Cost**: Live SVG calibration curve, confusion matrix, SHAP global drivers, retrieval benchmarks, and unit economics.

---

## 3. Data Science, Validation & Honest Negative Results

All models are trained end-to-end from the provided Kaggle starter datasets (`petfinder-adoption-prediction`, `petfinder-pawpularity-score`) plus documented synthetic logs in our self-contained public Notebook. Every JS/ONNX port is verified against Python golden vectors (`node web/tests/parity.ts`).

### A. Multimodal Adoption-Speed Ablation (5-Fold `GroupKFold` by `RescuerID`)
Grouped by `RescuerID` (14,993 listings across 5,595 rescuers) so no rescuer leaks across train and validation. Text scores use nested out-of-fold TF-IDF + Ridge.

| Stage / Baseline | # Feats | QWK (argmax) | QWK (thresholded) | Log-loss | MAE (days) |
|---|---:|---:|---:|---:|---:|
| Prior baseline | 0 | 0.0000 | — | 1.4654 | 49.84 |
| Logistic regression | 25 | 0.2309 | — | 1.3974 | 48.22 |
| LightGBM (`tabular_only`) | 24 | 0.3261 | 0.3850 | 1.3451 | 45.10 |
| LightGBM (`+text`) | 25 | 0.3344 | 0.3939 | 1.3445 | 44.83 |
| LightGBM (`+state`) | 26 | 0.3434 | 0.3955 | 1.3416 | 44.68 |
| **LightGBM (`+image`, deployed)** | **35** | **0.3772** | **0.4284** | **1.3280** | **43.76** |
| LightGBM (`+interactions`, not promoted) | 40 | 0.3773 | 0.4279 | 1.3273 | 43.75 |

- **Real multimodal lift:** Adding on-device vision features drives the largest single jump (**+0.0329 QWK**, **−0.92 days MAE**). In global SHAP analysis, **`img_paw_score` ranks #4 overall** (`0.1274`), behind only `rescuer_listings` (`0.1874`), `Breed1` (`0.1661`), and `Age` (`0.1622`). An ordinal regression blend nudges QWK to `0.4312`, but we kept the single compact multiclass model (`966 KB`) for full class probabilities and tiny download size.
- **Error analysis:** Class `0` (same day, 2.7% of data) is rare and under-predicted by argmax; threshold optimization recovers QWK (`0.3772 → 0.4284`). Class `4` is right-censored at 100 days (mapped to 150d).
- **JS↔Python parity:** `adoption max|Δp| = 2.58e-6`, `text max|Δs| = 1.31e-6`.

### B. Photo Coach, Fine-Tuning Negative Result & Shelter Twin Retrieval
Mean baseline *Pawpularity* RMSE (9,912 photos): **20.5910**.

| Backbone / Method | RMSE | Spearman r | Mean 12-Flag AUC | Dog/Cat AUC |
|---|---:|---:|---:|---:|
| `mobilenetv3_large_100` (frozen + Ridge, 5-fold) | 18.7979 | 0.3602 | 0.8478 | 0.9966 |
| **`efficientnet_b0` (frozen + Ridge, deployed)** | **18.6856** | **0.3696** | **0.8438** | **0.9973** |
| `efficientnet_b0` (6-epoch fine-tuned, Fold 0) | 19.4443 | 0.3446 | — | — |

End-to-end fine-tuning on an RTX 4060 overfit the noisy target (Fold-0 RMSE `19.4443` vs frozen `18.7386`), so our promotion gate automatically kept the stronger regularized frozen backbone (`20.15 MB` ONNX, `max|Δembed| = 1.13e-6`, `max|Δpet_prob| = 0.00e+00`; JS linear heads `paw Δ ≤ 1.25e-4`).

**Shelter Twin Visual Retrieval (PCA-32 Cosine Search):** Validated on 2,000 disjoint query pets against a 3,000-pet gallery:
- **Same-Species Precision@1:** **96.7%** vs **50.6%** random baseline.
- **Specific-Breed Recall@5** (excluding generic mixed/DSH): **33.6%** vs **4.4%** random (**7.6× lift**).
- **JS↔Python parity:** `10/10` exact top-1 matches (`max|Δsim| = 9.09e-4`).

### C. Realistic Noisy Bot & Abuse Shield (30,000 Events, ~6.5% Abuse)
Rather than a trivially separable `ROC-AUC = 1.000` toy dataset, we inject overlapping distributions and **35% stealth bots** mimicking human dwell times:

| Detector | ROC-AUC | PR-AUC | P@5% | F1 | Recall@2% Viral FPR | Viral FPR |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic rule baseline | 0.8851 | 0.4390 | 50.7% | 0.4629 | 25.0% | 40.9% |
| IsolationForest | 0.7978 | 0.3517 | 41.3% | 0.3696 | 33.5% | 2.8% |
| **LightGBM (deployed)** | **0.9814** | **0.8568** | **87.2%** | **0.7614** | **61.0%** | **4.4%** |

LightGBM cuts false blocks on genuine viral spikes by **nearly 10×** (`40.9% → 4.4%`). JS parity: `max|Δp| = 8.79e-7`.

---

## 4. Operating Cost & Dual-Revenue Unit Economics (per 1,000 Active Users / Month)

| Cost Item | PawFund | Typical Cloud AI Stack | PawFund $/mo |
|---|---|---|---:|
| Static app & model hosting | GitHub Pages / Cloudflare Pages | Container + CDN | **\$0.00** |
| Vision & Twin retrieval | Browser WASM (`onnxruntime-web`) | Cloud GPU / Vision API | **\$0.00** |
| Multimodal LightGBM / text / fraud | Pure TS evaluators (~2.2 MB JSON) | Serverless Python API | **\$0.00** |
| **Total AI + infra / 1k users** | **Zero marginal server cost** | ~\$18 – \$85+ / mo | **\$0.00** |

**Conservative Dual-Revenue Estimate per 1,000 Active Users:**
- **Shelter sponsorships (Donor Feed / Shared Campaigns):** 2.5% conversion × RM 50 (~\$11) ≈ **\$275 USD**
- **Pet owner micro-donations (Shelter Twin HD Card):** 4.0% conversion × RM 10 (~\$2.20) ≈ **\$88 USD**
- **Combined expected gross raised:** **~\$363 USD / 1,000 active users** with **~97% net margin** after standard payment gateway fees (~2.9%). In live deployment, funds route directly to PetFinder.my or verified shelters via FPX/Stripe.

---

## 5. Honest Limitations, Ethics & Open-Source License

- **Simulated payments:** All checkout buttons and card-unlock receipts are simulated; no real cards are charged.
- **Synthetic abuse benchmark:** Must be recalibrated on real transaction logs and paired with free edge protections (Cloudflare WAF/Turnstile) in production.
- **Cost & censoring assumptions:** Daily shelter costs vary regionally; AdoptionSpeed class `4` is right-censored at 100 days.
- **First-load size:** The 20.15 MB ONNX model + WASM runtime cache locally after the first visit; tabular/text predictions work instantly even offline.
- **Zero live scraping & Open Source:** Built strictly on provided Kaggle starter datasets. Released under **MIT License** (code/models) and **CC BY 4.0** (documentation).
