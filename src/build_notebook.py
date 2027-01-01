"""Generate reproducible Kaggle Notebook notebooks/pawfund_pipeline.ipynb.

Pulls verified metrics from artifacts/ so the notebook prose and tables match
the deployed web app verbatim.
"""
import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "notebooks" / "pawfund_pipeline.ipynb"
OUT.parent.mkdir(exist_ok=True)

ad = json.loads((ART / "adoption_report.json").read_text())
ph = json.loads((ART / "photo_report.json").read_text())
fr = json.loads((ART / "fraud_report.json").read_text())
ox = json.loads((ART / "onnx_meta.json").read_text())

nb = nbf.v4.new_notebook()
cells = []

def md(text): cells.append(nbf.v4.new_markdown_cell(text.strip()))
def code(text): cells.append(nbf.v4.new_code_cell(text.strip()))

md("""# PawFund — Browser-Side AI Fundraising Pipeline (PetFinder.my AI Fur Good)

**Goal:** Build a zero-marginal-cost, working digital fundraising system for PetFinder.my, animal shelters, and individual rescuers.

This notebook documents the complete, reproducible data science pipeline behind **PawFund**:
1. **Adoption-Speed Forecast & Fundraising Goal Estimator** (`petfinder-adoption-prediction`, 14,993 profiles, 5-fold `GroupKFold` by `RescuerID`)
2. **On-Device Photo Quality & Composition Coach** (`petfinder-pawpularity-score`, 9,912 photos, backbone comparison: `efficientnet_b0` vs `mobilenetv3_large_100`)
3. **Synthetic Donation/Engagement Bot & Abuse Shield** (25,000 events comparing heuristic rules, `IsolationForest`, and `LightGBM`)
4. **ONNX + Compact JSON Export & Python↔JS Numerical Parity Verification** (client-side inference, **$0.00/mo per 1,000 active users**)

> **Data Ethics:** Uses only the provided Kaggle starter datasets and documented synthetic logs. Zero scraping or automated requests to live PetFinder.my pages.
""")

code("""import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA = Path("../input/petfinder-ai-fur-good") if Path("../input/petfinder-ai-fur-good").exists() else Path("../data")
ART = Path("../artifacts")
sns.set_theme(style="whitegrid")
print("DATA root:", DATA.resolve())
""")

md("""## 1. Adoption-Speed Modeling (5-Fold `GroupKFold` by `RescuerID`)

Why `GroupKFold(RescuerID)`? In production, a brand-new rescuer opens the app and uploads their pet. Grouping ensures no rescuer's listings appear in both train and validation, preventing target leakage and giving an honest estimate of generalization.

We intentionally restrict features to inputs a rescuer can enter in the web form (no post-hoc analytics), plus a nested out-of-fold **TF-IDF + Ridge** text score (`desc_len`, `desc_words`, `text_score`).

### Verified Validation Summary
""")

ad_tbl = f"""| Model | QWK (argmax) | QWK (thresholded) | Log-loss | Accuracy | MAE (days) | Spearman |
|---|---:|---:|---:|---:|---:|---:|
| Prior baseline | {ad['baseline_prior']['qwk_argmax']:.4f} | — | {ad['baseline_prior']['logloss']:.4f} | {ad['baseline_prior']['accuracy']:.4f} | {ad['baseline_prior']['mae_days']} | — |
| Logistic regression | {ad['baseline_logreg']['qwk_argmax']:.4f} | — | {ad['baseline_logreg']['logloss']:.4f} | {ad['baseline_logreg']['accuracy']:.4f} | {ad['baseline_logreg']['mae_days']} | {ad['baseline_logreg']['spearman_days']:.4f} |
| **LightGBM (deployed)** | **{ad['lightgbm']['qwk_argmax']:.4f}** | **{ad['lightgbm']['qwk_thresholded']:.4f}** | **{ad['lightgbm']['logloss']:.4f}** | **{ad['lightgbm']['accuracy']:.4f}** | **{ad['lightgbm']['mae_days']}** | **{ad['lightgbm']['spearman_days']:.4f}** |
"""
md(ad_tbl)

code("""# Visualize Adoption-Speed OOF calibration & confusion matrix (re-run src/train_adoption.py to regenerate)
if (ART / "adoption_report.json").exists():
    rep = json.loads((ART / "adoption_report.json").read_text())
    cal = pd.DataFrame(rep["days_calibration"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(cal["pred"], cal["true"], marker="o", label="Observed mean days")
    axes[0].plot([0, 120], [0, 120], "--", color="gray", label="Ideal calibration")
    axes[0].set_title("Expected Days-in-Care Calibration (Deciles)")
    axes[0].set_xlabel("Predicted expected days"); axes[0].set_ylabel("Representative true days")
    axes[0].legend()

    cm = np.array(rep["confusion_matrix"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", ax=axes[1])
    axes[1].set_title("OOF Confusion Matrix (AdoptionSpeed 0-4)")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")
    plt.tight_layout(); plt.show()

    imp = pd.Series(rep["feature_importance_gain"]).head(10)
    print("Top 10 features by gain share:")
    print(imp)
""")

md(f"""### Error Analysis — Adoption Model
- **Class 0 (same day, n=410):** Very rare (~2.7% of listings), so raw argmax under-predicts it. Threshold optimization on expected class lifts QWK from `{ad['lightgbm']['qwk_argmax']:.4f}` to `{ad['lightgbm']['qwk_thresholded']:.4f}`.
- **Class 4 (100+ days):** Representative days assumed at `150.0` days because the dataset right-censors at 100 days. MAE is therefore sensitive to true long-stay outliers.
- **No external rescuer history at cold start:** `rescuer_listings` is the #1 feature by gain. For a first-time user entering `rescuer_listings=1`, the model sensibly falls back toward profile attributes and description signals.
""")

md("""## 2. On-Device Photo Quality & Composition Coach (`petfinder-pawpularity-score`)

To keep client-side downloads small and fast in any browser (WASM CPU, no cloud GPU), we compare frozen ImageNet embeddings from two lightweight CNN backbones with linear Ridge/Logistic heads (5-fold CV):
""")

rows = []
for b in ph["backbones"]:
    rows.append(f"| `{b['backbone']}` | {b['embed_dim']} | {b['paw_rmse']:.4f} | {b['paw_spearman']:.4f} | {b['mean_flag_auc']:.4f} | {b['species_auc']:.4f} |")
md(f"""Mean baseline RMSE (predicting dataset mean): **{ph['baseline_mean_rmse']:.4f}**

| Backbone | Embed Dim | Pawpularity RMSE | Spearman r | Mean 12-Flag AUC | Dog/Cat AUC |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(rows) + f"""

**Selected for browser deployment:** `{ox['backbone']}` → exported to `photo_backbone.onnx` (**{ox['size_mb']} MB**) + `photo_heads.json` (393 KB).
- ONNX vs PyTorch numerical parity: `max|d_embed| = {ox['max_embed_diff']:.2e}`, `max|d_pet_prob| = {ox['max_pet_prob_diff']:.2e}`.
""")

code("""# Inspect per-flag ROC-AUC for the deployed backbone
if (ART / "photo_report.json").exists():
    prep = json.loads((ART / "photo_report.json").read_text())
    sel = next(b for b in prep["backbones"] if b["backbone"] == prep["selected_backbone"])
    aucs = pd.Series(sel["flag_aucs"]).sort_values()
    ax = aucs.plot(kind="barh", figsize=(8, 4.5), color="#0f766e", xlim=(0.5, 1.0))
    ax.set_title(f"Composition Flag 5-Fold CV ROC-AUC ({sel['backbone']})")
    ax.set_xlabel("ROC-AUC"); plt.tight_layout(); plt.show()
    print(aucs.to_string())
""")

md(f"""## 3. Bot & Abuse Shield (Synthetic Benchmark, 25,000 Events)

Because real PetFinder.my transaction logs are unavailable, we document a synthetic traffic benchmark with 5 behavioral classes: normal donors (76%), **legitimate viral spikes** (9%), bot floods (6%), card-testing micro-spam (5%), and self-referral rings (4%).

| Detector | ROC-AUC | PR-AUC | F1 | Legitimate Viral FPR |
|---|---:|---:|---:|---:|
| Heuristic rule baseline | {fr['rule_baseline']['roc_auc']:.4f} | {fr['rule_baseline']['pr_auc']:.4f} | {fr['rule_baseline']['f1']:.4f} | {fr['rule_baseline']['viral_fpr']*100:.2f}% |
| IsolationForest (unsupervised) | {fr['isolation_forest']['roc_auc']:.4f} | {fr['isolation_forest']['pr_auc']:.4f} | {fr['isolation_forest']['f1']:.4f} | {fr['isolation_forest']['viral_fpr']*100:.2f}% |
| **LightGBM (deployed)** | **{fr['lightgbm']['roc_auc']:.4f}** | **{fr['lightgbm']['pr_auc']:.4f}** | **{fr['lightgbm']['f1']:.4f}** | **{fr['lightgbm']['viral_fpr']*100:.2f}%** |

> **Honest Limitation:** The synthetic distributions are cleaner than adversarial real-world bot traffic. Production deployments must recalibrate thresholds on live logs and combine this scorer with edge rate-limiting.
""")

md("""## 4. Unit Economics & Operating Cost per 1,000 Active Users / Month

| Component | PawFund Architecture | Monthly Cost / 1k Users |
|---|---|---:|
| App & model static hosting | GitHub Pages / Cloudflare Pages | **$0.00** |
| Vision inference (`efficientnet_b0`, 20.15 MB ONNX) | `onnxruntime-web` WASM (user device) | **$0.00** |
| Adoption + text + fraud models (~1.1 MB JSON) | Pure TypeScript evaluators | **$0.00** |
| **Total AI & hosting cost** | **Zero marginal server cost** | **$0.00** |

Assuming a conservative **2.5% donor conversion rate** and **RM 50 (~$11 USD) average sponsorship**, 1,000 active visitors generate **~$275 USD** gross with **~97% net margin** after standard payment gateway fees (~2.9%).

## 5. End-to-End Script Reproduction

All training, export, and JS/Python parity checks live in the public repository:
```bash
python src/embed.py mobilenetv3_large_100 efficientnet_b0
python src/train_photo.py
python src/export_onnx.py
python src/train_adoption.py
python src/train_fraud.py
python src/build_catalog.py
python src/build_reports.py
node web/tests/parity.ts   # verifies < 1e-4 max error vs Python
```
""")

nb["cells"] = cells
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
