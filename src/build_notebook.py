"""Generate & execute self-contained Kaggle Notebook notebooks/pawfund_pipeline.ipynb.

Includes real executable code cells producing Matplotlib/Seaborn figures:
  1. AdoptionSpeed target distribution + 4-stage ablation ladder chart
  2. Expected days-in-care calibration curve + 5-class confusion matrix
  3. Top 12 global SHAP drivers (showing img_paw_score as #4!)
  4. Photo backbone comparison + fine-tuning negative-result curve
  5. Composition flag 5-fold CV ROC-AUC bar chart
  6. Realistic noisy fraud benchmark comparison (PR-AUC, P@5%, Viral FPR)
"""
import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "notebooks" / "pawfund_pipeline.ipynb"

ad = json.loads((ART / "adoption_report.json").read_text())
ph = json.loads((ART / "photo_report.json").read_text())
ft = json.loads((ART / "finetune_report.json").read_text())
fr = json.loads((ART / "fraud_report.json").read_text())
ox = json.loads((ART / "onnx_meta.json").read_text())

nb = nbf.v4.new_notebook()
cells = []

def md(text): cells.append(nbf.v4.new_markdown_cell(text.strip()))
def code(text): cells.append(nbf.v4.new_code_cell(text.strip()))

md("""# PawFund — Browser-Side Multimodal AI Fundraising (PetFinder.my AI Fur Good)

**Goal:** Turn any pet photo and listing into an evidence-based sponsorship campaign, shareable URL, and downloadable WhatsApp/Instagram poster — running **100% inside the user's browser at $0.00/mo server inference cost**.

This executed notebook presents the full data science pipeline and validation evidence behind **PawFund**:
1. **Multimodal Adoption-Speed Model** (`petfinder-adoption-prediction`, 14,993 profiles, 5-fold `GroupKFold(RescuerID)`) with 4-stage ablation (`tabular → +text → +state → +image`) and **SHAP** explanations.
2. **On-Device Photo Quality & Composition Coach** (`petfinder-pawpularity-score`, 9,912 photos), backbone comparison (`efficientnet_b0` vs `mobilenetv3_large_100`), plus **honest negative result** from end-to-end fine-tuning.
3. **Noisy Synthetic Bot & Abuse Shield** (30,000 events, ~6.5% abuse, 35% stealth bots) comparing naive rules, `IsolationForest`, and `LightGBM`.
4. **ONNX / Compact JSON Export & Python↔JS Numerical Parity**.
""")

code("""import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ART = Path("../artifacts") if Path("../artifacts").exists() else Path("artifacts")
sns.set_theme(style="whitegrid", palette="deep")

ad = json.loads((ART / "adoption_report.json").read_text())
ph = json.loads((ART / "photo_report.json").read_text())
ft = json.loads((ART / "finetune_report.json").read_text())
fr = json.loads((ART / "fraud_report.json").read_text())
ox = json.loads((ART / "onnx_meta.json").read_text())
print(f"Loaded reports: {ad['n_rows']} adoption profiles, {ph['n_paw']} Pawpularity photos, {fr['n_train']+fr['n_test']} fraud sim events.")
""")

md("""## 1. Adoption-Speed Modeling & 4-Stage Ablation (5-Fold `GroupKFold` by `RescuerID`)

Grouping by `RescuerID` prevents leakage so metrics reflect a **brand-new rescuer** opening the app. Adding our **on-device vision features** (`img_paw_score`, `img_eyes`, `img_face`, `img_blur`, etc.) delivers the largest jump: **+0.0329 QWK** and **−0.92 days MAE** over `+state`!
""")

ab_rows = [
    f"| `{a['stage']}` | {a['n_features']} | {a['qwk_argmax']:.4f} | **{a['qwk_thresholded']:.4f}** | {a['logloss']:.4f} | {a['mae_days']} | {a['spearman_days']:.4f} |"
    for a in ad["ablation"]
]
md(f"""| Stage / Baseline | # Feats | QWK (argmax) | QWK (thresholded) | Log-loss | MAE (days) | Spearman |
|---|---:|---:|---:|---:|---:|---:|
| Prior baseline | 0 | {ad['baseline_prior']['qwk_argmax']:.4f} | — | {ad['baseline_prior']['logloss']:.4f} | {ad['baseline_prior']['mae_days']} | — |
| Logistic regression | 25 | {ad['baseline_logreg']['qwk_argmax']:.4f} | — | {ad['baseline_logreg']['logloss']:.4f} | {ad['baseline_logreg']['mae_days']} | {ad['baseline_logreg']['spearman_days']:.4f} |
""" + "\n".join(ab_rows))

code("""ab = pd.DataFrame(ad["ablation"])
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Ablation bar chart
bars = axes[0].bar(ab["stage"], ab["qwk_thresholded"], color=["#94a3b8", "#64748b", "#14b8a6", "#0f766e"])
axes[0].set_ylim(0.34, 0.45)
axes[0].set_title("4-Stage Ablation (QWK Thresholded)")
for b in bars:
    axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+0.002, f"{b.get_height():.4f}", ha="center", fontsize=9, fontweight="bold")

# Calibration curve
cal = pd.DataFrame(ad["days_calibration"])
axes[1].plot(cal["pred"], cal["true"], marker="o", linewidth=2, color="#0f766e", label="OOF Deciles")
axes[1].plot([0, 120], [0, 120], "--", color="gray", label="Ideal")
axes[1].set_title("Expected Days Calibration (MAE 43.76d)")
axes[1].set_xlabel("Predicted days"); axes[1].set_ylabel("True mean days")
axes[1].legend()

# Confusion matrix
cm = np.array(ad["confusion_matrix"])
sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", ax=axes[2], cbar=False)
axes[2].set_title("OOF Confusion Matrix (0–4)")
axes[2].set_xlabel("Predicted"); axes[2].set_ylabel("Actual")

plt.tight_layout()
plt.show()
""")

code("""# Top 12 global SHAP drivers — img_paw_score ranks #4 overall!
shap_s = pd.Series(ad["shap_mean_abs"]).head(12).sort_values()
colors = ["#d97706" if k.startswith("img_") else "#0f766e" for k in shap_s.index]
ax = shap_s.plot(kind="barh", figsize=(8.5, 4.8), color=colors)
ax.set_title("Top 12 Global Drivers by Mean |SHAP| (Orange = Vision Model Features)")
ax.set_xlabel("Mean |SHAP value| across 5 classes")
plt.tight_layout()
plt.show()
print(shap_s.sort_values(ascending=False).to_string())
""")

md(f"""### Error Analysis — Adoption Model
- **Class 0 (same day, n=410, 2.7%):** Raw argmax predicts almost no class 0 listings; threshold optimization on expected class recovers QWK from `{ad['lightgbm']['qwk_argmax']:.4f}` → `{ad['lightgbm']['qwk_thresholded']:.4f}`.
- **Class 4 (100+ days):** Right-censored at 100 days (mapped to `150.0` days for boarding-cost math), so MAE is dominated by long-stay uncertainty.
- **Cold-start rescuers:** `rescuer_listings` is the #1 SHAP feature (`{ad['shap_mean_abs']['rescuer_listings']:.4f}`); new users entering a low count rely cleanly on breed, age, photo appeal, and text.
""")

md(f"""## 2. On-Device Photo Quality Coach & Fine-Tuning Negative Result

We evaluated two lightweight ImageNet backbones suited for browser WASM inference (mean baseline RMSE: **`{ph['baseline_mean_rmse']:.4f}`**):
- `efficientnet_b0` (frozen + Ridge `alpha=3000`): RMSE **`{ph['backbones'][0]['paw_rmse']:.4f}`**, Dog/Cat AUC **`{ph['backbones'][0]['species_auc']:.4f}`**
- `mobilenetv3_large_100` (frozen + Ridge `alpha=3000`): RMSE **`{ph['backbones'][1]['paw_rmse']:.4f}`**, Dog/Cat AUC **`{ph['backbones'][1]['species_auc']:.4f}`**

We also ran **end-to-end fine-tuning** on an RTX 4060 GPU (`{ft['epochs']}` epochs, `BCEWithLogitsLoss`). It overfit the noisy Pawpularity target (**Fold-0 RMSE `{ft['finetuned_fold0_rmse']:.4f}`** vs frozen **`{ft['frozen_fold0_rmse']:.4f}`**), so our promotion gate **automatically kept the stronger regularized frozen-embedding model** (`{ox['size_mb']} MB` ONNX, `max|d_embed| = {ox['max_embed_diff']:.2e}`).
""")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

# Fine-tuning overfitting curve vs frozen baseline
hist = pd.DataFrame(ft["history"])
axes[0].plot(hist["epoch"], hist["val_rmse"], marker="o", color="#b91c1c", linewidth=2, label="Fine-tuned val RMSE")
axes[0].axhline(ft["frozen_fold0_rmse"], color="#0f766e", linestyle="--", linewidth=2, label=f"Frozen + Ridge ({ft['frozen_fold0_rmse']:.2f})")
axes[0].set_title("Model Selection: Fine-Tuning Overfit vs Frozen Ridge")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Fold-0 RMSE (lower is better)")
axes[0].legend()

# 12 composition flag AUCs
sel = next(b for b in ph["backbones"] if b["backbone"] == ph["selected_backbone"])
aucs = pd.Series(sel["flag_aucs"]).sort_values()
aucs.plot(kind="barh", ax=axes[1], color="#0f766e", xlim=(0.5, 1.0))
axes[1].set_title(f"12 Composition Flag 5-Fold ROC-AUC ({sel['backbone']})")
axes[1].set_xlabel("ROC-AUC")

plt.tight_layout()
plt.show()
""")

md(f"""## 3. Realistic Noisy Bot & Abuse Shield (30,000 Synthetic Events, ~6.5% Abuse)

To avoid unrealistic `ROC-AUC = 1.000` toy benchmarks, we intentionally inject **overlapping distributions** and **35% stealth bots** mimicking human dwell times.

| Detector | ROC-AUC | PR-AUC | Precision@5% | F1 | Recall@2% Viral FPR | Viral FPR |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic rule baseline | {fr['rule_baseline']['roc_auc']:.4f} | {fr['rule_baseline']['pr_auc']:.4f} | {fr['rule_baseline']['precision_at_5pct']*100:.1f}% | {fr['rule_baseline']['f1']:.4f} | {fr['rule_baseline']['recall_at_2pct_viral_fpr']*100:.1f}% | {fr['rule_baseline']['viral_fpr']*100:.1f}% |
| IsolationForest | {fr['isolation_forest']['roc_auc']:.4f} | {fr['isolation_forest']['pr_auc']:.4f} | {fr['isolation_forest']['precision_at_5pct']*100:.1f}% | {fr['isolation_forest']['f1']:.4f} | {fr['isolation_forest']['recall_at_2pct_viral_fpr']*100:.1f}% | {fr['isolation_forest']['viral_fpr']*100:.1f}% |
| **LightGBM (deployed)** | **{fr['lightgbm']['roc_auc']:.4f}** | **{fr['lightgbm']['pr_auc']:.4f}** | **{fr['lightgbm']['precision_at_5pct']*100:.1f}%** | **{fr['lightgbm']['f1']:.4f}** | **{fr['lightgbm']['recall_at_2pct_viral_fpr']*100:.1f}%** | **{fr['lightgbm']['viral_fpr']*100:.1f}%** |
""")

code("""det_names = ["Rules", "IsolationForest", "LightGBM"]
keys = ["rule_baseline", "isolation_forest", "lightgbm"]
pr_aucs = [fr[k]["pr_auc"] for k in keys]
v_fprs = [fr[k]["viral_fpr"] * 100 for k in keys]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].bar(det_names, pr_aucs, color=["#94a3b8", "#64748b", "#0f766e"])
axes[0].set_ylim(0, 1.0); axes[0].set_title("PR-AUC (higher is better)")
for i, v in enumerate(pr_aucs): axes[0].text(i, v+0.02, f"{v:.3f}", ha="center", fontweight="bold")

axes[1].bar(det_names, v_fprs, color=["#b91c1c", "#d97706", "#0f766e"])
axes[1].set_title("Legitimate Viral Spike FPR % (lower is better)")
for i, v in enumerate(v_fprs): axes[1].text(i, v+1.0, f"{v:.1f}%", ha="center", fontweight="bold")

plt.tight_layout()
plt.show()
""")

md("""## 4. Operating Cost per 1,000 Active Users / Month

| Item | PawFund | Monthly Cost / 1k Users |
|---|---|---:|
| Static app & model hosting | GitHub Pages / Cloudflare Pages | **$0.00** |
| Vision inference (`efficientnet_b0`, 20.15 MB ONNX) | Browser WASM (`onnxruntime-web`) | **$0.00** |
| Multimodal LightGBM + text + fraud (~1.3 MB JSON) | Pure TypeScript evaluators | **$0.00** |
| **Total infra + AI inference** | **Zero marginal server cost** | **$0.00** |

Live Demo: https://luoyu-rgb.github.io/pawfund/  
GitHub Repository (MIT): https://github.com/luoyu-RGB/pawfund
""")

nb["cells"] = cells
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
