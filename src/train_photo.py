"""Train photo quality, composition, and species heads on frozen embeddings.

Compares backbones on 5-fold CV:
  * Pawpularity score regression (RMSE, Spearman r) vs mean baseline
  * 12 binary composition flags (ROC-AUC) — used for actionable photo tips
  * Dog vs Cat classification on Adoption photos (ROC-AUC)

Exports the chosen browser backbone's linear heads to web/public/models/photo_heads.json
and writes artifacts/adoption_image_feats.csv for feeding into train_adoption.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from common import ART, WEB_MODELS, find

EMB = ART / "emb"
FLAGS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
# Short keys used in JSON & frontend
FLAG_KEYS = [
    "focus", "eyes", "face", "near", "action", "accessory",
    "group", "collage", "human", "occlusion", "info", "blur",
]
SEED = 42
WEB_MODELS.mkdir(parents=True, exist_ok=True)


def eval_backbone(name: str, paw_df: pd.DataFrame, ad_df: pd.DataFrame):
    zp = np.load(EMB / f"{name}_paw.npz")
    za = np.load(EMB / f"{name}_adoption.npz")
    Xp = zp["feats"].astype(np.float32)
    Xa = za["feats"].astype(np.float32)
    pet_p = zp["pet"].astype(np.float32)
    pet_a = za["pet"].astype(np.float32)

    yp = paw_df["Pawpularity"].values.astype(np.float32)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    # Pawpularity RMSE across alphas (pick best inside CV summary)
    best_alpha, best_rmse, best_oof = 100.0, 1e9, None
    for alpha in [30.0, 100.0, 300.0, 1000.0, 3000.0]:
        oof = np.zeros(len(yp), dtype=np.float32)
        for tr, va in kf.split(Xp):
            sc = StandardScaler().fit(Xp[tr])
            reg = Ridge(alpha=alpha).fit(sc.transform(Xp[tr]), yp[tr])
            oof[va] = np.clip(reg.predict(sc.transform(Xp[va])), 1, 100)
        rmse = float(np.sqrt(mean_squared_error(yp, oof)))
        if rmse < best_rmse:
            best_rmse, best_alpha, best_oof = rmse, alpha, oof

    spearman = float(pd.Series(best_oof).corr(pd.Series(yp), method="spearman"))

    # Composition flags (5-fold CV AUC)
    flag_aucs = {}
    for col, key in zip(FLAGS, FLAG_KEYS):
        yk = paw_df[col].values.astype(int)
        oof_f = np.zeros(len(yk), dtype=np.float32)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr, va in skf.split(Xp, yk):
            sc = StandardScaler().fit(Xp[tr])
            clf = LogisticRegression(C=0.05, max_iter=500).fit(sc.transform(Xp[tr]), yk[tr])
            oof_f[va] = clf.predict_proba(sc.transform(Xp[va]))[:, 1]
        flag_aucs[key] = round(float(roc_auc_score(yk, oof_f)), 4)

    # Dog (1) vs Cat (0) on adoption photos
    ad_idx = pd.read_csv(EMB / "adoption_index.csv")
    ad_m = ad_idx.merge(ad_df[["PetID", "Type"]], on="PetID", how="left")
    ya = (ad_m["Type"].values == 1).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_sp = np.zeros(len(ya), dtype=np.float32)
    for tr, va in skf.split(Xa, ya):
        sc = StandardScaler().fit(Xa[tr])
        clf = LogisticRegression(C=0.05, max_iter=500).fit(sc.transform(Xa[tr]), ya[tr])
        oof_sp[va] = clf.predict_proba(sc.transform(Xa[va]))[:, 1]
    sp_auc = float(roc_auc_score(ya, oof_sp))

    return dict(
        backbone=name,
        embed_dim=int(Xp.shape[1]),
        paw_alpha=best_alpha,
        paw_rmse=round(best_rmse, 4),
        paw_spearman=round(spearman, 4),
        mean_flag_auc=round(float(np.mean(list(flag_aucs.values()))), 4),
        flag_aucs=flag_aucs,
        species_auc=round(sp_auc, 4),
        pet_prob_paw_median=round(float(np.median(pet_p)), 4),
        pet_prob_ad_median=round(float(np.median(pet_a)), 4),
    )


def fit_and_export(name: str, paw_df: pd.DataFrame, ad_df: pd.DataFrame, best_alpha: float):
    zp = np.load(EMB / f"{name}_paw.npz")
    za = np.load(EMB / f"{name}_adoption.npz")
    Xp = zp["feats"].astype(np.float32)
    Xa = za["feats"].astype(np.float32)
    pet_a = za["pet"].astype(np.float32)
    yp = paw_df["Pawpularity"].values.astype(np.float32)

    sc_p = StandardScaler().fit(Xp)
    Xps = sc_p.transform(Xp)
    paw_reg = Ridge(alpha=best_alpha).fit(Xps, yp)

    heads = {
        "backbone": name,
        "embed_dim": int(Xp.shape[1]),
        "input_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "scaler_mean": np.round(sc_p.mean_, 6).tolist(),
        "scaler_scale": np.round(sc_p.scale_, 6).tolist(),
        "pawpularity": {
            "coef": np.round(paw_reg.coef_, 6).tolist(),
            "intercept": round(float(paw_reg.intercept_), 6),
        },
        "flags": {},
    }

    ad_idx = pd.read_csv(EMB / "adoption_index.csv")
    img_feats = pd.DataFrame({
        "PetID": ad_idx["PetID"],
        "img_paw_score": np.clip(paw_reg.predict(sc_p.transform(Xa)), 1, 100),
        "img_pet_prob": pet_a,
    })

    for col, key in zip(FLAGS, FLAG_KEYS):
        yk = paw_df[col].values.astype(int)
        clf = LogisticRegression(C=0.05, max_iter=500).fit(Xps, yk)
        heads["flags"][key] = {
            "coef": np.round(clf.coef_[0], 6).tolist(),
            "intercept": round(float(clf.intercept_[0]), 6),
        }
        img_feats[f"img_{key}"] = clf.predict_proba(sc_p.transform(Xa))[:, 1]

    # Species head (dog=1, cat=0) trained on standardized adoption embeddings
    # To share one scaler in browser, transform Xa using sc_p!
    ad_m = ad_idx.merge(ad_df[["PetID", "Type"]], on="PetID", how="left")
    ya = (ad_m["Type"].values == 1).astype(int)
    sp_clf = LogisticRegression(C=0.05, max_iter=500).fit(sc_p.transform(Xa), ya)
    heads["dog_prob"] = {
        "coef": np.round(sp_clf.coef_[0], 6).tolist(),
        "intercept": round(float(sp_clf.intercept_[0]), 6),
    }

    out_json = WEB_MODELS / "photo_heads.json"
    out_json.write_text(json.dumps(heads, separators=(",", ":")))
    img_feats.to_csv(ART / "adoption_image_feats.csv", index=False)

    # Save golden vectors for parity check against JS linear heads
    sample_idx = np.linspace(0, len(Xp) - 1, 20, dtype=int)
    golden = {
        "feats": Xp[sample_idx].round(5).tolist(),
        "paw": np.clip(paw_reg.predict(Xps[sample_idx]), 1, 100).round(5).tolist(),
        "blur": (1 / (1 + np.exp(-(Xps[sample_idx] @ np.array(heads["flags"]["blur"]["coef"]) + heads["flags"]["blur"]["intercept"])))).round(5).tolist(),
        "eyes": (1 / (1 + np.exp(-(Xps[sample_idx] @ np.array(heads["flags"]["eyes"]["coef"]) + heads["flags"]["eyes"]["intercept"])))).round(5).tolist(),
    }
    (ART / "golden_photo_heads.json").write_text(json.dumps(golden))
    print(f"exported {out_json} ({out_json.stat().st_size/1e3:.1f} KB) and adoption_image_feats.csv ({len(img_feats)} rows)")


def main():
    deploy_name = sys.argv[1] if len(sys.argv) > 1 else None
    paw_csv = find("train.csv", "petfinder-pawpularity-score")
    paw_df = pd.read_csv(paw_csv)
    paw_idx = pd.read_csv(EMB / "paw_index.csv")
    paw_df = paw_idx[["Id"]].merge(paw_df, on="Id", how="left")
    ad_df = pd.read_csv(find("train.csv", "petfinder-adoption-prediction"))

    baseline_rmse = float(np.std(paw_df["Pawpularity"].values))
    print(f"Pawpularity baseline (predict mean) RMSE: {baseline_rmse:.4f}")

    available = sorted(p.stem.replace("_paw", "") for p in EMB.glob("*_paw.npz"))
    results = []
    for name in available:
        if not (EMB / f"{name}_adoption.npz").exists():
            continue
        r = eval_backbone(name, paw_df, ad_df)
        results.append(r)
        print(f"{name:24s} dim={r['embed_dim']:4d} rmse={r['paw_rmse']:.4f} spearman={r['paw_spearman']:.4f} flag_auc={r['mean_flag_auc']:.4f} sp_auc={r['species_auc']:.4f}")

    if not results:
        raise SystemExit("No embeddings found in artifacts/emb/")

    if deploy_name:
        chosen = next(r for r in results if r["backbone"] == deploy_name)
    else:
        chosen = min(results, key=lambda r: r["paw_rmse"])

    print(f"Selected deploy backbone: {chosen['backbone']} (RMSE {chosen['paw_rmse']} vs mean {baseline_rmse:.4f})")
    fit_and_export(chosen["backbone"], paw_df, ad_df, chosen["paw_alpha"])

    report = {
        "n_paw": int(len(paw_df)),
        "baseline_mean_rmse": round(baseline_rmse, 4),
        "selected_backbone": chosen["backbone"],
        "backbones": results,
    }
    (ART / "photo_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
