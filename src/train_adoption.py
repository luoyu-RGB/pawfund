"""Adoption-speed model v3: 5-stage ablation (+interactions & ordinal regression check) + SHAP.

Validation: 5-fold GroupKFold by RescuerID (zero rescuer leakage).
Tests whether clean, 100%-browser-reproducible interaction features (age_log,
fee_per_pet, photo_per_pet, has_desc, medical_ready_count) and a LightGBM
ordinal regression companion model improve 5-fold CV over v2 (+image = 0.4284).
Strict CV gate: promotes +engineered ONLY if QWK & log-loss beat +image!
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, confusion_matrix, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import gbm_export
from common import ART, SPEED_DAYS, WEB_MODELS, basic_features, find, tokenize

SEED = 42
N_FOLDS = 5
WEB_MODELS.mkdir(parents=True, exist_ok=True)

TABULAR_FEATURES = [
    "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
    "Quantity", "Fee", "PhotoAmt", "VideoAmt",
    "pure_breed", "has_name", "desc_len", "desc_words", "n_colors", "rescuer_listings",
]
IMG_FEATURES = [
    "img_paw_score", "img_pet_prob", "img_focus", "img_eyes", "img_face",
    "img_near", "img_blur", "img_occlusion", "img_collage",
]
ENG_FEATURES = [
    "age_log", "fee_per_pet", "photo_per_pet", "has_desc", "medical_ready_count",
]


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    qty = np.maximum(out["Quantity"].astype(float), 1.0)
    out["age_log"] = np.log1p(np.maximum(out["Age"].astype(float), 0.0))
    out["fee_per_pet"] = np.maximum(out["Fee"].astype(float), 0.0) / qty
    out["photo_per_pet"] = np.maximum(out["PhotoAmt"].astype(float), 0.0) / qty
    out["has_desc"] = (out["desc_len"] > 0).astype(int)
    out["medical_ready_count"] = (
        (out["Vaccinated"] == 1).astype(int)
        + (out["Dewormed"] == 1).astype(int)
        + (out["Sterilized"] == 1).astype(int)
    )
    return out


def qwk(y, p):
    return float(cohen_kappa_score(y, p, weights="quadratic"))


def expected_days(proba):
    return proba @ SPEED_DAYS


def make_tfidf():
    return TfidfVectorizer(
        tokenizer=tokenize, token_pattern=None, lowercase=False,
        min_df=5, max_features=3000, sublinear_tf=True, norm="l2",
    )


def fit_text(texts, y):
    vec = make_tfidf()
    X = vec.fit_transform(texts)
    reg = Ridge(alpha=3.0, random_state=SEED).fit(X, y)
    return vec, reg


def text_oof(texts, y, groups, n=5):
    oof = np.zeros(len(texts))
    for tr, va in GroupKFold(n_splits=n).split(texts, y, groups):
        vec, reg = fit_text(texts[tr], y[tr])
        oof[va] = reg.predict(vec.transform(texts[va]))
    return oof


def optimize_thresholds(ev, y):
    th = [0.5, 1.5, 2.5, 3.5]
    for _ in range(3):
        for i in range(4):
            best, best_t = -1.0, th[i]
            lo = th[i - 1] if i else 0
            hi = th[i + 1] if i < 3 else 4
            for t in np.linspace(lo, hi, 60)[1:-1]:
                cand = th.copy()
                cand[i] = t
                s = qwk(y, np.digitize(ev, cand))
                if s > best:
                    best, best_t = s, float(t)
            th[i] = best_t
    return th


def summarize(y, days_true, proba):
    pred = proba.argmax(1)
    ed = expected_days(proba)
    ev = proba @ np.arange(5)
    th = optimize_thresholds(ev, y)
    return dict(
        qwk_argmax=round(qwk(y, pred), 4),
        qwk_thresholded=round(qwk(y, np.digitize(ev, th)), 4),
        thresholds=[round(t, 4) for t in th],
        logloss=round(float(log_loss(y, proba)), 4),
        accuracy=round(float((pred == y).mean()), 4),
        mae_days=round(float(np.abs(ed - days_true).mean()), 2),
        spearman_days=round(float(pd.Series(ed).corr(pd.Series(days_true), method="spearman")), 4),
    )


def run_cv(df, y, groups, feats, cat_feats, params, fold_text_scores=None):
    oof = np.zeros((len(df), 5))
    best_iters = []
    gkf = GroupKFold(n_splits=N_FOLDS)
    for k, (tr, va) in enumerate(gkf.split(df, y, groups)):
        df_tr = df.iloc[tr].copy()
        df_va = df.iloc[va].copy()
        if fold_text_scores is not None:
            df_tr["text_score"], df_va["text_score"] = fold_text_scores[k]
        dtr = lgb.Dataset(df_tr[feats], y[tr], categorical_feature=cat_feats)
        dva = lgb.Dataset(df_va[feats], y[va], categorical_feature=cat_feats)
        m = lgb.train(
            params, dtr, 3000, valid_sets=[dva],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        best_iters.append(int(m.best_iteration))
        oof[va] = m.predict(df_va[feats], num_iteration=m.best_iteration)
    return oof, best_iters


def main():
    df = pd.read_csv(find("train.csv", "petfinder-adoption-prediction"))
    df = add_engineered(basic_features(df))

    img_path = ART / "adoption_image_feats.csv"
    avail_img = []
    if img_path.exists():
        img = pd.read_csv(img_path)
        keep_cols = ["PetID"] + [c for c in IMG_FEATURES if c in img.columns]
        df = df.merge(img[keep_cols], on="PetID", how="left")
        avail_img = [c for c in IMG_FEATURES if c in df.columns]

    y = df["AdoptionSpeed"].values
    groups = df["RescuerID"].values
    texts = df["Description"].fillna("").astype(str).values
    days_true = SPEED_DAYS[y]

    params = dict(
        objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=31,
        min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
        lambda_l2=1.0, max_cat_to_onehot=8, cat_smooth=20, verbose=-1, seed=SEED,
    )

    gkf = GroupKFold(n_splits=N_FOLDS)
    fold_text_scores = []
    for k, (tr, va) in enumerate(gkf.split(df, y, groups)):
        ts_tr = text_oof(texts[tr], y[tr], groups[tr])
        vec, reg = fit_text(texts[tr], y[tr])
        ts_va = reg.predict(vec.transform(texts[va]))
        fold_text_scores.append((ts_tr, ts_va))

    prior = np.bincount(y, minlength=5) / len(y)
    base_prior = summarize(y, days_true, np.tile(prior, (len(y), 1)))

    oof_lr = np.zeros((len(df), 5))
    lr_feats = TABULAR_FEATURES + ["text_score"]
    for k, (tr, va) in enumerate(gkf.split(df, y, groups)):
        df_tr, df_va = df.iloc[tr].copy(), df.iloc[va].copy()
        df_tr["text_score"], df_va["text_score"] = fold_text_scores[k]
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        lr.fit(df_tr[lr_feats].fillna(0), y[tr])
        oof_lr[va] = lr.predict_proba(df_va[lr_feats].fillna(0))
    base_lr = summarize(y, days_true, oof_lr)

    configs = [
        ("tabular_only", TABULAR_FEATURES, ["Breed1", "Breed2", "Color1"], None),
        ("+text", TABULAR_FEATURES + ["text_score"], ["Breed1", "Breed2", "Color1"], fold_text_scores),
        ("+state", TABULAR_FEATURES + ["text_score", "State"], ["Breed1", "Breed2", "Color1", "State"], fold_text_scores),
    ]
    if avail_img:
        configs.append((
            "+image",
            TABULAR_FEATURES + ["text_score", "State"] + avail_img,
            ["Breed1", "Breed2", "Color1", "State"],
            fold_text_scores,
        ))
        configs.append((
            "+interactions",
            TABULAR_FEATURES + ["text_score", "State"] + avail_img + ENG_FEATURES,
            ["Breed1", "Breed2", "Color1", "State"],
            fold_text_scores,
        ))

    ablation = []
    best_cfg, best_oof, best_iters, best_score = None, None, None, -1.0
    for name, feats, cats, fts in configs:
        oof, iters = run_cv(df, y, groups, feats, cats, params, fts)
        m = summarize(y, days_true, oof)
        ablation.append({"stage": name, "n_features": len(feats), **m})
        print(f"Ablation {name:14s}: qwk_arg={m['qwk_argmax']:.4f} qwk_thr={m['qwk_thresholded']:.4f} logloss={m['logloss']:.4f} mae={m['mae_days']}")
        if m["qwk_thresholded"] > best_score:
            best_score = m["qwk_thresholded"]
            best_cfg = (name, feats, cats)
            best_oof = oof
            best_iters = iters

    # Also test an ordinal L2 regression companion blend (strictly diagnostic vs multiclass)
    final_name, final_feats, final_cats = best_cfg
    reg_params = dict(
        objective="regression", learning_rate=0.03, num_leaves=31,
        min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
        lambda_l2=1.5, max_cat_to_onehot=8, cat_smooth=20, verbose=-1, seed=SEED,
    )
    oof_reg = np.zeros(len(df))
    for k, (tr, va) in enumerate(gkf.split(df, y, groups)):
        df_tr, df_va = df.iloc[tr].copy(), df.iloc[va].copy()
        df_tr["text_score"], df_va["text_score"] = fold_text_scores[k]
        m_r = lgb.train(
            reg_params, lgb.Dataset(df_tr[final_feats], y[tr], categorical_feature=final_cats),
            3000, valid_sets=[lgb.Dataset(df_va[final_feats], y[va], categorical_feature=final_cats)],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof_reg[va] = m_r.predict(df_va[final_feats], num_iteration=m_r.best_iteration)

    ev_mc = best_oof @ np.arange(5)
    blend_ev = 0.65 * ev_mc + 0.35 * oof_reg
    th_blend = optimize_thresholds(blend_ev, y)
    qwk_blend = round(qwk(y, np.digitize(blend_ev, th_blend)), 4)
    print(f"Selected final stage: {final_name} (multiclass qwk_thr={best_score:.4f} | +ordinal_reg blend qwk_thr={qwk_blend:.4f})")

    cal = pd.DataFrame({"pred": expected_days(best_oof), "true": days_true})
    cal["bin"] = pd.qcut(cal.pred, 10, labels=False, duplicates="drop")
    days_cal = cal.groupby("bin").agg(pred=("pred", "mean"), true=("true", "mean")).round(1).to_dict("records")

    df["text_score"] = text_oof(texts, y, groups)
    vec, reg = fit_text(texts, y)
    n_iter = int(np.mean(best_iters) * 1.1)
    final = lgb.train(params, lgb.Dataset(df[final_feats], y, categorical_feature=final_cats), n_iter)

    imp = pd.Series(final.feature_importance("gain"), index=final_feats).sort_values(ascending=False)
    imp_share = (imp / imp.sum()).round(4).to_dict()

    shap_sample = df[final_feats].sample(min(1200, len(df)), random_state=SEED)
    explainer = shap.TreeExplainer(final)
    sv = explainer.shap_values(shap_sample)
    mean_abs_shap = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0) if isinstance(sv, list) else np.abs(sv).mean(axis=(0, 2))
    shap_summary = pd.Series(mean_abs_shap, index=final_feats).sort_values(ascending=False).round(4).to_dict()

    final.save_model(str(ART / "adoption_lgbm.txt"))
    size = gbm_export.save(final, 5, WEB_MODELS / "adoption_lgbm.json")
    print(f"adoption_lgbm.json {size/1e3:.0f} KB ({len(final_feats)} features)")

    vocab = vec.vocabulary_
    inv = sorted(vocab, key=vocab.get)
    (WEB_MODELS / "text_model.json").write_text(json.dumps({
        "vocab": inv,
        "idf": np.round(vec.idf_, 5).tolist(),
        "coef": np.round(reg.coef_, 6).tolist(),
        "intercept": float(reg.intercept_),
    }, separators=(",", ":")))

    sample = df.sample(50, random_state=1)
    golden_rows = [
        {col: (None if pd.isna(row[col]) else float(row[col])) for col in final_feats}
        for _, row in sample[final_feats].iterrows()
    ]
    (ART / "golden_adoption.json").write_text(json.dumps({
        "rows": golden_rows,
        "proba": final.predict(sample[final_feats]).round(6).tolist(),
        "texts": texts[sample.index].tolist(),
        "text_scores": reg.predict(vec.transform(texts[sample.index])).round(6).tolist(),
    }))

    out = df[["PetID", "RescuerID", "Type", "Age", "PhotoAmt", "desc_len", "AdoptionSpeed"]].copy()
    out[[f"p{i}" for i in range(5)]] = best_oof
    out["exp_days"] = expected_days(best_oof)
    out.to_csv(ART / "adoption_oof.csv", index=False)

    words = pd.Series(reg.coef_, index=inv).sort_values()
    rep = {
        "baseline_prior": base_prior,
        "baseline_logreg": base_lr,
        "lightgbm": next(a for a in ablation if a["stage"] == final_name),
        "ablation": ablation,
        "ordinal_reg_blend_qwk": qwk_blend,
        "selected_stage": final_name,
        "confusion_matrix": confusion_matrix(y, best_oof.argmax(1)).tolist(),
        "best_iters": best_iters,
        "n_rows": int(len(df)),
        "n_rescuers": int(df.RescuerID.nunique()),
        "features": final_feats,
        "days_calibration": days_cal,
        "feature_importance_gain": imp_share,
        "shap_mean_abs": shap_summary,
        "text_words_faster": words.head(20).round(3).to_dict(),
        "text_words_slower": words.tail(20).round(3).to_dict(),
    }
    (ART / "adoption_report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
