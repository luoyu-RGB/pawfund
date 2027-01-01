"""Adoption-speed model: predicts how long a pet will stay in care.

Validation: 5-fold GroupKFold by RescuerID (a rescuer's listings never span
train/val, mimicking a brand-new rescuer using the app). Metrics: quadratic
weighted kappa (competition metric of the original challenge), multiclass
log-loss, and MAE of expected days-in-care.

Outputs (artifacts/ and web/public/models/):
  adoption_lgbm.json   LightGBM dump evaluated by web/src/gbm.ts
  text_model.json      TF-IDF vocab+idf+ridge coefs evaluated by web/src/text.ts
  adoption_report.json metrics, baselines, per-class report
  adoption_oof.csv     out-of-fold predictions for error analysis
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, log_loss, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import gbm_export
from common import ART, WEB_MODELS, SPEED_DAYS, NUM_FEATURES, CAT_FEATURES, basic_features, find, tokenize

SEED = 42
N_FOLDS = 5
WEB_MODELS.mkdir(parents=True, exist_ok=True)


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic")


def make_tfidf():
    return TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False,
                           min_df=5, max_features=3000, sublinear_tf=True, norm="l2")


def fit_text(texts, y):
    vec = make_tfidf()
    X = vec.fit_transform(texts)
    reg = Ridge(alpha=3.0, random_state=SEED).fit(X, y)
    return vec, reg


def text_oof(texts, y, groups, n=5):
    """Out-of-fold text score inside a training set (nested, leakage-free)."""
    oof = np.zeros(len(texts))
    for tr, va in GroupKFold(n_splits=n).split(texts, y, groups):
        vec, reg = fit_text(texts[tr], y[tr])
        oof[va] = reg.predict(vec.transform(texts[va]))
    return oof


def expected_days(proba):
    return proba @ SPEED_DAYS


def main():
    df = pd.read_csv(find("train.csv", "petfinder-adoption-prediction"))
    df = basic_features(df)

    img_path = ART / "adoption_image_feats.csv"
    feats = list(NUM_FEATURES)
    if img_path.exists():
        img = pd.read_csv(img_path)
        df = df.merge(img, on="PetID", how="left")
        img_cols = [c for c in img.columns if c != "PetID"]
        feats += img_cols
        print("using image features:", img_cols)

    y = df["AdoptionSpeed"].values
    groups = df["RescuerID"].values
    texts = df["Description"].fillna("").astype(str).values
    days_true = SPEED_DAYS[y]

    params = dict(objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=31,
                  min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, max_cat_to_onehot=8, cat_smooth=20, verbose=-1, seed=SEED)

    oof = np.zeros((len(df), 5))
    oof_lr = np.zeros((len(df), 5))
    best_iters = []
    gkf = GroupKFold(n_splits=N_FOLDS)
    for k, (tr, va) in enumerate(gkf.split(df, y, groups)):
        df_tr, df_va = df.iloc[tr].copy(), df.iloc[va].copy()
        # nested text score
        df_tr["text_score"] = text_oof(texts[tr], y[tr], groups[tr])
        vec, reg = fit_text(texts[tr], y[tr])
        df_va["text_score"] = reg.predict(vec.transform(texts[va]))

        dtr = lgb.Dataset(df_tr[feats], y[tr], categorical_feature=CAT_FEATURES)
        dva = lgb.Dataset(df_va[feats], y[va], categorical_feature=CAT_FEATURES)
        m = lgb.train(params, dtr, 3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        best_iters.append(m.best_iteration)
        oof[va] = m.predict(df_va[feats], num_iteration=m.best_iteration)

        # baseline: multinomial logistic regression on the same features
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        lr.fit(df_tr[feats].fillna(0), y[tr])
        oof_lr[va] = lr.predict_proba(df_va[feats].fillna(0))
        print(f"fold {k}: iters={m.best_iteration} qwk={qwk(y[va], oof[va].argmax(1)):.4f}")

    # --- metrics -----------------------------------------------------------
    prior = np.bincount(y, minlength=5) / len(y)
    rep = {}

    def summarize(name, proba):
        pred = proba.argmax(1)
        ed = expected_days(proba)
        rep[name] = dict(
            qwk_argmax=round(qwk(y, pred), 4),
            logloss=round(log_loss(y, proba), 4),
            accuracy=round(float((pred == y).mean()), 4),
            mae_days=round(float(np.abs(ed - days_true).mean()), 2),
            spearman_days=round(float(pd.Series(ed).corr(pd.Series(days_true), method="spearman")), 4),
        )

    summarize("baseline_prior", np.tile(prior, (len(y), 1)))
    summarize("baseline_logreg", oof_lr)
    summarize("lightgbm", oof)

    # QWK with thresholds on expected class (the classic trick from the 2019 comp)
    ev = oof @ np.arange(5)
    th = optimize_thresholds(ev, y)
    rep["lightgbm"]["qwk_thresholded"] = round(qwk(y, np.digitize(ev, th)), 4)
    rep["lightgbm"]["thresholds"] = [round(t, 4) for t in th]
    rep["confusion_matrix"] = confusion_matrix(y, oof.argmax(1)).tolist()
    rep["best_iters"] = best_iters
    rep["n_rows"] = int(len(df))
    rep["n_rescuers"] = int(df.RescuerID.nunique())
    rep["features"] = feats

    # calibration of expected days by decile
    cal = pd.DataFrame({"pred": expected_days(oof), "true": days_true})
    cal["bin"] = pd.qcut(cal.pred, 10, labels=False, duplicates="drop")
    rep["days_calibration"] = cal.groupby("bin").agg(pred=("pred", "mean"), true=("true", "mean")).round(1).to_dict("records")
    print(json.dumps({k: rep[k] for k in ["baseline_prior", "baseline_logreg", "lightgbm"]}, indent=1))

    out = df[["PetID", "RescuerID", "Type", "Age", "PhotoAmt", "desc_len", "AdoptionSpeed"]].copy()
    out[[f"p{i}" for i in range(5)]] = oof
    out["exp_days"] = expected_days(oof)
    out.to_csv(ART / "adoption_oof.csv", index=False)

    # --- final models on all data -----------------------------------------
    df["text_score"] = text_oof(texts, y, groups)
    vec, reg = fit_text(texts, y)
    n_iter = int(np.mean(best_iters) * 1.1)
    final = lgb.train(params, lgb.Dataset(df[feats], y, categorical_feature=CAT_FEATURES), n_iter)
    imp = pd.Series(final.feature_importance("gain"), index=feats).sort_values(ascending=False)
    rep["feature_importance_gain"] = (imp / imp.sum()).round(4).to_dict()

    final.save_model(str(ART / "adoption_lgbm.txt"))
    size = gbm_export.save(final, 5, WEB_MODELS / "adoption_lgbm.json")
    print(f"adoption_lgbm.json {size/1e3:.0f} KB")

    vocab = vec.vocabulary_
    inv = sorted(vocab, key=vocab.get)
    text_model = {"vocab": inv, "idf": np.round(vec.idf_, 5).tolist(),
                  "coef": np.round(reg.coef_, 6).tolist(), "intercept": float(reg.intercept_)}
    (WEB_MODELS / "text_model.json").write_text(json.dumps(text_model, separators=(",", ":")))

    # golden test vectors so the JS port can be verified against Python
    sample = df.sample(50, random_state=1)
    golden = {"rows": sample[feats].astype(float).round(6).to_dict("records"),
              "proba": final.predict(sample[feats]).round(6).tolist(),
              "texts": texts[sample.index].tolist(),
              "text_scores": reg.predict(vec.transform(texts[sample.index])).round(6).tolist()}
    (ART / "golden_adoption.json").write_text(json.dumps(golden))
    words = pd.Series(reg.coef_, index=inv).sort_values()
    rep["text_words_faster"] = words.head(25).round(3).to_dict()
    rep["text_words_slower"] = words.tail(25).round(3).to_dict()
    (ART / "adoption_report.json").write_text(json.dumps(rep, indent=1))
    print("top features:", imp.head(10).round(0).to_dict())


def optimize_thresholds(ev, y):
    th = [0.5, 1.5, 2.5, 3.5]
    for _ in range(3):
        for i in range(4):
            best, best_t = -1, th[i]
            lo = th[i - 1] if i else 0
            hi = th[i + 1] if i < 3 else 4
            for t in np.linspace(lo, hi, 60)[1:-1]:
                cand = th.copy(); cand[i] = t
                s = qwk(y, np.digitize(ev, cand))
                if s > best:
                    best, best_t = s, t
            th[i] = best_t
    return th


if __name__ == "__main__":
    main()
