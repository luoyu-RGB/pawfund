"""Build & quantitatively validate the Shelter Twin visual retrieval index.

Reuses the exact same 1280-d frozen efficientnet_b0 ONNX embeddings already
computed in the browser (zero extra model download!):
  * Fits PCA(64) on the 9,912 Pawpularity embeddings -> L2-normalized 64-d vectors.
  * Evaluates retrieval accuracy on 3,000 held-out adoption pets (not in index):
      - Same-Species Precision@1 vs random baseline
      - Same-Breed Recall@5 vs random baseline (on non-mixed breeds)
  * Exports 120 diverse starter-dataset shelter pets + PCA projection + Pawpularity
    percentile distribution into web/public/models/twin_index.json (~60 KB)
    and copies resized 320px thumbnails to web/public/pets/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).parent))
from common import ART, DATA, WEB_MODELS, find

ROOT = Path(__file__).resolve().parents[1]
PETS_DIR = ROOT / "web" / "public" / "pets"
PETS_DIR.mkdir(parents=True, exist_ok=True)
WEB_MODELS.mkdir(parents=True, exist_ok=True)
PCA_DIM = 32
SEED = 42


def l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def main():
    paw_csv = find("train.csv", "petfinder-pawpularity-score")
    paw_df = pd.read_csv(paw_csv)
    ad_df = pd.read_csv(find("train.csv", "petfinder-adoption-prediction"))
    breeds = pd.read_csv(find("breed_labels.csv", "petfinder-adoption-prediction"))
    states = pd.read_csv(find("state_labels.csv", "petfinder-adoption-prediction"))
    breed_map = {int(r.BreedID): str(r.BreedName) for r in breeds.itertuples()}
    state_map = {int(r.StateID): str(r.StateName) for r in states.itertuples()}

    # Load frozen efficientnet_b0 embeddings (the exact deployed ONNX model!)
    zp = np.load(ART / "emb" / "efficientnet_b0_paw.npz")
    za = np.load(ART / "emb" / "efficientnet_b0_adoption.npz")
    Xp = zp["feats"].astype(np.float32)
    Xa = za["feats"].astype(np.float32)
    ad_idx = pd.read_csv(ART / "emb" / "adoption_index.csv")
    ad_m = ad_idx.merge(ad_df, on="PetID", how="left")

    oof_path = ART / "adoption_oof.csv"
    if oof_path.exists():
        oof = pd.read_csv(oof_path)[["PetID", "exp_days"]]
        ad_m = ad_m.merge(oof, on="PetID", how="left")
    else:
        ad_m["exp_days"] = 45.0

    # Fit PCA(64) on Pawpularity embeddings
    pca = PCA(n_components=PCA_DIM, random_state=SEED).fit(Xp)
    var_ratio = float(pca.explained_variance_ratio_.sum())
    Za = l2_norm(pca.transform(Xa))

    # --- Quantitative retrieval validation on held-out adoption photos ---
    # Gallery: 3,000 random adoption pets; Queries: 2,000 disjoint pets
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(ad_m))
    gal_i = perm[:3000]
    qry_i = perm[3000:5000]

    sim = Za[qry_i] @ Za[gal_i].T  # cosine similarity
    top5 = np.argsort(-sim, axis=1)[:, :5]
    top1 = top5[:, 0]

    gal_type = ad_m["Type"].values[gal_i]
    qry_type = ad_m["Type"].values[qry_i]
    gal_breed = ad_m["Breed1"].values[gal_i]
    qry_breed = ad_m["Breed1"].values[qry_i]

    sp_p1 = float((gal_type[top1] == qry_type).mean())
    sp_rand = float(np.mean(gal_type == 1) ** 2 + np.mean(gal_type == 2) ** 2)

    # Pure / specific breed recall@5 (exclude generic Mixed Breed 307 & Domestic Short Hair 266)
    spec_mask = ~np.isin(qry_breed, [307, 266, 265, 264])
    hits_b5 = [qry_breed[i] in gal_breed[top5[i]] for i in np.where(spec_mask)[0]]
    breed_r5 = float(np.mean(hits_b5))
    # Random baseline for specific breed recall@5
    rand_hits = []
    for i in np.where(spec_mask)[0]:
        r_idx = rng.choice(len(gal_i), size=5, replace=False)
        rand_hits.append(qry_breed[i] in gal_breed[r_idx])
    breed_r5_rand = float(np.mean(rand_hits))

    print(
        f"PCA({PCA_DIM}) explained_var={var_ratio:.3f} | "
        f"Same-Species P@1={sp_p1:.4f} (rand {sp_rand:.4f}) | "
        f"Specific-Breed R@5={breed_r5:.4f} (rand {breed_r5_rand:.4f})"
    )

    # --- Select 96 diverse shelter twins (48 dogs, 48 cats across breeds & colors) ---
    img_dir = next(p for p in DATA.rglob("train_images") if p.is_dir() and "adoption" in str(p))
    ad_m["row_idx"] = np.arange(len(ad_m))
    ad_m["has_img"] = [(img_dir / f"{pid}-1.jpg").exists() for pid in ad_m["PetID"]]
    ad_m["desc_str"] = ad_m["Description"].fillna("").astype(str)
    cand = ad_m[
        ad_m["has_img"]
        & ad_m["Name"].notna()
        & (ad_m["desc_str"].str.len() >= 80)
        & (ad_m["desc_str"].str.len() <= 700)
        & ad_m["Name"].astype(str).str.match(r"^[A-Za-z][A-Za-z\s\-']{1,16}$")
    ].copy()
    cand = cand[~cand["Name"].str.lower().isin(["no name", "no name yet", "unknown", "nameless"])]

    picks = []
    for sp in [1, 2]:
        sub = cand[cand["Type"] == sp]
        # Take up to 2 per breed first for rich visual diversity, then fill to 48
        diverse = sub.groupby("Breed1", group_keys=False).head(2)
        if len(diverse) >= 48:
            picks.append(diverse.sample(48, random_state=SEED + sp))
        else:
            extra = sub[~sub["PetID"].isin(diverse["PetID"])].sample(48 - len(diverse), random_state=SEED + sp)
            picks.append(pd.concat([diverse, extra]))
    chosen = pd.concat(picks).drop_duplicates("PetID").reset_index(drop=True)

    # Copy/resize thumbnails for any pet not yet in web/public/pets/
    pets_payload = []
    for r in chosen.itertuples():
        dst = PETS_DIR / f"{r.PetID}.jpg"
        if not dst.exists():
            im = Image.open(img_dir / f"{r.PetID}-1.jpg").convert("RGB")
            im.thumbnail((360, 360), Image.BILINEAR)
            im.save(dst, quality=80, optimize=True)

        daily = 12.0 if r.Type == 1 else 7.5
        med = (65 if r.Vaccinated != 1 else 0) + (25 if r.Dewormed != 1 else 0) + ((180 if r.Type == 1 else 110) if r.Sterilized != 1 else 0)
        if r.Health == 2: med += 250
        elif r.Health == 3: med += 600
        ed = float(r.exp_days) if not np.isnan(r.exp_days) else 45.0
        goal_rm = max(80, min(3500, int(round((ed * daily + med) / 10) * 10)))
        vec64 = np.round(Za[int(r.row_idx)], 4).tolist()

        pets_payload.append({
            "id": str(r.PetID),
            "name": str(r.Name).strip(),
            "type": int(r.Type),
            "breed": breed_map.get(int(r.Breed1), "Mixed Breed"),
            "age_months": int(r.Age),
            "state": state_map.get(int(r.State), "Malaysia"),
            "exp_days": round(ed, 1),
            "goal_rm": goal_rm,
            "med_gap_rm": int(med),
            "image": f"./pets/{r.PetID}.jpg",
            "vec": vec64,
        })

    # Percentile lookup (21 quantiles: 0%, 5%, ..., 100%) of Pawpularity for fun owner badge
    paw_quantiles = np.round(np.quantile(paw_df["Pawpularity"].values, np.linspace(0, 1, 21)), 2).tolist()

    index_json = {
        "dim": PCA_DIM,
        "pca_mean": np.round(pca.mean_, 4).tolist(),
        "pca_components": np.round(pca.components_, 3).tolist(),
        "paw_quantiles": paw_quantiles,
        "pets": pets_payload,
    }
    out_path = WEB_MODELS / "twin_index.json"
    out_path.write_text(json.dumps(index_json, separators=(",", ":")))
    size_kb = out_path.stat().st_size / 1024

    # Golden parity vectors (first 10 adoption embeddings -> top-1 twin id + score)
    g_embs = Xa[:10]
    g_z = l2_norm(pca.transform(g_embs))
    pet_mat = np.array([p["vec"] for p in pets_payload], dtype=np.float32)
    g_sims = g_z @ pet_mat.T
    g_top = np.argmax(g_sims, axis=1)
    (ART / "golden_twin.json").write_text(json.dumps({
        "embeds": g_embs.round(5).tolist(),
        "top_id": [pets_payload[i]["id"] for i in g_top],
        "top_sim": [round(float(g_sims[k, i]), 5) for k, i in enumerate(g_top)],
    }))

    rep = {
        "pca_dim": PCA_DIM,
        "explained_variance_ratio": round(var_ratio, 4),
        "n_gallery_val": int(len(gal_i)),
        "n_query_val": int(len(qry_i)),
        "n_index_pets": int(len(pets_payload)),
        "index_size_kb": round(size_kb, 1),
        "same_species_p1": round(sp_p1, 4),
        "same_species_random": round(sp_rand, 4),
        "specific_breed_r5": round(breed_r5, 4),
        "specific_breed_r5_random": round(breed_r5_rand, 4),
    }
    (ART / "twin_report.json").write_text(json.dumps(rep, indent=2))
    print(f"wrote {out_path} ({size_kb:.1f} KB, {len(pets_payload)} pets)")


if __name__ == "__main__":
    main()
