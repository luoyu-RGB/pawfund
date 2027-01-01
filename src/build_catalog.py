"""Build static demo catalog & label maps for the PawFund web app.

Uses ONLY the provided Kaggle starter dataset (zero scraping of PetFinder.my).
Outputs:
  web/public/models/labels.json        breed/color/state label lookups
  web/public/models/catalog.json       24 diverse starter pets for Donor Feed
  web/public/pets/<PetID>.jpg          resized 360px demo thumbnails
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import ART, DATA, WEB_MODELS, SPEED_DAYS, basic_features, find

ROOT = Path(__file__).resolve().parents[1]
PETS_DIR = ROOT / "web" / "public" / "pets"
PETS_DIR.mkdir(parents=True, exist_ok=True)
WEB_MODELS.mkdir(parents=True, exist_ok=True)


def main():
    breeds = pd.read_csv(find("breed_labels.csv", "petfinder-adoption-prediction"))
    colors = pd.read_csv(find("color_labels.csv", "petfinder-adoption-prediction"))
    states = pd.read_csv(find("state_labels.csv", "petfinder-adoption-prediction"))

    labels = {
        "breeds": [
            {"id": int(r.BreedID), "type": int(r.Type), "name": str(r.BreedName)}
            for r in breeds.itertuples()
        ],
        "colors": [{"id": int(r.ColorID), "name": str(r.ColorName)} for r in colors.itertuples()],
        "states": [{"id": int(r.StateID), "name": str(r.StateName)} for r in states.itertuples()],
    }
    (WEB_MODELS / "labels.json").write_text(json.dumps(labels, separators=(",", ":")))

    df = pd.read_csv(find("train.csv", "petfinder-adoption-prediction"))
    df = basic_features(df)
    oof_path = ART / "adoption_oof.csv"
    if oof_path.exists():
        oof = pd.read_csv(oof_path)[["PetID", "exp_days", "p0", "p1", "p2", "p3", "p4"]]
        df = df.merge(oof, on="PetID", how="left")
    else:
        df["exp_days"] = 45.0

    img_feat_path = ART / "adoption_image_feats.csv"
    if img_feat_path.exists():
        imf = pd.read_csv(img_feat_path)
        df = df.merge(imf, on="PetID", how="left")

    img_dir = next(p for p in DATA.rglob("train_images") if p.is_dir() and "adoption" in str(p))
    df["has_img"] = [((img_dir / f"{pid}-1.jpg").exists()) for pid in df["PetID"]]

    # Pick 24 clean, diverse pets (12 dogs, 12 cats) across adoption speeds & ages
    cand = df[df["has_img"] & df["Name"].notna() & (df["desc_len"] >= 100) & (df["desc_len"] <= 600)].copy()
    cand = cand[~cand["Name"].str.lower().isin(["no name", "no name yet", "unknown", "nameless"])]
    cand = cand[cand["Name"].str.match(r"^[A-Za-z][A-Za-z\s\-']{1,18}$")]
    # Prefer pets with higher photo quality if available
    if "img_paw_score" in cand.columns:
        cand["sort_q"] = cand["img_paw_score"].fillna(35)
    else:
        cand["sort_q"] = cand["PhotoAmt"]

    picks = []
    for sp_type in [1, 2]:
        for speed in [1, 2, 3, 4]:
            sub = cand[(cand["Type"] == sp_type) & (cand["AdoptionSpeed"] == speed)]
            sub = sub.sort_values("sort_q", ascending=False).head(3)
            picks.append(sub)
    chosen = pd.concat(picks).drop_duplicates("PetID").head(24)

    breed_map = {int(r.BreedID): str(r.BreedName) for r in breeds.itertuples()}
    state_map = {int(r.StateID): str(r.StateName) for r in states.itertuples()}
    rng = np.random.default_rng(7)

    catalog = []
    for r in chosen.itertuples():
        src = img_dir / f"{r.PetID}-1.jpg"
        dst = PETS_DIR / f"{r.PetID}.jpg"
        im = Image.open(src).convert("RGB")
        im.thumbnail((420, 420), Image.BILINEAR)
        im.save(dst, quality=82, optimize=True)

        daily_cost = 12.0 if r.Type == 1 else 7.5  # RM/day shelter estimate
        med_gap = 0.0
        if r.Vaccinated != 1:
            med_gap += 65.0
        if r.Dewormed != 1:
            med_gap += 25.0
        if r.Sterilized != 1:
            med_gap += 180.0 if r.Type == 1 else 110.0
        if r.Health == 2:
            med_gap += 250.0
        elif r.Health == 3:
            med_gap += 600.0
        exp_days = float(r.exp_days) if not np.isnan(r.exp_days) else 45.0
        goal_rm = int(round((exp_days * daily_cost + med_gap) / 10.0) * 10)
        goal_rm = max(80, min(goal_rm, 3500))
        raised_rm = int(round(goal_rm * rng.uniform(0.12, 0.78) / 5.0) * 5)

        catalog.append({
            "id": str(r.PetID),
            "name": str(r.Name).strip(),
            "type": int(r.Type),
            "breed": breed_map.get(int(r.Breed1), "Mixed Breed"),
            "age_months": int(r.Age),
            "gender": int(r.Gender),
            "state": state_map.get(int(r.State), "Malaysia"),
            "vaccinated": int(r.Vaccinated),
            "dewormed": int(r.Dewormed),
            "sterilized": int(r.Sterilized),
            "health": int(r.Health),
            "photo_amt": int(r.PhotoAmt),
            "description": str(r.Description).strip()[:320],
            "image": f"./pets/{r.PetID}.jpg",
            "exp_days": round(exp_days, 1),
            "daily_cost_rm": daily_cost,
            "med_gap_rm": round(med_gap, 0),
            "goal_rm": goal_rm,
            "raised_rm": raised_rm,
            "paw_score": round(float(getattr(r, "img_paw_score", 40.0) or 40.0), 1),
            "is_senior": bool(r.Age >= 60),
            "is_urgent": bool(exp_days >= 65 or r.Health >= 2),
        })

    (WEB_MODELS / "catalog.json").write_text(json.dumps(catalog, indent=1))
    print(f"labels.json + catalog.json ({len(catalog)} pets) written to {WEB_MODELS}")


if __name__ == "__main__":
    main()
