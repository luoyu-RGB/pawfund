"""Shared paths and feature definitions for PawFund.

Every feature here must be something a rescuer can enter in the web form
(or that the browser can compute), so the trained model can run client-side.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ART = ROOT / "artifacts"
WEB_MODELS = ROOT / "web" / "public" / "models"
ART.mkdir(exist_ok=True)


def find(name: str, under: str = "") -> Path:
    """Locate a data file regardless of how kaggle nested the download."""
    hits = sorted((DATA / under).rglob(name)) if (DATA / under).exists() else []
    if not hits:
        raise FileNotFoundError(f"{name} not found under {DATA / under}")
    return hits[0]


# AdoptionSpeed class -> representative days in care (documented assumption):
# 0 same day, 1 = 1-7 days, 2 = 8-30, 3 = 31-90, 4 = not adopted after 100 days.
# For class 4 we assume 150 days (a rescuer typically keeps fostering).
SPEED_DAYS = np.array([0.5, 4.0, 19.0, 60.0, 150.0])

TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(text: str):
    """Must match web/src/text.ts exactly."""
    return TOKEN_RE.findall((text or "").lower())


NUM_FEATURES = [
    "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
    "Quantity", "Fee", "PhotoAmt", "VideoAmt",
    # derived
    "pure_breed", "has_name", "desc_len", "desc_words", "n_colors", "rescuer_listings",
    "text_score",
]
CAT_FEATURES = ["Breed1", "Breed2", "Color1"]


def basic_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    desc = out["Description"].fillna("").astype(str)
    name = out["Name"].fillna("").astype(str).str.strip().str.lower()
    out["pure_breed"] = ((out["Breed2"] == 0) | (out["Breed2"] == out["Breed1"])).astype(int) * (out["Breed1"] != 307).astype(int)
    out["has_name"] = (~name.isin(["", "no name", "no name yet", "unknown", "nameless"])).astype(int)
    out["desc_len"] = desc.str.len()
    out["desc_words"] = desc.map(lambda s: len(tokenize(s)))
    out["n_colors"] = (out[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    if "RescuerID" in out:
        out["rescuer_listings"] = out.groupby("RescuerID")["PetID"].transform("count")
    out["PhotoAmt"] = out["PhotoAmt"].astype(float)
    return out
