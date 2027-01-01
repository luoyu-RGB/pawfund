"""Extract frozen image embeddings for several candidate backbones.

Images:
  * Pawpularity train photos (9,912) -> labels: Pawpularity + 12 composition flags
  * Adoption Prediction first photo per pet (~14.6k) -> labels: Type (dog/cat), AdoptionSpeed

Also stores ImageNet logits mass on dog/cat classes ("is this a pet photo?").
Run: python src/embed.py [backbone ...]
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from common import ART, DATA, find

EMB = ART / "emb"
EMB.mkdir(parents=True, exist_ok=True)
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# ImageNet-1k: 151-268 dog breeds, 281-285 domestic cats
PET_CLASSES = list(range(151, 269)) + list(range(281, 286))

BACKBONES = {
    "mobilenetv3_large_100": "mobilenetv3_large_100.ra_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "convnext_atto": "convnext_atto.d2_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
}


def load_rgb(path: Path) -> np.ndarray:
    """Center-crop-free square letterbox resize. Must match web/src/image.ts."""
    im = Image.open(path).convert("RGB")
    im = im.resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


class ImgDS(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = (load_rgb(self.paths[i]) - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1))


def image_lists():
    paw_csv = find("train.csv", "petfinder-pawpularity-score")
    paw = pd.read_csv(paw_csv)
    paw_dir = next(p for p in (DATA).rglob("train") if p.is_dir() and "pawpularity" in str(p) and any(p.glob("*.jpg")))
    paw["path"] = [paw_dir / f"{i}.jpg" for i in paw.Id]

    ad = pd.read_csv(find("train.csv", "petfinder-adoption-prediction"))
    ad_dir = next(p for p in DATA.rglob("train_images") if p.is_dir() and "adoption" in str(p))
    ad["path"] = [ad_dir / f"{pid}-1.jpg" for pid in ad.PetID]
    ad = ad[[p.exists() for p in ad.path]].reset_index(drop=True)
    return paw, ad


@torch.no_grad()
def run(name: str, paths, dev):
    model = timm.create_model(BACKBONES[name], pretrained=True).eval().to(dev)
    dl = DataLoader(ImgDS(paths), batch_size=64, num_workers=4)
    feats, pet = [], []
    for x in tqdm(dl, desc=name):
        x = x.to(dev)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            f = model.forward_head(model.forward_features(x), pre_logits=True)
            logits = model.get_classifier()(f)
        feats.append(f.float().cpu().numpy())
        pet.append(torch.softmax(logits.float(), 1)[:, PET_CLASSES].sum(1).cpu().numpy())
    return np.concatenate(feats).astype(np.float16), np.concatenate(pet)


def main():
    names = sys.argv[1:] or list(BACKBONES)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paw, ad = image_lists()
    paw[["Id", "Pawpularity"]].to_csv(EMB / "paw_index.csv", index=False)
    ad[["PetID"]].to_csv(EMB / "adoption_index.csv", index=False)
    print(f"pawpularity imgs={len(paw)} adoption imgs={len(ad)} device={dev}")
    for n in names:
        for tag, df in [("paw", paw), ("adoption", ad)]:
            out = EMB / f"{n}_{tag}.npz"
            if out.exists():
                continue
            f, pet = run(n, df.path, dev)
            np.savez(out, feats=f, pet=pet)


if __name__ == "__main__":
    main()
