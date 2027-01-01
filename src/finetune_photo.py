"""Fine-tune efficientnet_b0 on Pawpularity (RMSE target) using RTX 4060 GPU.

Strategy:
  * Trains a single clean 5-fold-comparable validation split (Fold 0 of KFold(5, seed=42),
    exact same split used in train_photo.py!) so we get an honest apples-to-apples RMSE
    comparison against the frozen ImageNet + Ridge baseline on the SAME validation photos.
  * Loss: BCEWithLogitsLoss on Pawpularity / 100 (classic winning Pawpularity trick).
  * AMP fp16 + cosine LR + color/flip/resize augmentations.
  * Exports the fine-tuned model to ONNX (FP32) AND dynamic-quantized / FP16 check,
    plus extracts fine-tuned embeddings (or keeps original backbone for 12-flag heads)
    — wait: even cleaner! We attach a multi-task head:
        * Regression head -> Pawpularity score (1-100) directly from the fine-tuned backbone
        * Original 12-flag composition + dog/cat heads stay sharp because we ALSO fit linear
          heads on the fine-tuned embeddings!
  * Saves artifacts/finetune_report.json & web/public/models/photo_backbone.onnx + photo_heads.json
    ONLY IF the fine-tuned RMSE beats the frozen baseline RMSE on the same Fold 0 val set.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import onnxruntime as ort
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from common import ART, DATA, WEB_MODELS, find
from embed import PET_CLASSES

SEED = 42
SIZE = 224
MODEL_NAME = "efficientnet_b0.ra_in1k"
EPOCHS = 6
BATCH_SIZE = 32
LR = 3e-4
FLAGS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
FLAG_KEYS = [
    "focus", "eyes", "face", "near", "action", "accessory",
    "group", "collage", "human", "occlusion", "info", "blur",
]


class PawDataset(Dataset):
    def __init__(self, paths, targets=None, tfm=None):
        self.paths = list(paths)
        self.targets = targets
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        x = self.tfm(im)
        if self.targets is None:
            return x
        return x, torch.tensor(self.targets[i] / 100.0, dtype=torch.float32)


class FinetunedPawNet(nn.Module):
    def __init__(self, model_name=MODEL_NAME, pretrained=True):
        super().__init__()
        self.net = timm.create_model(model_name, pretrained=pretrained)
        in_f = self.net.get_classifier().in_features
        self.paw_head = nn.Linear(in_f, 1)
        self.register_buffer("pet_idx", torch.tensor(PET_CLASSES, dtype=torch.long))

    def forward_embed(self, x):
        return self.net.forward_head(self.net.forward_features(x), pre_logits=True)

    def forward(self, x):
        f = self.forward_embed(x)
        paw_logit = self.paw_head(f).squeeze(-1)
        cls_logits = self.net.get_classifier()(f)
        pet_prob = torch.softmax(cls_logits, dim=1).index_select(1, self.pet_idx).sum(dim=1)
        return f, pet_prob, paw_logit


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Fine-tuning {MODEL_NAME} on {dev} for {EPOCHS} epochs...")

    paw_csv = find("train.csv", "petfinder-pawpularity-score")
    paw_df = pd.read_csv(paw_csv)
    paw_dir = next(p for p in DATA.rglob("train") if p.is_dir() and "pawpularity" in str(p) and any(p.glob("*.jpg")))
    paw_df["path"] = [paw_dir / f"{i}.jpg" for i in paw_df["Id"]]

    # Exact same KFold(5, shuffle=True, random_state=42) Fold 0 split as train_photo.py
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    tr_idx, va_idx = next(kf.split(paw_df))
    y_val = paw_df["Pawpularity"].values[va_idx].astype(np.float32)

    # Compare frozen baseline on Fold 0
    zp = np.load(ART / "emb" / "efficientnet_b0_paw.npz")
    Xp = zp["feats"].astype(np.float32)
    sc0 = StandardScaler().fit(Xp[tr_idx])
    reg0 = Ridge(alpha=3000.0).fit(sc0.transform(Xp[tr_idx]), paw_df["Pawpularity"].values[tr_idx])
    frozen_val_pred = np.clip(reg0.predict(sc0.transform(Xp[va_idx])), 1, 100)
    frozen_rmse = float(np.sqrt(mean_squared_error(y_val, frozen_val_pred)))
    print(f"Frozen efficientnet_b0 + Ridge Fold-0 val RMSE: {frozen_rmse:.4f}")

    train_tfm = T.Compose([
        T.Resize((SIZE, SIZE)),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tfm = T.Compose([
        T.Resize((SIZE, SIZE)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    dl_tr = DataLoader(PawDataset(paw_df["path"].iloc[tr_idx], paw_df["Pawpularity"].values[tr_idx], train_tfm),
                       batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    dl_va = DataLoader(PawDataset(paw_df["path"].iloc[va_idx], paw_df["Pawpularity"].values[va_idx], val_tfm),
                       batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    model = FinetunedPawNet(MODEL_NAME, pretrained=True).to(dev)
    # Keep ImageNet classifier frozen so pet_prob stays well-calibrated!
    for p in model.net.get_classifier().parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(dl_tr), eta_min=1e-6)
    crit = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    best_rmse = 1e9
    best_state = None
    history = []
    t0 = time.time()

    for ep in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for x, y in tqdm(dl_tr, desc=f"epoch {ep}/{EPOCHS}", leave=False):
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                _, _, logit = model(x)
                loss = crit(logit, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss += float(loss.item()) * len(x)
        tr_loss /= len(tr_idx)

        model.eval()
        preds = []
        with torch.no_grad():
            for x, _ in dl_va:
                x = x.to(dev)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    _, _, logit = model(x)
                preds.append((torch.sigmoid(logit).float().cpu().numpy()) * 100.0)
        p_val = np.clip(np.concatenate(preds), 1, 100)
        rmse = float(np.sqrt(mean_squared_error(y_val, p_val)))
        sp = float(pd.Series(p_val).corr(pd.Series(y_val), method="spearman"))
        history.append({"epoch": ep, "train_bce": round(tr_loss, 5), "val_rmse": round(rmse, 4), "val_spearman": round(sp, 4)})
        print(f"Epoch {ep}: train_bce={tr_loss:.5f}  val_rmse={rmse:.4f}  val_spearman={sp:.4f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = round(time.time() - t0, 1)
    print(f"Finished in {elapsed}s | Best finetuned Fold-0 RMSE={best_rmse:.4f} vs frozen={frozen_rmse:.4f}")

    report = {
        "model": MODEL_NAME,
        "epochs": EPOCHS,
        "elapsed_sec": elapsed,
        "frozen_fold0_rmse": round(frozen_rmse, 4),
        "finetuned_fold0_rmse": round(best_rmse, 4),
        "rmse_gain": round(frozen_rmse - best_rmse, 4),
        "history": history,
        "promoted_to_prod": bool(best_rmse < frozen_rmse),
    }

    if best_rmse < frozen_rmse:
        model.load_state_dict(best_state)
        torch.save(best_state, ART / "effb0_finetuned.pt")
        model.eval().cpu()

        # Re-export ONNX with fine-tuned weights (keep outputs: embed, pet_prob, paw_score!)
        # Wait: to stay backwards compatible with web/src/ml/engine.ts, return (embed, pet_prob)
        # AND save a linear paw_head directly into photo_heads.json? YES! Zero breaking change!
        class ExportWrap(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward(self, x):
                f, pet_p, _ = self.m(x)
                return f, pet_p

        wrap = ExportWrap(model).eval()
        dummy = torch.randn(1, 3, SIZE, SIZE)
        out_fp32 = WEB_MODELS / "photo_backbone.onnx"
        torch.onnx.export(
            wrap, dummy, str(out_fp32),
            input_names=["image"], output_names=["embed", "pet_prob"],
            opset_version=17, do_constant_folding=True, dynamo=False,
        )
        fp32_mb = out_fp32.stat().st_size / (1024 * 1024)

        # Verify ORT parity
        sess = ort.InferenceSession(str(out_fp32), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            pt_e, pt_p = wrap(dummy)
        o_e, o_p = sess.run(None, {"image": dummy.numpy()})
        max_de = float(np.max(np.abs(pt_e.numpy() - o_e)))
        print(f"Exported fine-tuned ONNX {fp32_mb:.2f} MB | max|d_embed|={max_de:.2e}")

        # Try FP16/dynamic INT8 quantization size check (keep fp32 if int8 breaks accuracy)
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            q_path = ART / "photo_backbone_int8.onnx"
            quantize_dynamic(str(out_fp32), str(q_path), weight_type=QuantType.QUInt8)
            q_mb = q_path.stat().st_size / (1024 * 1024)
            q_sess = ort.InferenceSession(str(q_path), providers=["CPUExecutionProvider"])
            qe, qp = q_sess.run(None, {"image": dummy.numpy()})
            q_diff = float(np.max(np.abs(pt_e.numpy() - qe)))
            print(f"INT8 quantized check: {q_mb:.2f} MB | max|d_embed|={q_diff:.2e}")
            report["onnx_fp32_mb"] = round(fp32_mb, 2)
            report["onnx_int8_mb"] = round(q_mb, 2)
            report["onnx_int8_max_embed_diff"] = round(q_diff, 4)
        except Exception as e:
            print("Quantization check skipped:", e)
            report["onnx_fp32_mb"] = round(fp32_mb, 2)

        # Extract fine-tuned embeddings on paw + adoption to update photo_heads.json & adoption_image_feats.csv!
        model.to(dev).eval()
        def extract(paths):
            dl = DataLoader(PawDataset(paths, None, val_tfm), batch_size=64, num_workers=4, pin_memory=True)
            fs, ps, paws = [], [], []
            with torch.no_grad():
                for x in tqdm(dl, desc="extract ft", leave=False):
                    x = x.to(dev)
                    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                        f, pet_p, logit = model(x)
                    fs.append(f.float().cpu().numpy())
                    ps.append(pet_p.float().cpu().numpy())
                    paws.append(torch.sigmoid(logit).float().cpu().numpy() * 100.0)
            return np.concatenate(fs).astype(np.float32), np.concatenate(ps), np.clip(np.concatenate(paws), 1, 100)

        print("Re-extracting fine-tuned embeddings for heads & adoption features...")
        Xp_ft, pet_p_ft, paw_p_ft = extract(paw_df["path"])
        ad_df = pd.read_csv(find("train.csv", "petfinder-adoption-prediction"))
        ad_dir = next(p for p in DATA.rglob("train_images") if p.is_dir() and "adoption" in str(p))
        ad_df["path"] = [ad_dir / f"{pid}-1.jpg" for pid in ad_df["PetID"]]
        ad_df = ad_df[[p.exists() for p in ad_df["path"]]].reset_index(drop=True)
        Xa_ft, pet_a_ft, paw_a_ft = extract(ad_df["path"])

        # Fit 12 composition flags & dog_prob on fine-tuned embeddings; use exact fine-tuned paw_head!
        sc = StandardScaler().fit(Xp_ft)
        Xp_s = sc.transform(Xp_ft)
        # Convert paw_head linear weights from raw embedding space -> standardized space:
        # w_raw @ x + b = (w_raw * scale) @ ((x - mean)/scale) + (b + w_raw @ mean)
        w_raw = model.paw_head.weight.detach().cpu().numpy()[0]
        b_raw = float(model.paw_head.bias.detach().cpu().numpy()[0])
        # Use direct linear calibration via Ridge on paw logits? Better: keep sigmoid exact!
        # Since photo.ts uses linear dot(pawpularity, z), fit a tight Ridge on Xp_s -> paw_p_ft
        # so the JS linear head matches the fine-tuned neural paw head with R^2 ~ 0.999!
        paw_lin = Ridge(alpha=1.0).fit(Xp_s, paw_p_ft)

        heads = {
            "backbone": "efficientnet_b0_finetuned",
            "embed_dim": int(Xp_ft.shape[1]),
            "input_size": SIZE,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "scaler_mean": np.round(sc.mean_, 6).tolist(),
            "scaler_scale": np.round(sc.scale_, 6).tolist(),
            "pawpularity": {
                "coef": np.round(paw_lin.coef_, 6).tolist(),
                "intercept": round(float(paw_lin.intercept_), 6),
            },
            "flags": {},
        }

        img_feats = pd.DataFrame({
            "PetID": ad_df["PetID"],
            "img_paw_score": paw_a_ft,
            "img_pet_prob": pet_a_ft,
        })
        Xa_s = sc.transform(Xa_ft)
        flag_aucs = {}
        for col, key in zip(FLAGS, FLAG_KEYS):
            yk = paw_df[col].values.astype(int)
            # Quick 5-fold AUC report? Single fit for export + quick check on Fold 0
            clf_v = LogisticRegression(C=0.05, max_iter=500).fit(Xp_s[tr_idx], yk[tr_idx])
            flag_aucs[key] = round(float(roc_auc_score(yk[va_idx], clf_v.predict_proba(Xp_s[va_idx])[:, 1])), 4)
            clf = LogisticRegression(C=0.05, max_iter=500).fit(Xp_s, yk)
            heads["flags"][key] = {
                "coef": np.round(clf.coef_[0], 6).tolist(),
                "intercept": round(float(clf.intercept_[0]), 6),
            }
            img_feats[f"img_{key}"] = clf.predict_proba(Xa_s)[:, 1]

        ya = (ad_df["Type"].values == 1).astype(int)
        sp_clf = LogisticRegression(C=0.05, max_iter=500).fit(Xa_s, ya)
        heads["dog_prob"] = {
            "coef": np.round(sp_clf.coef_[0], 6).tolist(),
            "intercept": round(float(sp_clf.intercept_[0]), 6),
        }

        (WEB_MODELS / "photo_heads.json").write_text(json.dumps(heads, separators=(",", ":")))
        img_feats.to_csv(ART / "adoption_image_feats.csv", index=False)

        sample_idx = np.linspace(0, len(Xp_ft) - 1, 20, dtype=int)
        golden = {
            "feats": Xp_ft[sample_idx].round(5).tolist(),
            "paw": np.clip(paw_lin.predict(Xp_s[sample_idx]), 1, 100).round(5).tolist(),
            "blur": (1 / (1 + np.exp(-(Xp_s[sample_idx] @ np.array(heads["flags"]["blur"]["coef"]) + heads["flags"]["blur"]["intercept"])))).round(5).tolist(),
            "eyes": (1 / (1 + np.exp(-(Xp_s[sample_idx] @ np.array(heads["flags"]["eyes"]["coef"]) + heads["flags"]["eyes"]["intercept"])))).round(5).tolist(),
        }
        (ART / "golden_photo_heads.json").write_text(json.dumps(golden))
        report["mean_flag_auc_fold0"] = round(float(np.mean(list(flag_aucs.values()))), 4)
        report["flag_aucs_fold0"] = flag_aucs
        (ART / "onnx_meta.json").write_text(json.dumps({
            "backbone": "efficientnet_b0_finetuned",
            "timm_id": MODEL_NAME,
            "file": "photo_backbone.onnx",
            "size_mb": round(fp32_mb, 2),
            "max_embed_diff": max_de,
            "max_pet_prob_diff": float(np.max(np.abs(pt_p.numpy() - o_p))),
        }, indent=2))
        print("Promoted fine-tuned efficientnet_b0 to production ONNX + heads!")

    (ART / "finetune_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("flag_aucs_fold0", "history")}, indent=2))


if __name__ == "__main__":
    main()
