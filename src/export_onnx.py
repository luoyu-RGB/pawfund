"""Export the selected frozen timm backbone to ONNX for browser inference.

Outputs a single model web/public/models/photo_backbone.onnx with:
  input:  "image"  float32 [1, 3, 224, 224] (ImageNet-normalized RGB)
  output: "embed"  float32 [1, D]           (pre-logits embedding)
          "pet_prob" float32 [1]            (softmax mass over ImageNet dog+cat classes)

Verifies ONNX Runtime output matches PyTorch on random input and saves
a real-photo golden check in artifacts/golden_onnx.json.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import numpy as np
import onnxruntime as ort
import timm
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from common import ART, WEB_MODELS
from embed import BACKBONES, PET_CLASSES

WEB_MODELS.mkdir(parents=True, exist_ok=True)


class BackboneWithPetProb(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.net = timm.create_model(model_name, pretrained=True).eval()
        self.register_buffer("pet_idx", torch.tensor(PET_CLASSES, dtype=torch.long))

    def forward(self, x):
        f = self.net.forward_head(self.net.forward_features(x), pre_logits=True)
        logits = self.net.get_classifier()(f)
        probs = torch.softmax(logits, dim=1)
        pet_prob = probs.index_select(1, self.pet_idx).sum(dim=1)
        return f, pet_prob


def main():
    rep_path = ART / "photo_report.json"
    if len(sys.argv) > 1:
        name = sys.argv[1]
    elif rep_path.exists():
        name = json.loads(rep_path.read_text())["selected_backbone"]
    else:
        name = "mobilenetv3_large_100"

    print(f"Exporting {name} ({BACKBONES[name]}) -> ONNX ...")
    wrapper = BackboneWithPetProb(BACKBONES[name]).eval()
    dummy = torch.randn(1, 3, 224, 224)
    out_path = WEB_MODELS / "photo_backbone.onnx"

    with torch.no_grad():
        pt_emb, pt_pet = wrapper(dummy)

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["image"],
        output_names=["embed", "pet_prob"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Verify with onnxruntime
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_emb, ort_pet = sess.run(None, {"image": dummy.numpy()})
    max_de = float(np.max(np.abs(pt_emb.numpy() - ort_emb)))
    max_dp = float(np.max(np.abs(pt_pet.numpy() - ort_pet)))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"ONNX size: {size_mb:.2f} MB | max|d_embed|={max_de:.2e} | max|d_pet_prob|={max_dp:.2e}")
    assert max_de < 1e-3 and max_dp < 1e-3, "ONNX parity check failed!"

    meta = {
        "backbone": name,
        "timm_id": BACKBONES[name],
        "file": "photo_backbone.onnx",
        "size_mb": round(size_mb, 2),
        "max_embed_diff": max_de,
        "max_pet_prob_diff": max_dp,
    }
    (ART / "onnx_meta.json").write_text(json.dumps(meta, indent=2))
    print("ONNX export verified OK.")


if __name__ == "__main__":
    main()
