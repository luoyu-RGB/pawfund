"""Bundle validation reports into strict RFC-8259 JSON (no NaN/Inf) for the web app."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "web" / "public" / "models" / "reports.json"


def sanitize(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


bundle = {}
for key, fname in [
    ("adoption", "adoption_report.json"),
    ("photo", "photo_report.json"),
    ("finetune", "finetune_report.json"),
    ("fraud", "fraud_report.json"),
    ("twin", "twin_report.json"),
    ("onnx", "onnx_meta.json"),
]:
    p = ART / fname
    if p.exists():
        bundle[key] = sanitize(json.loads(p.read_text()))

OUT.write_text(json.dumps(bundle, indent=1, allow_nan=False))
print(f"wrote strict JSON {OUT} with keys: {list(bundle.keys())}")
