"""Bundle validation reports into web/public/models/reports.json for the Models & Cost tab."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "web" / "public" / "models" / "reports.json"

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
        bundle[key] = json.loads(p.read_text())

OUT.write_text(json.dumps(bundle, indent=1))
print(f"wrote {OUT} with keys: {list(bundle.keys())}")
