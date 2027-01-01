"""Generate a crisp 1280x720 Media Gallery cover image (docs/cover.png) for Kaggle Writeup."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "cover.png"
OUT.parent.mkdir(exist_ok=True)


def font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main():
    W, H = 1280, 720
    im = Image.new("RGB", (W, H), "#faf8f4")
    dr = ImageDraw.Draw(im)

    # Top accent band
    dr.rectangle([0, 0, W, 14], fill="#0f766e")

    # Left hero copy
    dr.rounded_rectangle([64, 72, 310, 114], radius=21, fill="#e6f4f1", outline="#b6e0d8", width=2)
    dr.text((86, 81), "PetFinder.my AI Fur Good", font=font(18, True), fill="#0b5650")

    dr.text((64, 148), "PawFund", font=font(78, True), fill="#1f2421")
    dr.text((64, 246), "Browser-Side AI Fundraising\nfor Shelters & Rescuers", font=font(36, True), fill="#0f766e", spacing=8)
    dr.text((64, 362), "Turn any pet photo into an evidence-based\nsponsorship campaign, PNG poster & share link.\n100% client-side ML  •  Zero server inference cost.", font=font(22), fill="#5c655f", spacing=10)

    # KPI pills
    ad = json.loads((ROOT / "artifacts" / "adoption_report.json").read_text())
    ph = json.loads((ROOT / "artifacts" / "photo_report.json").read_text())
    fr = json.loads((ROOT / "artifacts" / "fraud_report.json").read_text())
    kpis = [
        ("$0.00", "AI Cost / 1k Users"),
        (f"{ad['lightgbm']['qwk_thresholded']:.3f}", "Adoption QWK (5-fold)"),
        (f"{ph['backbones'][0]['paw_rmse']:.2f}", "Photo RMSE (vs 20.59)"),
        (f"{fr['lightgbm']['viral_fpr']*100:.1f}%", "Viral FPR (vs 40.9%)"),
    ]
    for i, (val, lbl) in enumerate(kpis):
        x = 64 + (i % 2) * 282
        y = 500 + (i // 2) * 96
        dr.rounded_rectangle([x, y, x + 262, y + 78], radius=14, fill="#ffffff", outline="#e5dfd3", width=2)
        dr.text((x + 20, y + 10), val, font=font(30, True), fill="#0f766e")
        dr.text((x + 20, y + 48), lbl, font=font(15), fill="#5c655f")

    # Right photo mosaic (4 starter pets)
    pets = json.loads((ROOT / "web" / "public" / "models" / "catalog.json").read_text())[:4]
    coords = [(708, 86), (976, 86), (708, 366), (976, 366)]
    for pet, (px, py) in zip(pets, coords):
        p_path = ROOT / "web" / "public" / pet["image"].lstrip("./")
        if not p_path.exists():
            continue
        card = Image.open(p_path).convert("RGB")
        # center crop square 246x256
        cw, ch = 246, 256
        s = max(cw / card.width, ch / card.height)
        card = card.resize((int(card.width * s), int(card.height * s)), Image.BILINEAR)
        left = (card.width - cw) // 2
        top = (card.height - ch) // 2
        card = card.crop((left, top, left + cw, top + ch))
        mask = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, cw, ch], radius=22, fill=255)
        im.paste(card, (px, py), mask)
        dr.rounded_rectangle([px + 12, py + ch - 42, px + cw - 12, py + ch - 10], radius=12, fill="#1f2421")
        dr.text((px + 24, py + ch - 36), f"{pet['name'][:12]} • RM {pet['goal_rm']}", font=font(15, True), fill="#ffffff")

    dr.text((708, 646), "MIT Open Source  •  ONNX Runtime Web + LightGBM", font=font(18, True), fill="#5c655f")
    im.save(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size/1e3:.0f} KB)")


if __name__ == "__main__":
    main()
