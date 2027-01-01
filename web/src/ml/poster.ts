// Client-side HTML5 Canvas poster generator (1080x1350 PNG for WhatsApp / Instagram Stories).
// Runs 100% in the browser — zero server cost.
import type { GoalBreakdown } from "./cost";

export interface PosterPayload {
  name: string;
  speciesLabel: string;
  ageMonths: number;
  breedLabel: string;
  description: string;
  photoUrl: string | null;
  goal: GoalBreakdown;
  pawScore: number | null;
  vaccinated: number;
  sterilized: number;
  health: number;
  shareUrl: string;
}

function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number, y: number, w: number, h: number, r: number
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function wrapText(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number, y: number, maxWidth: number, lineHeight: number, maxLines: number
) {
  const words = (text || "").split(/\s+/).filter(Boolean);
  let line = "";
  let lineCount = 0;
  for (let i = 0; i < words.length; i++) {
    const test = line ? `${line} ${words[i]}` : words[i];
    if (ctx.measureText(test).width > maxWidth && line) {
      lineCount++;
      if (lineCount >= maxLines) {
        ctx.fillText(line + "…", x, y);
        return;
      }
      ctx.fillText(line, x, y);
      line = words[i];
      y += lineHeight;
    } else {
      line = test;
    }
  }
  if (line) ctx.fillText(line, x, y);
}

async function loadImg(url: string): Promise<HTMLImageElement | null> {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

export async function renderPosterDataUrl(p: PosterPayload): Promise<string> {
  const W = 1080;
  const H = 1350;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas unavailable");

  // Background
  ctx.fillStyle = "#faf8f4";
  ctx.fillRect(0, 0, W, H);

  // Header accent bar
  const grad = ctx.createLinearGradient(0, 0, W, 0);
  grad.addColorStop(0, "#0f766e");
  grad.addColorStop(1, "#14b8a6");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, 118);

  ctx.fillStyle = "#ffffff";
  ctx.font = "800 40px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("PawFund  •  Sponsor a Rescue", 64, 72);
  ctx.font = "600 22px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillStyle = "rgba(255,255,255,0.88)";
  ctx.fillText("AI-estimated care target  |  PetFinder.my AI Fur Good", 64, 102);

  // Photo card
  const px = 64, py = 152, pw = W - 128, ph = 540;
  ctx.save();
  roundRect(ctx, px, py, pw, ph, 28);
  ctx.clip();
  ctx.fillStyle = "#e5dfd3";
  ctx.fillRect(px, py, pw, ph);

  if (p.photoUrl) {
    const img = await loadImg(p.photoUrl);
    if (img) {
      // cover-fit
      const scale = Math.max(pw / img.width, ph / img.height);
      const dw = img.width * scale;
      const dh = img.height * scale;
      ctx.drawImage(img, px + (pw - dw) / 2, py + (ph - dh) / 2, dw, dh);
    }
  }
  ctx.restore();

  // Photo badge
  if (p.pawScore !== null) {
    ctx.fillStyle = "rgba(15, 118, 110, 0.92)";
    roundRect(ctx, px + 24, py + 24, 236, 48, 24);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.font = "700 22px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText(`Photo Appeal ${Math.round(p.pawScore)}/100`, px + 44, py + 56);
  }

  // Pet name + tags
  ctx.fillStyle = "#1f2421";
  ctx.font = "800 58px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(`Help sponsor ${p.name || "this pet"}`, 64, 764);

  ctx.fillStyle = "#5c655f";
  ctx.font = "600 27px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  const statusBits = [
    p.speciesLabel,
    `${p.ageMonths} mo`,
    p.breedLabel,
    p.vaccinated === 1 ? "Vaccinated" : "Needs vaccine",
    p.sterilized === 1 ? "Sterilized" : "Needs neuter/spay",
  ];
  ctx.fillText(statusBits.join("  •  "), 64, 808);

  // Story snippet
  ctx.fillStyle = "#2f3632";
  ctx.font = "400 27px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  wrapText(ctx, p.description, 64, 862, W - 128, 38, 3);

  // KPI summary box
  roundRect(ctx, 64, 988, W - 128, 150, 22);
  ctx.fillStyle = "#e6f4f1";
  ctx.fill();
  ctx.strokeStyle = "#b6e0d8";
  ctx.lineWidth = 2;
  ctx.stroke();

  const cols = [
    { label: "FUNDRAISING GOAL", value: `RM ${p.goal.goalRm}`, sub: `≈ $${p.goal.goalUsd} USD` },
    { label: "EST. WAIT TIME", value: `${Math.round(p.goal.expectedDays)} days`, sub: `IQR ${p.goal.lowDays}–${p.goal.highDays}d` },
    { label: "MEDICAL CARE", value: `RM ${p.goal.medicalTotalRm}`, sub: `${p.goal.medicalItems.length} item(s) needed` },
  ];
  cols.forEach((c, i) => {
    const cx = 104 + i * 316;
    ctx.fillStyle = "#0b5650";
    ctx.font = "700 18px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText(c.label, cx, 1030);
    ctx.fillStyle = "#1f2421";
    ctx.font = "800 44px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText(c.value, cx, 1084);
    ctx.fillStyle = "#5c655f";
    ctx.font = "500 21px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText(c.sub, cx, 1118);
  });

  // Sponsorship tiers
  p.goal.suggestedTiers.forEach((t, i) => {
    const tw = 298;
    const tx = 64 + i * (tw + 29);
    roundRect(ctx, tx, 1166, tw, 92, 16);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.strokeStyle = "#e5dfd3";
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = "#0f766e";
    ctx.font = "800 30px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText(`RM ${t.amountRm}`, tx + 22, 1208);
    ctx.fillStyle = "#5c655f";
    ctx.font = "500 19px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
    ctx.fillText(t.label.slice(0, 26), tx + 22, 1240);
  });

  // Footer
  ctx.fillStyle = "#5c655f";
  ctx.font = "500 20px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText("Simulated demo poster  •  Share link:", 64, 1304);
  ctx.fillStyle = "#0f766e";
  ctx.font = "600 18px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  ctx.fillText(p.shareUrl.slice(0, 74) + (p.shareUrl.length > 74 ? "…" : ""), 64, 1330);

  return canvas.toDataURL("image/png");
}
