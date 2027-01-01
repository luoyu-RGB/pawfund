// Serverless URL campaign sharing: encodes campaign state in the URL hash (#campaign=...)
// so anyone opening the link sees that exact sponsorship page with zero backend database!
export interface SharedCampaign {
  name: string;
  type: 1 | 2;
  age: number;
  breed: string;
  description: string;
  vaccinated: number;
  dewormed: number;
  sterilized: number;
  health: number;
  expectedDays: number;
  lowDays: number;
  highDays: number;
  goalRm: number;
  goalUsd: number;
  raisedRm: number;
  pawScore: number | null;
  tiers: { amountRm: number; label: string }[];
  sampleImage?: string | null;
}

function toBase64Url(str: string): string {
  const bytes = new TextEncoder().encode(str);
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(b64: string): string {
  const pad = b64.length % 4 ? "=".repeat(4 - (b64.length % 4)) : "";
  const bin = atob(b64.replace(/-/g, "+").replace(/_/g, "/") + pad);
  const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
  return new TextDecoder().decode(bytes);
}

export function buildShareUrl(c: SharedCampaign): string {
  const base = window.location.origin + window.location.pathname;
  return `${base}#campaign=${toBase64Url(JSON.stringify(c))}`;
}

export function parseSharedCampaignFromHash(): SharedCampaign | null {
  try {
    const h = window.location.hash;
    if (!h.startsWith("#campaign=")) return null;
    const raw = fromBase64Url(h.slice("#campaign=".length));
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed.goalRm !== "number") return null;
    return parsed as SharedCampaign;
  } catch {
    return null;
  }
}
