import { useEffect, useRef, useState } from "react";
import type { CoreAssets } from "../ml/engine";
import { analyzePhotoFull, loadTwinIndex } from "../ml/engine";
import type { PhotoAnalysis } from "../ml/photo";
import {
  findShelterTwins,
  pawPercentile,
  renderCollectibleCard,
  type TwinIndex,
  type TwinMatch,
} from "../ml/twin";

interface Props {
  assets: CoreAssets;
}

export default function ShelterTwin({ assets }: Props) {
  const samples = assets.catalog.slice(3, 6);
  const [petName, setPetName] = useState("Biscuit");
  const [photoUrl, setPhotoUrl] = useState<string>(samples[0]?.image ?? assets.catalog[0]?.image ?? "");
  const [photoBlob, setPhotoBlob] = useState<Blob | null>(null);
  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "error">("loading");
  const [error, setError] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<PhotoAnalysis | null>(null);
  const [matches, setMatches] = useState<TwinMatch[]>([]);
  const [selectedTwin, setSelectedTwin] = useState<TwinMatch | null>(null);
  const [percentile, setPercentile] = useState(50);
  const [timing, setTiming] = useState<{ visionMs: number; searchMs: number } | null>(null);
  const [unlocked, setUnlocked] = useState(false);
  const [receipt, setReceipt] = useState<string | null>(null);
  const [cardUrl, setCardUrl] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let cancelled = false;
    async function run() {
      if (!photoUrl && !photoBlob) return;
      setStatus("loading");
      setError(null);
      setUnlocked(false);
      setReceipt(null);
      try {
        const [index, src]: [TwinIndex, Blob] = await Promise.all([
          loadTwinIndex(),
          photoBlob ? Promise.resolve(photoBlob) : fetch(photoUrl).then((r) => r.blob()),
        ]);
        const { analysis: an, embed, latencyMs } = await analyzePhotoFull(src);
        const { matches: ms, searchMs } = findShelterTwins(embed, index, 3);
        const pct = pawPercentile(an.pawScore, index.paw_quantiles);
        if (!cancelled) {
          setAnalysis(an);
          setMatches(ms);
          setSelectedTwin(ms[0] ?? null);
          setPercentile(pct);
          setTiming({ visionMs: latencyMs, searchMs });
          setStatus("ready");
        }
      } catch (e) {
        if (!cancelled) {
          setStatus("error");
          setError(e instanceof Error ? e.message : "Could not run Shelter Twin matcher");
        }
      }
    }
    run();
    return () => { cancelled = true; };
  }, [photoUrl, photoBlob]);

  // Render live collectible card preview whenever twin / unlock / name changes
  useEffect(() => {
    let cancelled = false;
    async function draw() {
      if (!analysis || !selectedTwin || !photoUrl) return;
      const traits: string[] = [];
      if ((analysis.flags.eyes ?? 0) > 0.65) traits.push(`Expressive Eyes ${Math.round(analysis.flags.eyes * 100)}%`);
      if ((analysis.flags.face ?? 0) > 0.65) traits.push(`Portrait Focus ${Math.round(analysis.flags.face * 100)}%`);
      if ((analysis.flags.blur ?? 0) < 0.25) traits.push("Crisp Clarity");
      if (traits.length === 0) traits.push("Adorable Companion");

      const url = await renderCollectibleCard({
        petName,
        photoUrl,
        speciesLabel: analysis.dogProb >= 0.5 ? "Dog" : "Cat",
        pawScore: analysis.pawScore,
        percentile,
        traits,
        twin: selectedTwin,
        unlocked,
      });
      if (!cancelled) setCardUrl(url);
    }
    draw().catch(() => {});
    return () => { cancelled = true; };
  }, [analysis, selectedTwin, photoUrl, petName, percentile, unlocked]);

  function handleFile(f: File | undefined) {
    if (!f) return;
    if (!f.type.startsWith("image/")) {
      setError("Please choose a valid image file (JPG, PNG, WebP).");
      return;
    }
    setPhotoBlob(f);
    setPhotoUrl(URL.createObjectURL(f));
  }

  function unlockWithMicroDonation() {
    setUnlocked(true);
    const id = "TWIN-" + Math.random().toString(36).slice(2, 8).toUpperCase();
    setReceipt(`Simulated RM 10 (~$2.20) micro-sponsorship for ${selectedTwin?.name} confirmed (${id})! HD watermark-free card unlocked.`);
  }

  function downloadCard() {
    if (!cardUrl) return;
    const a = document.createElement("a");
    a.href = cardUrl;
    a.download = `pawfund-card-${(petName || "pet").toLowerCase().replace(/[^a-z0-9]+/g, "-")}${unlocked ? "-hd" : "-preview"}.png`;
    a.click();
  }

  const twinRep = (assets.reports?.twin ?? {}) as Record<string, any>;

  return (
    <div className="grid-2">
      {/* LEFT: OWNER PET UPLOAD + SHELTER TWINS */}
      <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
        <div className="card">
          <h2>Find Your Pet&apos;s Shelter Twin</h2>
          <p className="sub">
            Built for everyday pet owners! Upload <strong>your own pet&apos;s photo</strong> to get an AI collectible card and match with a lookalike shelter pet using browser-side <code>efficientnet_b0</code> cosine retrieval.
          </p>

          <div
            className="dropzone"
            onClick={() => fileRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => { e.preventDefault(); handleFile(e.dataTransfer.files?.[0]); }}
          >
            {photoUrl && <img src={photoUrl} alt="Your pet" />}
            <div style={{ fontSize: 12.5, fontWeight: 600, color: "var(--accent-dark)" }}>
              Drop your pet&apos;s photo or click to browse
            </div>
            <input ref={fileRef} type="file" accept="image/*" style={{ display: "none" }} onChange={(e) => handleFile(e.target.files?.[0])} />
          </div>

          <div className="samples">
            <span>Or test with a photo:</span>
            {samples.map((p) => (
              <button key={p.id} type="button" className="sample-btn" onClick={() => { setPhotoBlob(null); setPhotoUrl(p.image); setPetName(p.name); }}>
                <img src={p.image} alt={p.name} />
                {p.name}
              </button>
            ))}
          </div>

          <div className="field" style={{ marginTop: 12 }}>
            <label>Your pet&apos;s name (shown on collectible card)</label>
            <input value={petName} maxLength={24} onChange={(e) => setPetName(e.target.value)} placeholder="e.g. Biscuit" />
          </div>

          {timing && (
            <div className="chips" style={{ marginTop: 10 }}>
              <span className="chip accent">ONNX Vision: {timing.visionMs} ms</span>
              <span className="chip accent">PCA-32 Cosine Search: {timing.searchMs} ms</span>
              <span className="chip good">Server Cost: $0.00</span>
            </div>
          )}
        </div>

        <div className="card">
          <h2>Top 3 Shelter Twins (Visual Embedding Match)</h2>
          <p className="sub">
            Retrieved from 96 starter-dataset pets. Validated offline on 2,000 queries: <strong>{twinRep.same_species_p1 ? `${(twinRep.same_species_p1 * 100).toFixed(1)}%` : "96.7%"}</strong> same-species P@1 &amp; <strong>{twinRep.specific_breed_r5 ? `${(twinRep.specific_breed_r5 * 100).toFixed(1)}%` : "33.6%"}</strong> breed R@5 (7.6× random).
          </p>

          {status === "loading" && <p className="sub">Computing embedding &amp; searching shelter twins in WASM…</p>}
          {error && <div className="tip high"><strong>Error</strong>{error}</div>}
          {analysis && analysis.petProb < 0.2 && (
            <div className="tip high">
              <strong>Non-pet photo detected ({Math.round(analysis.petProb * 100)}% pet confidence)</strong>
              Matches may be inaccurate — upload a clear dog or cat photo for best results!
            </div>
          )}

          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {matches.map((m) => {
              const active = selectedTwin?.id === m.id;
              return (
                <div
                  key={m.id}
                  onClick={() => { setSelectedTwin(m); setUnlocked(false); setReceipt(null); }}
                  style={{
                    display: "flex", gap: 12, alignItems: "center", padding: 10, borderRadius: 12, cursor: "pointer",
                    border: active ? "2px solid var(--accent)" : "1px solid var(--border)",
                    background: active ? "var(--accent-soft)" : "var(--surface)",
                  }}
                >
                  <img src={m.image} alt={m.name} style={{ width: 68, height: 68, borderRadius: 10, objectFit: "cover" }} />
                  <div style={{ flex: 1 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong>{m.name}</strong>
                      <span className="chip good">{m.matchPct}% match</span>
                    </div>
                    <div style={{ fontSize: 12, color: "var(--muted)" }}>
                      {m.breed} · {m.age_months} mo · {m.state}
                    </div>
                    <div style={{ fontSize: 12, marginTop: 2 }}>
                      Est. <strong>{Math.round(m.exp_days)}d</strong> stay · Target <strong>RM {m.goal_rm}</strong>
                      {m.med_gap_rm > 0 ? ` (RM ${m.med_gap_rm} medical)` : ""}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* RIGHT: PREMIUM COLLECTIBLE CARD + MICRO-DONATION HOOK */}
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
          <div>
            <h2 style={{ margin: 0 }}>AI Collectible Pet Magazine Card</h2>
            <p className="sub" style={{ margin: 0 }}>Micro-donation feature ($2.20): fun for pet owners, sustainable revenue for shelters.</p>
          </div>
          {analysis && (
            <span className="chip accent">
              Score {Math.round(analysis.pawScore)}/100 · Top {Math.max(1, 100 - percentile)}%
            </span>
          )}
        </div>

        <div style={{ margin: "14px 0", textAlign: "center" }}>
          {cardUrl ? (
            <img
              src={cardUrl}
              alt="Collectible Pet Card"
              style={{ maxWidth: "100%", maxHeight: 520, borderRadius: 14, boxShadow: "0 10px 28px rgba(0,0,0,0.14)" }}
            />
          ) : (
            <div style={{ height: 420, background: "var(--surface-2)", borderRadius: 14, display: "grid", placeItems: "center", color: "var(--muted)" }}>
              Rendering collectible card…
            </div>
          )}
        </div>

        {!unlocked ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <button
              className="btn btn-primary"
              style={{ width: "100%", padding: "12px 16px" }}
              disabled={!selectedTwin}
              onClick={unlockWithMicroDonation}
            >
              Sponsor {selectedTwin?.name ?? "Twin"} RM 10 (~$2.20) &amp; Unlock HD Card (Simulated)
            </button>
            <button className="btn btn-secondary btn-sm" style={{ width: "100%" }} disabled={!cardUrl} onClick={downloadCard}>
              Download Free Watermarked Preview
            </button>
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {receipt && <div className="banner" style={{ margin: 0 }}>{receipt}</div>}
            <button className="btn btn-primary" style={{ width: "100%", padding: "12px 16px" }} onClick={downloadCard}>
              Download Unlocked HD Collectible Card (PNG)
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
