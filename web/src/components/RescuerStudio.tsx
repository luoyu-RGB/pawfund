import { useEffect, useMemo, useRef, useState } from "react";
import type { CoreAssets } from "../ml/engine";
import { analyzePhotoFull } from "../ml/engine";
import { predictProba, rowFromRecord } from "../ml/gbm";
import { scoreText, tokenize } from "../ml/text";
import { estimateGoal, SPEED_DAYS, SPEED_LABELS } from "../ml/cost";
import type { PhotoAnalysis } from "../ml/photo";
import { buildShareUrl } from "../ml/share";
import { renderPosterDataUrl } from "../ml/poster";

interface Props {
  assets: CoreAssets;
  embedMode?: boolean;
}

const clamp = (v: number, lo: number, hi: number) =>
  Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : lo;

export default function RescuerStudio({ assets, embedMode = false }: Props) {
  const samplePets = assets.catalog.slice(0, 3);
  const [name, setName] = useState("Milo");
  const [type, setType] = useState<1 | 2>(1);
  const [age, setAge] = useState(14);
  const [breed1, setBreed1] = useState(307);
  const [breed2, setBreed2] = useState(0);
  const [gender, setGender] = useState(1);
  const [color1, setColor1] = useState(2);
  const [color2, setColor2] = useState(7);
  const [color3, setColor3] = useState(0);
  const [stateId, setStateId] = useState(41326);
  const [maturitySize, setMaturitySize] = useState(2);
  const [furLength, setFurLength] = useState(1);
  const [vaccinated, setVaccinated] = useState(2);
  const [dewormed, setDewormed] = useState(1);
  const [sterilized, setSterilized] = useState(2);
  const [health, setHealth] = useState(1);
  const [quantity, setQuantity] = useState(1);
  const [fee, setFee] = useState(0);
  const [photoAmt, setPhotoAmt] = useState(2);
  const [videoAmt, setVideoAmt] = useState(0);
  const [rescuerListings, setRescuerListings] = useState(5);
  const [description, setDescription] = useState(
    "Friendly rescued puppy found near a food court. Loves gentle walks, plays well with other dogs, and is already dewormed. Looking for a caring indoor home or monthly sponsor for vaccinations and neutering."
  );

  // Photo state
  const [photoUrl, setPhotoUrl] = useState<string | null>(samplePets[0]?.image ?? null);
  const [photoBlob, setPhotoBlob] = useState<Blob | null>(null);
  const [photoStatus, setPhotoStatus] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [photoError, setPhotoError] = useState<string | null>(null);
  const [photoResult, setPhotoResult] = useState<PhotoAnalysis | null>(null);
  const [visionMs, setVisionMs] = useState<number | null>(null);
  const [sampleImagePath, setSampleImagePath] = useState<string | null>(samplePets[0]?.image ?? null);
  const fileRef = useRef<HTMLInputElement>(null);

  // Campaign preview & sharing state
  const [showCampaign, setShowCampaign] = useState(false);
  const [raisedRm, setRaisedRm] = useState(40);
  const [lastReceipt, setLastReceipt] = useState<string | null>(null);
  const [copiedMsg, setCopiedMsg] = useState<string | null>(null);
  const [posterBusy, setPosterBusy] = useState(false);

  const breedOptions = useMemo(
    () => assets.labels.breeds.filter((b) => b.type === type),
    [assets.labels.breeds, type]
  );

  const breedLabel = useMemo(
    () => assets.labels.breeds.find((b) => b.id === breed1)?.name ?? "Mixed Breed",
    [assets.labels.breeds, breed1]
  );

  useEffect(() => {
    let cancelled = false;
    async function run() {
      if (!photoUrl && !photoBlob) return;
      setPhotoStatus("loading");
      setPhotoError(null);
      try {
        let src: Blob;
        if (photoBlob) {
          src = photoBlob;
        } else {
          const resp = await fetch(photoUrl!);
          if (!resp.ok) throw new Error("Could not load sample image");
          src = await resp.blob();
        }
        const { analysis, latencyMs } = await analyzePhotoFull(src);
        if (!cancelled) {
          setPhotoResult(analysis);
          setVisionMs(latencyMs);
          setPhotoStatus("ready");
        }
      } catch (e) {
        if (!cancelled) {
          setPhotoStatus("error");
          setPhotoError(e instanceof Error ? e.message : "ONNX photo model unavailable");
        }
      }
    }
    run();
    return () => { cancelled = true; };
  }, [photoUrl, photoBlob]);

  function handleFile(file: File | undefined) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setPhotoStatus("error");
      setPhotoError("Unsupported file type — please upload a JPG, PNG, or WebP image.");
      return;
    }
    setPhotoBlob(file);
    setSampleImagePath(null);
    setPhotoUrl(URL.createObjectURL(file));
  }

  function loadSample(p: CoreAssets["catalog"][number]) {
    setPhotoBlob(null);
    setPhotoUrl(p.image);
    setSampleImagePath(p.image);
    setName(p.name);
    const sp = p.type === 1 ? 1 : 2;
    setType(sp);
    setAge(p.age_months);
    if (p.breed_id) setBreed1(p.breed_id);
    else setBreed1(sp === 1 ? 307 : 266);
    setBreed2(0);
    setGender(p.gender || 1);
    if (p.color1) setColor1(p.color1);
    if (p.fur_length) setFurLength(p.fur_length);
    if (p.maturity_size) setMaturitySize(p.maturity_size);
    if (p.state_id) setStateId(p.state_id);
    setVaccinated(p.vaccinated);
    setDewormed(p.dewormed);
    setSterilized(p.sterilized);
    setHealth(p.health);
    setFee(p.fee ?? 0);
    setPhotoAmt(Math.max(1, p.photo_amt));
    setDescription(p.description);
    setRaisedRm(Math.min(p.raised_rm, p.goal_rm));
    setLastReceipt(null);
  }

  const textAnalysis = useMemo(
    () => scoreText(assets.textModel, description),
    [assets.textModel, description]
  );

  // Non-pet image safety guard: if petProb < 0.20, fall back to NaN for vision features!
  const isNonPet = Boolean(photoResult && photoResult.petProb < 0.2);

  const baseRecord = useMemo(() => {
    const cleanName = name.trim().toLowerCase();
    const hasName = !["", "no name", "no name yet", "unknown", "nameless"].includes(cleanName) ? 1 : 0;
    const pureBreed = ((breed2 === 0 || breed2 === breed1) && breed1 !== 307) ? 1 : 0;
    const nColors = (color1 > 0 ? 1 : 0) + (color2 > 0 ? 1 : 0) + (color3 > 0 ? 1 : 0);
    const rec: Record<string, number> = {
      Type: type,
      Age: clamp(age, 0, 240),
      Breed1: breed1,
      Breed2: breed2,
      Gender: gender,
      Color1: color1,
      Color2: color2,
      Color3: color3,
      State: stateId,
      MaturitySize: maturitySize,
      FurLength: furLength,
      Vaccinated: vaccinated,
      Dewormed: dewormed,
      Sterilized: sterilized,
      Health: health,
      Quantity: clamp(quantity, 1, 20),
      Fee: clamp(fee, 0, 3000),
      PhotoAmt: clamp(photoAmt, 0, 30),
      VideoAmt: clamp(videoAmt, 0, 10),
      pure_breed: pureBreed,
      has_name: hasName,
      desc_len: description.length,
      desc_words: tokenize(description).length,
      n_colors: nColors,
      rescuer_listings: clamp(rescuerListings, 1, 500),
      text_score: textAnalysis.score,
    };
    if (photoResult && !isNonPet) {
      rec.img_paw_score = photoResult.pawScore;
      rec.img_pet_prob = photoResult.petProb;
      rec.img_focus = photoResult.flags.focus ?? NaN;
      rec.img_eyes = photoResult.flags.eyes ?? NaN;
      rec.img_face = photoResult.flags.face ?? NaN;
      rec.img_near = photoResult.flags.near ?? NaN;
      rec.img_blur = photoResult.flags.blur ?? NaN;
      rec.img_occlusion = photoResult.flags.occlusion ?? NaN;
      rec.img_collage = photoResult.flags.collage ?? NaN;
    }
    return rec;
  }, [
    name, type, age, breed1, breed2, gender, color1, color2, color3, stateId,
    maturitySize, furLength, vaccinated, dewormed, sterilized, health, quantity, fee,
    photoAmt, videoAmt, rescuerListings, description, textAnalysis.score, photoResult, isNonPet,
  ]);

  const { proba, gbmMs } = useMemo(() => {
    const t0 = performance.now();
    const p = predictProba(assets.adoptionModel, rowFromRecord(assets.adoptionModel, baseRecord));
    return { proba: p, gbmMs: Math.round((performance.now() - t0) * 100) / 100 };
  }, [assets.adoptionModel, baseRecord]);

  const goal = useMemo(
    () => estimateGoal(proba, { type, vaccinated, dewormed, sterilized, health }),
    [proba, type, vaccinated, dewormed, sterilized, health]
  );

  // REAL What-If Counterfactual Simulator (live LightGBM including photo quality!)
  const whatIfs = useMemo(() => {
    const expDaysOf = (rec: Record<string, number>) => {
      const p = predictProba(assets.adoptionModel, rowFromRecord(assets.adoptionModel, rec));
      return p.reduce((s, v, i) => s + v * SPEED_DAYS[i], 0);
    };
    const baseD = goal.expectedDays;
    const out: { label: string; deltaDays: number; detail: string; apply?: () => void }[] = [];

    if (photoResult && !isNonPet && photoResult.pawScore < 72) {
      const d = expDaysOf({
        ...baseRecord,
        img_paw_score: Math.min(85, photoResult.pawScore + 22),
        img_eyes: Math.max(0.88, photoResult.flags.eyes ?? 0.88),
        img_face: Math.max(0.92, photoResult.flags.face ?? 0.92),
        img_blur: Math.min(0.05, photoResult.flags.blur ?? 0.05),
      });
      out.push({
        label: `Retake brighter portrait (Pawpularity ${Math.round(photoResult.pawScore)} → ${Math.min(85, Math.round(photoResult.pawScore + 22))})`,
        deltaDays: Math.round((d - baseD) * 10) / 10,
        detail: "Simulated using our multimodal vision-to-adoption model (clear eyes, low blur).",
      });
    }
    if (photoAmt < 6) {
      const target = Math.min(10, photoAmt + 3);
      const d = expDaysOf({ ...baseRecord, PhotoAmt: target });
      out.push({
        label: `Add 3 more photos (${photoAmt} → ${target})`,
        deltaDays: Math.round((d - baseD) * 10) / 10,
        detail: "More angles reduce donor uncertainty and boost adoption speed.",
        apply: () => setPhotoAmt(target),
      });
    }
    if (vaccinated !== 1 || sterilized !== 1 || dewormed !== 1) {
      const d = expDaysOf({ ...baseRecord, Vaccinated: 1, Sterilized: 1, Dewormed: 1 });
      out.push({
        label: "Complete vaccine, deworm & spay/neuter",
        deltaDays: Math.round((d - baseD) * 10) / 10,
        detail: "Also removes pending medical costs from the fundraising goal.",
        apply: () => { setVaccinated(1); setDewormed(1); setSterilized(1); },
      });
    }
    if (description.length < 320) {
      const richer = `${description.trim()} Fully house-trained, gentle with children and calm indoors. Healthy appetite, loves fluffy toys, and ready to meet adopters this weekend.`.trim();
      const ts = scoreText(assets.textModel, richer).score;
      const d = expDaysOf({ ...baseRecord, desc_len: richer.length, desc_words: tokenize(richer).length, text_score: ts });
      out.push({
        label: "Enrich story details (temperament & routine)",
        deltaDays: Math.round((d - baseD) * 10) / 10,
        detail: "Specific, friendly descriptions help adopters imagine life together.",
        apply: () => setDescription(richer),
      });
    }
    return out;
  }, [assets.adoptionModel, assets.textModel, baseRecord, goal.expectedDays, photoResult, isNonPet, photoAmt, vaccinated, sterilized, dewormed, description]);

  function getShareUrl() {
    return buildShareUrl({
      name: name || "Rescue Pet",
      type,
      age: clamp(age, 0, 240),
      breed: breedLabel,
      description,
      vaccinated,
      dewormed,
      sterilized,
      health,
      expectedDays: goal.expectedDays,
      lowDays: goal.lowDays,
      highDays: goal.highDays,
      goalRm: goal.goalRm,
      goalUsd: goal.goalUsd,
      raisedRm,
      pawScore: photoResult && !isNonPet ? Math.round(photoResult.pawScore) : null,
      tiers: goal.suggestedTiers,
      sampleImage: sampleImagePath,
    });
  }

  function copyShareLink() {
    navigator.clipboard?.writeText(getShareUrl()).catch(() => {});
    setCopiedMsg("Shareable link copied! Anyone opening it sees this exact campaign.");
    setTimeout(() => setCopiedMsg(null), 2600);
  }

  async function downloadPoster() {
    setPosterBusy(true);
    try {
      const url = await renderPosterDataUrl({
        name: name || "Rescue Pet",
        speciesLabel: type === 1 ? "Dog" : "Cat",
        ageMonths: clamp(age, 0, 240),
        breedLabel,
        description,
        photoUrl,
        goal,
        pawScore: photoResult && !isNonPet ? photoResult.pawScore : null,
        vaccinated,
        sterilized,
        health,
        shareUrl: getShareUrl(),
      });
      const a = document.createElement("a");
      a.href = url;
      a.download = `pawfund-${(name || "pet").toLowerCase().replace(/[^a-z0-9]+/g, "-")}.png`;
      a.click();
      setCopiedMsg("Poster PNG downloaded (ready for WhatsApp / Instagram Stories)!");
      setTimeout(() => setCopiedMsg(null), 2600);
    } catch {
      setCopiedMsg("Could not render poster image (try uploading a local photo).");
      setTimeout(() => setCopiedMsg(null), 2600);
    } finally {
      setPosterBusy(false);
    }
  }

  function simulateDonate(amountRm: number) {
    setRaisedRm((r) => r + amountRm);
    const id = "SIM-" + Math.random().toString(36).slice(2, 8).toUpperCase();
    setLastReceipt(`Simulated sponsorship of RM ${amountRm} recorded (${id}). No real card charged.`);
  }

  if (showCampaign) {
    const pct = Math.min(100, Math.round((raisedRm / goal.goalRm) * 100));
    return (
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14, flexWrap: "wrap", gap: 8 }}>
          <div>
            <h2 style={{ margin: 0 }}>Shareable Campaign Page (Serverless Preview)</h2>
            <p className="sub" style={{ margin: 0 }}>Encoded into URL hash — zero backend database required. Simulated payments only.</p>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button className="btn btn-secondary btn-sm" onClick={downloadPoster} disabled={posterBusy}>
              {posterBusy ? "Rendering…" : "Download Poster PNG"}
            </button>
            <button className="btn btn-secondary btn-sm" onClick={copyShareLink}>
              Copy Share URL
            </button>
            <button className="btn btn-primary btn-sm" onClick={() => setShowCampaign(false)}>
              ← Back to Studio
            </button>
          </div>
        </div>
        {copiedMsg && <div className="banner">{copiedMsg}</div>}
        <div className="campaign-hero">
          <div>
            {photoUrl ? (
              <img src={photoUrl} alt={name} />
            ) : (
              <div style={{ height: 260, background: "var(--surface-2)", borderRadius: 12, display: "grid", placeItems: "center", color: "var(--muted)" }}>
                No photo uploaded
              </div>
            )}
            <div className="chips" style={{ marginTop: 10 }}>
              <span className="chip accent">{type === 1 ? "Dog" : "Cat"}</span>
              <span className="chip">{clamp(age, 0, 240)} mo</span>
              <span className="chip">{breedLabel}</span>
              <span className="chip">{vaccinated === 1 ? "Vaccinated" : "Needs vaccine"}</span>
              <span className="chip">{sterilized === 1 ? "Sterilized" : "Needs neuter/spay"}</span>
              {photoResult && !isNonPet && <span className="chip good">Photo: {Math.round(photoResult.pawScore)}/100</span>}
            </div>
          </div>
          <div>
            <h2 style={{ fontSize: 26, marginTop: 0 }}>Sponsor {name || "this rescue pet"}</h2>
            <p style={{ fontSize: 14, color: "var(--ink)", marginTop: 6 }}>{description}</p>
            <div className="kpi-row" style={{ marginTop: 14 }}>
              <div className="kpi"><div className="label">Raised</div><div className="value">RM {raisedRm}</div><div className="hint">{pct}% of goal</div></div>
              <div className="kpi"><div className="label">Target Goal</div><div className="value">RM {goal.goalRm}</div><div className="hint">≈ ${goal.goalUsd} USD</div></div>
              <div className="kpi"><div className="label">Est. Stay</div><div className="value">{Math.round(goal.expectedDays)}d</div><div className="hint">IQR {goal.lowDays}–{goal.highDays}d</div></div>
            </div>
            <div className="progress" style={{ height: 12 }}><div style={{ width: `${pct}%` }} /></div>
            <h3>Choose a sponsorship tier (simulated checkout)</h3>
            <div className="tier-row">
              {goal.suggestedTiers.map((t) => (
                <button key={t.amountRm} className="tier" onClick={() => simulateDonate(t.amountRm)}>
                  <strong>RM {t.amountRm}</strong><span>{t.label}</span>
                </button>
              ))}
            </div>
            {lastReceipt && <div className="banner" style={{ marginTop: 10 }}>{lastReceipt}</div>}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className={embedMode ? "" : "grid-2"}>
      {/* LEFT: INPUT FORM */}
      <div className="card">
        <h2>{embedMode ? "PawFund Embeddable Widget" : "1. Upload Photo & Pet Profile"}</h2>
        <p className="sub">Everything runs inside your browser. No photo or form data ever leaves your device.</p>

        <div
          className="dropzone"
          onClick={() => fileRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => { e.preventDefault(); handleFile(e.dataTransfer.files?.[0]); }}
        >
          {photoUrl ? (
            <img src={photoUrl} alt="Uploaded pet" />
          ) : (
            <div style={{ padding: "26px 0", color: "var(--muted)" }}>Drop a pet photo here or click to browse</div>
          )}
          <div style={{ fontSize: 12.5, fontWeight: 600, color: "var(--accent-dark)" }}>
            Click or drag &amp; drop to replace photo
          </div>
          <input ref={fileRef} type="file" accept="image/*" style={{ display: "none" }} onChange={(e) => handleFile(e.target.files?.[0])} />
        </div>

        <div className="samples">
          <span>Try a starter photo:</span>
          {samplePets.map((p) => (
            <button key={p.id} type="button" className="sample-btn" onClick={() => loadSample(p)}>
              <img src={p.image} alt={p.name} />
              {p.name}
            </button>
          ))}
        </div>

        <div className="form-grid">
          <div className="field">
            <label>Pet name</label>
            <input value={name} maxLength={40} onChange={(e) => setName(e.target.value)} placeholder="e.g. Milo" />
          </div>
          <div className="field">
            <label>Species</label>
            <select value={type} onChange={(e) => { const t = Number(e.target.value) as 1 | 2; setType(t); setBreed1(t === 1 ? 307 : 266); setBreed2(0); }}>
              <option value={1}>Dog</option>
              <option value={2}>Cat</option>
            </select>
          </div>
          <div className="field">
            <label>Age (months)</label>
            <input type="number" min={0} max={240} value={age} onChange={(e) => setAge(clamp(Number(e.target.value), 0, 240))} />
          </div>
          <div className="field">
            <label>Primary breed</label>
            <select value={breed1} onChange={(e) => setBreed1(Number(e.target.value))}>
              {breedOptions.map((b) => <option key={b.id} value={b.id}>{b.name}</option>)}
            </select>
          </div>
          <div className="field">
            <label>State (Malaysia)</label>
            <select value={stateId} onChange={(e) => setStateId(Number(e.target.value))}>
              {assets.labels.states.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
            </select>
          </div>
          <div className="field">
            <label>Gender</label>
            <select value={gender} onChange={(e) => setGender(Number(e.target.value))}>
              <option value={1}>Male</option>
              <option value={2}>Female</option>
              <option value={3}>Mixed (group)</option>
            </select>
          </div>
          <div className="field">
            <label>Health</label>
            <select value={health} onChange={(e) => setHealth(Number(e.target.value))}>
              <option value={1}>Healthy</option>
              <option value={2}>Minor injury</option>
              <option value={3}>Serious injury</option>
            </select>
          </div>
          <div className="field">
            <label>Vaccinated</label>
            <select value={vaccinated} onChange={(e) => setVaccinated(Number(e.target.value))}>
              <option value={1}>Yes</option>
              <option value={2}>No</option>
              <option value={3}>Not sure</option>
            </select>
          </div>
          <div className="field">
            <label>Sterilized</label>
            <select value={sterilized} onChange={(e) => setSterilized(Number(e.target.value))}>
              <option value={1}>Yes</option>
              <option value={2}>No</option>
              <option value={3}>Not sure</option>
            </select>
          </div>
          <div className="field">
            <label>Dewormed</label>
            <select value={dewormed} onChange={(e) => setDewormed(Number(e.target.value))}>
              <option value={1}>Yes</option>
              <option value={2}>No</option>
              <option value={3}>Not sure</option>
            </select>
          </div>
          <div className="field">
            <label>Primary color</label>
            <select value={color1} onChange={(e) => setColor1(Number(e.target.value))}>
              {assets.labels.colors.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
          </div>
          <div className="field">
            <label>Fur length</label>
            <select value={furLength} onChange={(e) => setFurLength(Number(e.target.value))}>
              <option value={1}>Short</option>
              <option value={2}>Medium</option>
              <option value={3}>Long</option>
            </select>
          </div>
          <div className="field">
            <label>Maturity size</label>
            <select value={maturitySize} onChange={(e) => setMaturitySize(Number(e.target.value))}>
              <option value={1}>Small</option>
              <option value={2}>Medium</option>
              <option value={3}>Large</option>
              <option value={4}>Extra Large</option>
            </select>
          </div>
          <div className="field">
            <label>Photos on listing</label>
            <input type="number" min={0} max={30} value={photoAmt} onChange={(e) => setPhotoAmt(clamp(Number(e.target.value), 0, 30))} />
          </div>
          <div className="field">
            <label>Adoption fee (RM)</label>
            <input type="number" min={0} max={3000} value={fee} onChange={(e) => setFee(clamp(Number(e.target.value), 0, 3000))} />
          </div>
          <div className="field">
            <label>Shelter active listings</label>
            <input type="number" min={1} max={500} value={rescuerListings} onChange={(e) => setRescuerListings(clamp(Number(e.target.value), 1, 500))} />
          </div>
          <div className="field full">
            <label>Story / description ({description.length} chars)</label>
            <textarea value={description} maxLength={2000} onChange={(e) => setDescription(e.target.value)} />
          </div>
        </div>
        <input type="hidden" value={`${color2}-${color3}-${videoAmt}-${quantity}`} readOnly onChange={() => { setColor2(0); setColor3(0); setVideoAmt(0); setQuantity(1); }} />
      </div>

      {/* RIGHT: LIVE ML OUTPUT */}
      <div style={{ display: "flex", flexDirection: "column", gap: 16, marginTop: embedMode ? 16 : 0 }}>
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <h2 style={{ margin: 0 }}>2. Live AI Forecast &amp; Fundraising Goal</h2>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              <button className="btn btn-secondary btn-sm" onClick={downloadPoster} disabled={posterBusy}>
                {posterBusy ? "Rendering…" : "Poster PNG"}
              </button>
              <button className="btn btn-secondary btn-sm" onClick={copyShareLink}>
                Share URL
              </button>
              <button className="btn btn-primary btn-sm" onClick={() => setShowCampaign(true)}>
                Preview Sponsor Page →
              </button>
            </div>
          </div>
          <div className="chips" style={{ margin: "6px 0 12px" }}>
            <span className="chip accent">LightGBM: {gbmMs} ms</span>
            {visionMs !== null && <span className="chip accent">ONNX Vision: {visionMs} ms</span>}
            <span className="chip good">Server Cost: $0.00</span>
          </div>
          {copiedMsg && <div className="banner">{copiedMsg}</div>}
          {isNonPet && (
            <div className="tip high">
              <strong>Non-pet image detected ({Math.round((photoResult?.petProb ?? 0) * 100)}% pet confidence)</strong>
              Safely excluded visual features from the adoption forecast so non-pet photos never skew the fundraising goal.
            </div>
          )}

          <div className="kpi-row">
            <div className="kpi">
              <div className="label">Est. Wait Time</div>
              <div className="value">{goal.expectedDays}d</div>
              <div className="hint">IQR {goal.lowDays}–{goal.highDays} days</div>
            </div>
            <div className="kpi">
              <div className="label">Suggested Goal</div>
              <div className="value">RM {goal.goalRm}</div>
              <div className="hint">≈ ${goal.goalUsd} USD</div>
            </div>
            <div className="kpi">
              <div className="label">Photo Appeal</div>
              <div className="value">{photoResult && !isNonPet ? `${Math.round(photoResult.pawScore)}` : "—"}</div>
              <div className="hint">
                {isNonPet ? "Non-pet guard active" : photoStatus === "loading" ? "Running ONNX…" : photoStatus === "ready" ? "Pawpularity / 100" : "Model pending"}
              </div>
            </div>
          </div>

          <h3>Adoption-Speed Probability Distribution</h3>
          <div className="bars">
            {proba.map((p, i) => (
              <div className="bar-row" key={i}>
                <span>{SPEED_LABELS[i]}</span>
                <div className="bar-track">
                  <div className={`bar-fill ${i === 4 ? "danger" : i === 3 ? "warm" : ""}`} style={{ width: `${Math.round(p * 100)}%` }} />
                </div>
                <span style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>{Math.round(p * 100)}%</span>
              </div>
            ))}
          </div>

          {whatIfs.length > 0 && (
            <>
              <h3>What-If Counterfactual Simulator (live multimodal model)</h3>
              <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
                {whatIfs.map((w) => (
                  <div key={w.label} className="tip ok" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, margin: 0 }}>
                    <div>
                      <strong>
                        {w.label}{" "}
                        <span className={`chip ${w.deltaDays < 0 ? "good" : "warn"}`} style={{ marginLeft: 4 }}>
                          {w.deltaDays <= 0 ? `${w.deltaDays}d wait` : `+${w.deltaDays}d`}
                        </span>
                      </strong>
                      <span style={{ fontSize: 12, color: "var(--muted)" }}>{w.detail}</span>
                    </div>
                    {w.apply && <button type="button" className="btn btn-secondary btn-sm" onClick={w.apply}>Apply</button>}
                  </div>
                ))}
              </div>
            </>
          )}

          <h3>Goal Calculation Breakdown</h3>
          <table className="breakdown">
            <tbody>
              <tr>
                <td>Estimated daily boarding &amp; food ({goal.expectedDays}d × RM {goal.dailyCostRm.toFixed(2)})</td>
                <td className="num">RM {goal.boardingRm}</td>
              </tr>
              {goal.medicalItems.map((m) => (
                <tr key={m.label}>
                  <td>{m.label}</td>
                  <td className="num">RM {m.amountRm}</td>
                </tr>
              ))}
              {goal.medicalItems.length === 0 && (
                <tr>
                  <td style={{ color: "var(--muted)" }}>All core medical items already completed</td>
                  <td className="num">RM 0</td>
                </tr>
              )}
              <tr className="total">
                <td>Recommended campaign target (rounded)</td>
                <td className="num">RM {goal.goalRm} (≈ ${goal.goalUsd})</td>
              </tr>
            </tbody>
          </table>

          <h3>Top Text Signals (TF-IDF + Ridge)</h3>
          <div className="chips">
            {textAnalysis.contributions.slice(0, 8).map((c) => (
              <span key={c.word} className={`chip ${c.effect < 0 ? "good" : "warn"}`}>
                {c.word} {c.effect < 0 ? "↑ faster" : "↓ slower"}
              </span>
            ))}
            {textAnalysis.contributions.length === 0 && <span className="chip">Write a description to see word signals</span>}
          </div>
        </div>

        {/* PHOTO ANALYSIS CARD */}
        <div className="card">
          <h2 style={{ marginTop: 0 }}>3. On-Device Photo Coach (ONNX Runtime Web)</h2>
          {photoStatus === "loading" && (
            <p className="sub">Loading vision backbone in browser WASM… (cached after first load)</p>
          )}
          {photoStatus === "error" && (
            <div className="tip medium">
              <strong>Vision model unavailable in this session</strong>
              {photoError}. Adoption-speed &amp; fundraising goal calculations continue to work offline.
            </div>
          )}
          {photoStatus === "ready" && photoResult && (
            <>
              <div className="chips" style={{ marginBottom: 10 }}>
                <span className={`chip ${photoResult.petProb >= 0.35 ? "good" : "bad"}`}>
                  Pet confidence: {Math.round(photoResult.petProb * 100)}%
                </span>
                <span className="chip accent">
                  Detected: {photoResult.dogProb >= 0.5 ? `Dog (${Math.round(photoResult.dogProb * 100)}%)` : `Cat (${Math.round((1 - photoResult.dogProb) * 100)}%)`}
                </span>
                <button type="button" className="btn btn-secondary btn-sm" onClick={() => setType(photoResult.dogProb >= 0.5 ? 1 : 2)}>
                  Apply species
                </button>
              </div>
              {photoResult.tips.map((t) => (
                <div key={t.title} className={`tip ${t.impact}`}>
                  <strong>{t.title}</strong>
                  {t.detail}
                </div>
              ))}
              <h3>Predicted Composition Signals</h3>
              <div className="chips">
                {["focus", "eyes", "face", "near", "action", "blur", "occlusion", "collage"].map((k) => {
                  const v = photoResult.flags[k];
                  if (v === undefined) return null;
                  return <span key={k} className="chip">{k}: {Math.round(v * 100)}%</span>;
                })}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
