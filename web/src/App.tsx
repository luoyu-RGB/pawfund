import { useEffect, useState } from "react";
import { loadCoreAssets, type CoreAssets } from "./ml/engine";
import { parseSharedCampaignFromHash, type SharedCampaign } from "./ml/share";
import RescuerStudio from "./components/RescuerStudio";
import ShelterTwin from "./components/ShelterTwin";
import DonorFeed from "./components/DonorFeed";
import FraudShield from "./components/FraudShield";
import ModelsCost from "./components/ModelsCost";

type Tab = "studio" | "twin" | "donor" | "fraud" | "models";

function SharedCampaignView({
  campaign,
  onExit,
}: {
  campaign: SharedCampaign;
  onExit: () => void;
}) {
  const [raised, setRaised] = useState(campaign.raisedRm);
  const [receipt, setReceipt] = useState<string | null>(null);
  const pct = Math.min(100, Math.round((raised / Math.max(1, campaign.goalRm)) * 100));

  function donate(rm: number) {
    setRaised((r) => r + rm);
    const id = "SIM-" + Math.random().toString(36).slice(2, 8).toUpperCase();
    setReceipt(`Simulated sponsorship of RM ${rm} recorded (${id}). No real payment processed.`);
  }

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12, flexWrap: "wrap", gap: 8 }}>
        <span className="chip accent">Shared via Serverless URL Link (Zero Backend DB)</span>
        <button className="btn btn-secondary btn-sm" onClick={onExit}>Open Full PawFund App →</button>
      </div>
      <div className="campaign-hero">
        <div>
          {campaign.sampleImage ? (
            <img src={campaign.sampleImage} alt={campaign.name} />
          ) : (
            <div style={{ height: 260, borderRadius: 12, background: "var(--surface-2)", display: "grid", placeItems: "center", color: "var(--muted)" }}>
              Custom pet campaign (photo kept private on rescuer device)
            </div>
          )}
          <div className="chips" style={{ marginTop: 10 }}>
            <span className="chip accent">{campaign.type === 1 ? "Dog" : "Cat"}</span>
            <span className="chip">{campaign.age} mo</span>
            <span className="chip">{campaign.breed}</span>
            {campaign.pawScore !== null && <span className="chip good">Photo: {campaign.pawScore}/100</span>}
          </div>
        </div>
        <div>
          <h2 style={{ fontSize: 28, marginTop: 0 }}>Sponsor {campaign.name}</h2>
          <p>{campaign.description}</p>
          <div className="kpi-row">
            <div className="kpi"><div className="label">Raised</div><div className="value">RM {raised}</div><div className="hint">{pct}%</div></div>
            <div className="kpi"><div className="label">Goal</div><div className="value">RM {campaign.goalRm}</div><div className="hint">≈ ${campaign.goalUsd}</div></div>
            <div className="kpi"><div className="label">Est. Stay</div><div className="value">{Math.round(campaign.expectedDays)}d</div><div className="hint">{campaign.lowDays}–{campaign.highDays}d</div></div>
          </div>
          <div className="progress" style={{ height: 12 }}><div style={{ width: `${pct}%` }} /></div>
          <h3>Sponsor a care tier (simulated)</h3>
          <div className="tier-row">
            {campaign.tiers.map((t) => (
              <button key={t.amountRm} className="tier" onClick={() => donate(t.amountRm)}>
                <strong>RM {t.amountRm}</strong><span>{t.label}</span>
              </button>
            ))}
          </div>
          {receipt && <div className="banner">{receipt}</div>}
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>("studio");
  const [assets, setAssets] = useState<CoreAssets | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [shared, setShared] = useState<SharedCampaign | null>(() => parseSharedCampaignFromHash());

  const embedMode = new URLSearchParams(window.location.search).get("embed") === "1";

  useEffect(() => {
    loadCoreAssets()
      .then(setAssets)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load models"));
  }, []);

  if (shared) {
    return (
      <div className="app">
        <header className="topbar">
          <div className="brand">
            <div className="brand-mark">PF</div>
            <div>
              <h1>PawFund</h1>
              <p>Shared rescue sponsorship campaign</p>
            </div>
          </div>
        </header>
        <SharedCampaignView
          campaign={shared}
          onExit={() => {
            window.history.replaceState(null, "", window.location.pathname + window.location.search);
            setShared(null);
          }}
        />
      </div>
    );
  }

  return (
    <div className="app" style={embedMode ? { maxWidth: 680, padding: "12px 14px 28px" } : undefined}>
      {!embedMode && (
        <header className="topbar">
          <div className="brand">
            <div className="brand-mark">PF</div>
            <div>
              <h1>PawFund</h1>
              <p>Browser-side multimodal AI fundraising for PetFinder.my, shelters &amp; pet owners</p>
            </div>
          </div>
          <nav className="nav">
            <button className={tab === "studio" ? "active" : ""} onClick={() => setTab("studio")}>Rescuer Studio</button>
            <button className={tab === "twin" ? "active" : ""} onClick={() => setTab("twin")}>★ Shelter Twin</button>
            <button className={tab === "donor" ? "active" : ""} onClick={() => setTab("donor")}>Donor Feed</button>
            <button className={tab === "fraud" ? "active" : ""} onClick={() => setTab("fraud")}>Bot Shield</button>
            <button className={tab === "models" ? "active" : ""} onClick={() => setTab("models")}>Models &amp; Cost</button>
          </nav>
        </header>
      )}

      {!embedMode && (
        <div className="banner">
          <span>
            <strong>100% client-side ML:</strong> Multimodal LightGBM + ONNX Vision + PCA Cosine Retrieval run in your browser · <strong>$0.00/mo</strong> server cost.
          </span>
          <span style={{ fontSize: 12 }}>Demo uses simulated payments &amp; Kaggle starter data only.</span>
        </div>
      )}

      {error && <div className="banner warn">Failed to load model assets: {error}</div>}

      {!assets && !error && (
        <div className="card" style={{ textAlign: "center", padding: 48, color: "var(--muted)" }}>
          Loading compact models (~1.3 MB)…
        </div>
      )}

      {assets && (
        <>
          {embedMode ? (
            <RescuerStudio assets={assets} embedMode />
          ) : (
            <>
              {tab === "studio" && <RescuerStudio assets={assets} />}
              {tab === "twin" && <ShelterTwin assets={assets} />}
              {tab === "donor" && <DonorFeed assets={assets} />}
              {tab === "fraud" && <FraudShield assets={assets} />}
              {tab === "models" && <ModelsCost assets={assets} />}
            </>
          )}
        </>
      )}

      {!embedMode && (
        <footer className="footer">
          PawFund — PetFinder.my AI Fur Good Hackathon Submission · Open-source (MIT License) · No live PetFinder.my scraping
        </footer>
      )}
    </div>
  );
}
