import { useEffect, useState } from "react";
import { loadCoreAssets, type CoreAssets } from "./ml/engine";
import RescuerStudio from "./components/RescuerStudio";
import DonorFeed from "./components/DonorFeed";
import FraudShield from "./components/FraudShield";
import ModelsCost from "./components/ModelsCost";

type Tab = "studio" | "donor" | "fraud" | "models";

export default function App() {
  const [tab, setTab] = useState<Tab>("studio");
  const [assets, setAssets] = useState<CoreAssets | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadCoreAssets()
      .then(setAssets)
      .catch((e) => setError(e instanceof Error ? e.message : "Failed to load models"));
  }, []);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">PF</div>
          <div>
            <h1>PawFund</h1>
            <p>Browser-side AI fundraising for PetFinder.my, shelters &amp; rescuers</p>
          </div>
        </div>
        <nav className="nav">
          <button className={tab === "studio" ? "active" : ""} onClick={() => setTab("studio")}>Rescuer Studio</button>
          <button className={tab === "donor" ? "active" : ""} onClick={() => setTab("donor")}>Donor Feed</button>
          <button className={tab === "fraud" ? "active" : ""} onClick={() => setTab("fraud")}>Bot Shield</button>
          <button className={tab === "models" ? "active" : ""} onClick={() => setTab("models")}>Models &amp; Cost</button>
        </nav>
      </header>

      <div className="banner">
        <span>
          <strong>100% client-side ML:</strong> LightGBM + TF-IDF Ridge + ONNX Vision run right in your browser · <strong>$0.00/mo</strong> server inference cost.
        </span>
        <span style={{ fontSize: 12 }}>Demo uses simulated payments &amp; Kaggle starter data only.</span>
      </div>

      {error && (
        <div className="banner warn">Failed to load model assets: {error}</div>
      )}

      {!assets && !error && (
        <div className="card" style={{ textAlign: "center", padding: 48, color: "var(--muted)" }}>
          Loading compact models (~1.1 MB)…
        </div>
      )}

      {assets && (
        <>
          {tab === "studio" && <RescuerStudio assets={assets} />}
          {tab === "donor" && <DonorFeed assets={assets} />}
          {tab === "fraud" && <FraudShield assets={assets} />}
          {tab === "models" && <ModelsCost assets={assets} />}
        </>
      )}

      <footer className="footer">
        PawFund — PetFinder.my AI Fur Good Hackathon Submission · Open-source (MIT License) · No live PetFinder.my scraping
      </footer>
    </div>
  );
}
