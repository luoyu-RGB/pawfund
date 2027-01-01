import { useMemo, useState } from "react";
import type { CoreAssets } from "../ml/engine";
import { rankPets, type DonorPrefs, type RankedPet } from "../ml/recommend";

interface Props {
  assets: CoreAssets;
}

type NeedFilter = "all" | "vaccine" | "neuter" | "injured";

export default function DonorFeed({ assets }: Props) {
  const [pets, setPets] = useState(assets.catalog);
  const [prefs, setPrefs] = useState<DonorPrefs>({ species: "all", focus: "balanced" });
  const [need, setNeed] = useState<NeedFilter>("all");
  const [selected, setSelected] = useState<RankedPet | null>(null);
  const [receipt, setReceipt] = useState<string | null>(null);

  const ranked = useMemo(() => {
    const base = rankPets(pets, prefs);
    if (need === "vaccine") return base.filter((p) => p.vaccinated !== 1);
    if (need === "neuter") return base.filter((p) => p.sterilized !== 1);
    if (need === "injured") return base.filter((p) => p.health >= 2);
    return base;
  }, [pets, prefs, need]);

  function sponsor(petId: string, amountRm: number) {
    setPets((prev) =>
      prev.map((p) => (p.id === petId ? { ...p, raised_rm: p.raised_rm + amountRm } : p))
    );
    setSelected((prev) => (prev && prev.id === petId ? { ...prev, raised_rm: prev.raised_rm + amountRm } : prev));
    const code = "SIM-" + Math.random().toString(36).slice(2, 8).toUpperCase();
    setReceipt(`Simulated donation of RM ${amountRm} confirmed (${code}). No real payment processed.`);
  }

  return (
    <div>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
          <div>
            <h2 style={{ margin: 0 }}>Smart Donor Feed ({ranked.length} pets)</h2>
            <p className="sub" style={{ margin: 0 }}>
              Real pets from the Kaggle PetFinder starter dataset (no live scraping). Ranked transparently by predicted wait time, medical gap, and funding progress.
            </p>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <select value={prefs.species} onChange={(e) => setPrefs({ ...prefs, species: e.target.value as DonorPrefs["species"] })} style={{ padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border)" }}>
              <option value="all">All species</option>
              <option value="dog">Dogs only</option>
              <option value="cat">Cats only</option>
            </select>
            <select value={need} onChange={(e) => setNeed(e.target.value as NeedFilter)} style={{ padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border)" }}>
              <option value="all">All medical needs</option>
              <option value="vaccine">Needs vaccination</option>
              <option value="neuter">Needs spay / neuter</option>
              <option value="injured">Injured / vet care</option>
            </select>
            <select value={prefs.focus} onChange={(e) => setPrefs({ ...prefs, focus: e.target.value as DonorPrefs["focus"] })} style={{ padding: "8px 10px", borderRadius: 8, border: "1px solid var(--border)" }}>
              <option value="balanced">Balanced impact</option>
              <option value="urgent">Most urgent stay / medical</option>
              <option value="senior">Senior pets</option>
              <option value="almost_funded">Almost funded</option>
            </select>
          </div>
        </div>
      </div>

      {ranked.length === 0 ? (
        <div className="card" style={{ marginTop: 16, textAlign: "center", color: "var(--muted)" }}>
          No starter pets match this medical-need filter. Try switching to “All medical needs”.
        </div>
      ) : (
        <div className="pet-grid">
          {ranked.map((p) => {
            const pct = Math.min(100, Math.round((p.raised_rm / Math.max(1, p.goal_rm)) * 100));
            return (
              <div className="pet-card" key={p.id}>
                <img src={p.image} alt={p.name} loading="lazy" />
                <div className="pet-body">
                  <div className="pet-title">
                    <h3>{p.name}</h3>
                    <span className="chip accent">Match {p.matchScore}</span>
                  </div>
                  <div style={{ fontSize: 12, color: "var(--muted)" }}>
                    {p.type === 1 ? "Dog" : "Cat"} · {p.breed} · {p.age_months} mo · {p.state}
                  </div>
                  <div className="chips">
                    <span className={`chip ${p.is_urgent ? "warn" : "good"}`}>{p.reason}</span>
                    {p.vaccinated !== 1 && <span className="chip bad">Needs vaccine</span>}
                    {p.sterilized !== 1 && <span className="chip">Needs neuter</span>}
                    <span className="chip">Photo {Math.round(p.paw_score)}/100</span>
                  </div>
                  <p className="pet-desc">{p.description}</p>
                  <div style={{ marginTop: "auto" }}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, fontWeight: 700 }}>
                      <span>RM {p.raised_rm} raised</span>
                      <span style={{ color: "var(--muted)" }}>of RM {p.goal_rm} ({pct}%)</span>
                    </div>
                    <div className="progress"><div style={{ width: `${pct}%` }} /></div>
                    <button
                      className="btn btn-primary btn-sm"
                      style={{ width: "100%", marginTop: 10 }}
                      onClick={() => { setSelected(p); setReceipt(null); }}
                    >
                      Sponsor {p.name}
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {selected && (
        <div className="modal-backdrop" onClick={() => setSelected(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", gap: 14, alignItems: "center" }}>
              <img src={selected.image} alt={selected.name} style={{ width: 78, height: 78, borderRadius: 12, objectFit: "cover" }} />
              <div>
                <h2 style={{ margin: 0 }}>{selected.name}</h2>
                <div style={{ fontSize: 13, color: "var(--muted)" }}>
                  {selected.breed} · {selected.age_months} mo · Est. {Math.round(selected.exp_days)} days in care
                </div>
              </div>
            </div>
            <p style={{ fontSize: 13.5, marginTop: 12 }}>{selected.description}</p>
            <div className="tier-row">
              <button className="tier" onClick={() => sponsor(selected.id, 25)}>
                <strong>RM 25</strong><span>~{Math.max(1, Math.round(25 / selected.daily_cost_rm))}d food &amp; care</span>
              </button>
              <button className="tier" onClick={() => sponsor(selected.id, 65)}>
                <strong>RM 65</strong><span>1 core vaccine</span>
              </button>
              <button className="tier" onClick={() => sponsor(selected.id, selected.type === 1 ? 180 : 110)}>
                <strong>RM {selected.type === 1 ? 180 : 110}</strong><span>Spay / neuter</span>
              </button>
            </div>
            {receipt && <div className="banner">{receipt}</div>}
            <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 10 }}>
              <button className="btn btn-secondary btn-sm" onClick={() => setSelected(null)}>Close</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
