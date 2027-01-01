import { useMemo, useState } from "react";
import type { CoreAssets } from "../ml/engine";
import { predictProba, rowFromRecord } from "../ml/gbm";

interface Props {
  assets: CoreAssets;
}

type EventState = {
  amount_rm: number;
  dwell_sec: number;
  events_per_min_ip: number;
  unique_campaigns_ip: number;
  inter_arrival_sec: number;
  session_events: number;
  is_new_device: number;
  hour_of_day: number;
  scroll_depth: number;
  share_click_ratio: number;
};

const PRESETS: Record<string, { label: string; desc: string; state: EventState }> = {
  normal: {
    label: "Normal donor",
    desc: "Organic visitor reading the story and sponsoring RM 50.",
    state: { amount_rm: 50, dwell_sec: 75, events_per_min_ip: 1, unique_campaigns_ip: 1, inter_arrival_sec: 140, session_events: 3, is_new_device: 0, hour_of_day: 20, scroll_depth: 0.72, share_click_ratio: 0.25 },
  },
  viral: {
    label: "Legitimate viral spike",
    desc: "Office/campus NAT burst from social media, BUT real reading time & scroll depth.",
    state: { amount_rm: 25, dwell_sec: 55, events_per_min_ip: 7, unique_campaigns_ip: 1, inter_arrival_sec: 8, session_events: 2, is_new_device: 1, hour_of_day: 19, scroll_depth: 0.65, share_click_ratio: 0.35 },
  },
  stealth: {
    label: "Stealth bot",
    desc: "Mimics moderate dwell time, but hits multiple campaigns rapidly.",
    state: { amount_rm: 15, dwell_sec: 22, events_per_min_ip: 8, unique_campaigns_ip: 4, inter_arrival_sec: 10, session_events: 9, is_new_device: 1, hour_of_day: 3, scroll_depth: 0.42, share_click_ratio: 0.60 },
  },
  bot: {
    label: "Bot flood",
    desc: "Automated rapid-fire requests with near-zero dwell time.",
    state: { amount_rm: 10, dwell_sec: 1.5, events_per_min_ip: 24, unique_campaigns_ip: 7, inter_arrival_sec: 0.8, session_events: 20, is_new_device: 1, hour_of_day: 3, scroll_depth: 0.08, share_click_ratio: 0.82 },
  },
  micro: {
    label: "Card-testing micro-spam",
    desc: "Repeated tiny RM 2–3 probes across several campaigns from one IP.",
    state: { amount_rm: 2, dwell_sec: 6, events_per_min_ip: 12, unique_campaigns_ip: 5, inter_arrival_sec: 4, session_events: 10, is_new_device: 1, hour_of_day: 1, scroll_depth: 0.2, share_click_ratio: 0.35 },
  },
};

export default function FraudShield({ assets }: Props) {
  const [ev, setEv] = useState<EventState>(PRESETS.normal.state);

  const abuseProb = useMemo(() => {
    return predictProba(assets.fraudModel, rowFromRecord(assets.fraudModel, ev))[1];
  }, [assets.fraudModel, ev]);

  const verdict =
    abuseProb >= 0.7 ? { cls: "block", label: "BLOCK / Quarantine for Review" }
    : abuseProb >= 0.35 ? { cls: "challenge", label: "CHALLENGE (Step-up Turnstile / rate limit)" }
    : { cls: "allow", label: "ALLOW (Genuine donor / engagement)" };

  const fr = (assets.reports?.fraud ?? {}) as Record<string, any>;
  const rows = [
    { name: "Heuristic rule baseline", d: fr.rule_baseline },
    { name: "IsolationForest (unsupervised)", d: fr.isolation_forest },
    { name: "LightGBM (deployed, thr=0.50)", d: fr.lightgbm, hi: true },
  ];

  return (
    <div className="grid-2">
      <div className="card">
        <h2>Bot &amp; Abuse Shield (Client-Side Simulation)</h2>
        <p className="sub">
          Protects sponsor matching funds from bot floods, stealth scrapers, and card-testing—without blocking genuine viral spikes.
        </p>

        <div className="chips" style={{ marginBottom: 14 }}>
          {Object.entries(PRESETS).map(([k, p]) => (
            <button key={k} className="btn btn-secondary btn-sm" onClick={() => setEv(p.state)} title={p.desc}>
              {p.label}
            </button>
          ))}
        </div>

        <div className="slider-row">
          <label><span>Donation amount</span><span>RM {ev.amount_rm}</span></label>
          <input type="range" min={1} max={300} value={ev.amount_rm} onChange={(e) => setEv({ ...ev, amount_rm: Number(e.target.value) })} />
        </div>
        <div className="slider-row">
          <label><span>Page dwell time</span><span>{ev.dwell_sec}s</span></label>
          <input type="range" min={0} max={180} step={0.5} value={ev.dwell_sec} onChange={(e) => setEv({ ...ev, dwell_sec: Number(e.target.value) })} />
        </div>
        <div className="slider-row">
          <label><span>Events per minute (IP)</span><span>{ev.events_per_min_ip}</span></label>
          <input type="range" min={1} max={40} value={ev.events_per_min_ip} onChange={(e) => setEv({ ...ev, events_per_min_ip: Number(e.target.value) })} />
        </div>
        <div className="slider-row">
          <label><span>Unique campaigns (IP)</span><span>{ev.unique_campaigns_ip}</span></label>
          <input type="range" min={1} max={15} value={ev.unique_campaigns_ip} onChange={(e) => setEv({ ...ev, unique_campaigns_ip: Number(e.target.value) })} />
        </div>
        <div className="slider-row">
          <label><span>Inter-arrival time</span><span>{ev.inter_arrival_sec}s</span></label>
          <input type="range" min={0.2} max={180} step={0.2} value={ev.inter_arrival_sec} onChange={(e) => setEv({ ...ev, inter_arrival_sec: Number(e.target.value) })} />
        </div>
        <div className="slider-row">
          <label><span>Scroll depth</span><span>{Math.round(ev.scroll_depth * 100)}%</span></label>
          <input type="range" min={0} max={1} step={0.01} value={ev.scroll_depth} onChange={(e) => setEv({ ...ev, scroll_depth: Number(e.target.value) })} />
        </div>
        <div className="slider-row">
          <label><span>Share-click ratio</span><span>{Math.round(ev.share_click_ratio * 100)}%</span></label>
          <input type="range" min={0} max={1} step={0.01} value={ev.share_click_ratio} onChange={(e) => setEv({ ...ev, share_click_ratio: Number(e.target.value) })} />
        </div>
      </div>

      <div className="card">
        <h2>Live Risk Decision</h2>
        <div className={`verdict ${verdict.cls}`}>
          <div style={{ fontSize: 12, textTransform: "uppercase", letterSpacing: "0.05em" }}>Abuse Probability</div>
          <div style={{ fontSize: 38, fontWeight: 900, margin: "4px 0" }}>{(abuseProb * 100).toFixed(1)}%</div>
          <div>{verdict.label}</div>
        </div>

        <h3>Noisy Synthetic Benchmark (30,000 events, ~6.5% abuse, 35% stealth bots)</h3>
        <table className="breakdown">
          <thead>
            <tr>
              <th>Detector</th>
              <th className="num">PR-AUC</th>
              <th className="num">P@5%</th>
              <th className="num">F1</th>
              <th className="num">Viral FPR</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name} className={r.hi ? "total" : ""}>
                <td>{r.name}</td>
                <td className="num">{r.d?.pr_auc?.toFixed(3) ?? "—"}</td>
                <td className="num">{r.d?.precision_at_5pct !== undefined ? `${(r.d.precision_at_5pct * 100).toFixed(1)}%` : "—"}</td>
                <td className="num">{r.d?.f1?.toFixed(3) ?? "—"}</td>
                <td className="num">{r.d?.viral_fpr !== undefined ? `${(r.d.viral_fpr * 100).toFixed(1)}%` : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="tip ok" style={{ marginTop: 10 }}>
          <strong>Why this matters</strong>
          Naive IP-rate rules falsely block <strong>{fr.rule_baseline?.viral_fpr !== undefined ? `${(fr.rule_baseline.viral_fpr * 100).toFixed(1)}%` : "40.9%"}</strong> of legitimate viral spikes. LightGBM cuts that by nearly 10× while catching <strong>{fr.lightgbm?.recall_at_2pct_viral_fpr !== undefined ? `${(fr.lightgbm.recall_at_2pct_viral_fpr * 100).toFixed(1)}%` : "61.0%"}</strong> of abuse at a 2% viral FPR budget.
        </div>
        <div className="tip medium">
          <strong>Honest Limitation &amp; Production Layer</strong>
          Evaluated on intentionally overlapping synthetic logs (no live PetFinder.my logs available). In production, this scorer pairs with free edge protections (Cloudflare WAF / Turnstile) and recalibrates on real transaction logs.
        </div>
      </div>
    </div>
  );
}
