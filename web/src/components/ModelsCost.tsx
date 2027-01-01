import type { CoreAssets } from "../ml/engine";

interface Props {
  assets: CoreAssets;
}

function CalibrationSvg({ pts }: { pts: { pred: number; true: number }[] }) {
  if (!pts.length) return null;
  const W = 320, H = 200, pad = 34;
  const maxV = Math.max(120, ...pts.map((p) => Math.max(p.pred, p.true)));
  const sx = (v: number) => pad + (v / maxV) * (W - pad - 14);
  const sy = (v: number) => H - pad - (v / maxV) * (H - pad - 14);
  const line = pts.map((p) => `${sx(p.pred).toFixed(1)},${sy(p.true).toFixed(1)}`).join(" ");
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
      <line x1={pad} y1={H - pad} x2={W - 14} y2={H - pad} stroke="#cfc7b7" />
      <line x1={pad} y1={pad / 2} x2={pad} y2={H - pad} stroke="#cfc7b7" />
      <line x1={sx(0)} y1={sy(0)} x2={sx(maxV)} y2={sy(maxV)} stroke="#9ca3af" strokeDasharray="4 4" />
      <polyline fill="none" stroke="#0f766e" strokeWidth={2.5} points={line} />
      {pts.map((p, i) => (
        <circle key={i} cx={sx(p.pred)} cy={sy(p.true)} r={3.8} fill="#0f766e" />
      ))}
      <text x={W / 2} y={H - 6} fontSize={10} textAnchor="middle" fill="#5c655f">Predicted expected days</text>
      <text x={11} y={H / 2} fontSize={10} textAnchor="middle" fill="#5c655f" transform={`rotate(-90 11 ${H / 2})`}>True mean days</text>
    </svg>
  );
}

function ConfusionSvg({ cm }: { cm: number[][] }) {
  if (!cm?.length) return null;
  const maxC = Math.max(1, ...cm.flat());
  const cell = 38, pad = 34;
  return (
    <svg viewBox={`0 0 ${pad + cell * 5 + 10} ${pad + cell * 5 + 14}`} style={{ width: "100%", maxWidth: 260, height: "auto", display: "block", margin: "0 auto" }}>
      {cm.map((row, r) =>
        row.map((val, c) => {
          const alpha = 0.08 + 0.85 * (val / maxC);
          return (
            <g key={`${r}-${c}`}>
              <rect x={pad + c * cell} y={10 + r * cell} width={cell - 2} height={cell - 2} rx={4} fill={`rgba(15, 118, 110, ${alpha.toFixed(2)})`} />
              <text x={pad + c * cell + (cell - 2) / 2} y={10 + r * cell + 22} fontSize={9.5} fontWeight={600} textAnchor="middle" fill={alpha > 0.5 ? "#fff" : "#1f2421"}>
                {val}
              </text>
            </g>
          );
        })
      )}
      {[0, 1, 2, 3, 4].map((i) => (
        <g key={i}>
          <text x={pad + i * cell + 18} y={10 + cell * 5 + 12} fontSize={9} textAnchor="middle" fill="#5c655f">P{i}</text>
          <text x={pad - 8} y={10 + i * cell + 22} fontSize={9} textAnchor="end" fill="#5c655f">A{i}</text>
        </g>
      ))}
    </svg>
  );
}

export default function ModelsCost({ assets }: Props) {
  const rep = assets.reports as Record<string, any> | null;
  const ad = rep?.adoption;
  const ph = rep?.photo;
  const ft = rep?.finetune;
  const tw = rep?.twin;
  const ox = rep?.onnx;

  const shapTop = Object.entries((ad?.shap_mean_abs ?? ad?.feature_importance_gain ?? {}) as Record<string, number>).slice(0, 8);
  const maxShap = Math.max(0.001, ...shapTop.map(([, v]) => v));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="card">
        <h2>Operating Cost &amp; Unit Economics (per 1,000 Active Users / Month)</h2>
        <p className="sub">
          Built for the <strong>Budget Deployment Award</strong>: shelters and grassroots rescuers pay $0 for AI inference.
        </p>
        <table className="breakdown">
          <thead>
            <tr>
              <th>Component</th>
              <th>PawFund (Client-Side)</th>
              <th>Typical Cloud AI Stack</th>
              <th className="num">PawFund $/mo</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Static app &amp; model hosting</td>
              <td>GitHub Pages / Cloudflare Pages</td>
              <td>Managed container + CDN</td>
              <td className="num">$0.00</td>
            </tr>
            <tr>
              <td>Vision inference ({ox?.size_mb ? `${ox.size_mb} MB` : "~20 MB"} ONNX)</td>
              <td>Runs on user's CPU/GPU (WASM)</td>
              <td>Cloud GPU / Vision LLM API</td>
              <td className="num">$0.00</td>
            </tr>
            <tr>
              <td>Adoption, text &amp; fraud scoring</td>
              <td>Compact JSON LightGBM in JS</td>
              <td>Serverless Python API</td>
              <td className="num">$0.00</td>
            </tr>
            <tr className="total">
              <td>Total infra + inference / 1k users</td>
              <td>Zero marginal AI cost</td>
              <td>~$18 – $85+ / month</td>
              <td className="num">$0.00</td>
            </tr>
          </tbody>
        </table>
        <div className="kpi-row" style={{ marginTop: 14 }}>
          <div className="kpi">
            <div className="label">Est. Conversion (conservative)</div>
            <div className="value">2.5%</div>
            <div className="hint">25 sponsors / 1,000 visitors</div>
          </div>
          <div className="kpi">
            <div className="label">Est. Gross Raised / 1k users</div>
            <div className="value">~$275</div>
            <div className="hint">Avg RM 50 (~$11) per sponsor</div>
          </div>
          <div className="kpi">
            <div className="label">Net Infra Margin</div>
            <div className="value">~97%</div>
            <div className="hint">Only payment gateway fee (~2.9%)</div>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>Adoption-Speed Ablation (5-Fold GroupKFold by RescuerID)</h2>
          <p className="sub">Each row adds a modality on identical rescuer-grouped splits. Selected: <strong>{ad?.selected_stage ?? "lightgbm"}</strong>.</p>
          <table className="breakdown">
            <thead>
              <tr>
                <th>Stage / Baseline</th>
                <th className="num">QWK (thr)</th>
                <th className="num">Log-loss</th>
                <th className="num">MAE (d)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Prior baseline</td>
                <td className="num">{ad?.baseline_prior?.qwk_argmax?.toFixed(4) ?? "0.0000"}</td>
                <td className="num">{ad?.baseline_prior?.logloss?.toFixed(4) ?? "—"}</td>
                <td className="num">{ad?.baseline_prior?.mae_days ?? "—"}</td>
              </tr>
              <tr>
                <td>Logistic regression</td>
                <td className="num">{ad?.baseline_logreg?.qwk_argmax?.toFixed(4) ?? "0.2309"}</td>
                <td className="num">{ad?.baseline_logreg?.logloss?.toFixed(4) ?? "—"}</td>
                <td className="num">{ad?.baseline_logreg?.mae_days ?? "—"}</td>
              </tr>
              {(ad?.ablation ?? []).map((a: any) => (
                <tr key={a.stage} className={a.stage === ad?.selected_stage ? "total" : ""}>
                  <td>LightGBM ({a.stage}, {a.n_features}f)</td>
                  <td className="num">{a.qwk_thresholded.toFixed(4)}</td>
                  <td className="num">{a.logloss.toFixed(4)}</td>
                  <td className="num">{a.mae_days}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="card">
          <h2>Photo Quality Models (Pawpularity, Mean Baseline: {ph?.baseline_mean_rmse?.toFixed(2) ?? "20.59"})</h2>
          <p className="sub">
            Deployed ONNX: <strong>{ox?.backbone ?? ph?.selected_backbone ?? "efficientnet_b0"}</strong> ({ox?.size_mb ?? 20.15} MB).
          </p>
          <table className="breakdown">
            <thead>
              <tr>
                <th>Backbone / Method</th>
                <th className="num">RMSE</th>
                <th className="num">Spearman</th>
                <th className="num">Flag AUC</th>
              </tr>
            </thead>
            <tbody>
              {(ph?.backbones ?? []).map((b: any) => (
                <tr key={b.backbone}>
                  <td>{b.backbone} (frozen)</td>
                  <td className="num">{b.paw_rmse.toFixed(3)}</td>
                  <td className="num">{b.paw_spearman.toFixed(3)}</td>
                  <td className="num">{b.mean_flag_auc.toFixed(3)}</td>
                </tr>
              ))}
              {ft && (
                <tr className={ft.promoted_to_prod ? "total" : ""}>
                  <td>efficientnet_b0 (fine-tuned, F0)</td>
                  <td className="num">{ft.finetuned_fold0_rmse.toFixed(3)}</td>
                  <td className="num">{ft.history?.slice(-1)?.[0]?.val_spearman?.toFixed(3) ?? "—"}</td>
                  <td className="num">{ft.mean_flag_auc_fold0?.toFixed(3) ?? "—"}</td>
                </tr>
              )}
            </tbody>
          </table>
          {ft && (
            <div className="tip ok" style={{ marginTop: 10 }}>
              <strong>Fine-Tuning Gain (same Fold-0 val split)</strong>
              RMSE improved from <strong>{ft.frozen_fold0_rmse.toFixed(4)}</strong> (frozen) → <strong>{ft.finetuned_fold0_rmse.toFixed(4)}</strong> ({ft.rmse_gain >= 0 ? `−${ft.rmse_gain.toFixed(4)}` : `+${(-ft.rmse_gain).toFixed(4)}`}) in {ft.elapsed_sec}s on RTX 4060.
              {ft.onnx_int8_mb && ` Dynamic INT8 checked at ${ft.onnx_int8_mb} MB.`}
            </div>
          )}
        </div>
      </div>

      {/* SVG VISUALIZATIONS */}
      <div className="grid-2">
        <div className="card">
          <h2>Expected Days-in-Care Calibration (Deciles)</h2>
          <p className="sub">Mean predicted vs representative actual days on 5-fold OOF predictions.</p>
          <CalibrationSvg pts={ad?.days_calibration ?? []} />
        </div>
        <div className="card">
          <h2>OOF Confusion Matrix (AdoptionSpeed 0–4)</h2>
          <p className="sub">Notice class 0 (same day, 2.7% of data) is rare; thresholding boosts QWK.</p>
          <ConfusionSvg cm={ad?.confusion_matrix ?? []} />
        </div>
      </div>

      {shapTop.length > 0 && (
        <div className="card">
          <h2>Top Global Drivers ({ad?.shap_mean_abs ? "Mean |SHAP|" : "Gain Share"})</h2>
          <div className="bars">
            {shapTop.map(([k, v]) => (
              <div className="bar-row" style={{ gridTemplateColumns: "130px 1fr 56px" }} key={k}>
                <span>{k}</span>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: `${Math.round((v / maxShap) * 100)}%` }} />
                </div>
                <span style={{ textAlign: "right", fontVariantNumeric: "tabular-nums" }}>{v.toFixed(3)}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {tw && (
        <div className="card">
          <h2>Shelter Twin Visual Retrieval Validation (PCA-{tw.pca_dim} Cosine Search)</h2>
          <p className="sub">
            Evaluated on {tw.n_query_val} disjoint query pets against a {tw.n_gallery_val}-pet gallery using the exact same deployed <code>efficientnet_b0</code> ONNX embeddings (zero extra model download).
          </p>
          <div className="kpi-row">
            <div className="kpi">
              <div className="label">Same-Species Precision@1</div>
              <div className="value">{(tw.same_species_p1 * 100).toFixed(1)}%</div>
              <div className="hint">vs {(tw.same_species_random * 100).toFixed(1)}% random</div>
            </div>
            <div className="kpi">
              <div className="label">Specific-Breed Recall@5</div>
              <div className="value">{(tw.specific_breed_r5 * 100).toFixed(1)}%</div>
              <div className="hint">{(tw.specific_breed_r5 / Math.max(0.001, tw.specific_breed_r5_random)).toFixed(1)}× random ({(tw.specific_breed_r5_random * 100).toFixed(1)}%)</div>
            </div>
            <div className="kpi">
              <div className="label">Client Index Footprint</div>
              <div className="value">{tw.n_index_pets} pets</div>
              <div className="hint">{tw.index_size_kb} KB lazy JSON</div>
            </div>
          </div>
        </div>
      )}

      <div className="card">
        <h2>Ethics, Data &amp; Open-Source License</h2>
        <p className="sub" style={{ marginBottom: 0 }}>
          Built strictly on the provided Kaggle starter datasets (zero scraping of live PetFinder.my pages). All donation flows in this demo are simulated. Source code is released under the MIT license for PetFinder.my, shelters, and rescuers worldwide.
        </p>
      </div>
    </div>
  );
}
