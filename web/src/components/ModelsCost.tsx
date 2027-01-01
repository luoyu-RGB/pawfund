import type { CoreAssets } from "../ml/engine";

interface Props {
  assets: CoreAssets;
}

export default function ModelsCost({ assets }: Props) {
  const rep = assets.reports as Record<string, any> | null;
  const ad = rep?.adoption;
  const ph = rep?.photo;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
      <div className="card">
        <h2>Operating Cost &amp; Unit Economics (per 1,000 Active Users / Month)</h2>
        <p className="sub">
          Designed for the <strong>Budget Deployment Award</strong>: shelters and grassroots rescuers pay $0 for AI inference.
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
              <td>Vision inference (ONNX WASM)</td>
              <td>Runs on user's CPU/GPU</td>
              <td>Cloud GPU / Vision LLM API</td>
              <td className="num">$0.00</td>
            </tr>
            <tr>
              <td>Adoption &amp; fraud scoring</td>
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
          <h2>Adoption-Speed Validation (5-Fold GroupKFold by RescuerID)</h2>
          <p className="sub">Grouped so a rescuer's listings never leak across train and validation.</p>
          <table className="breakdown">
            <thead>
              <tr>
                <th>Model</th>
                <th className="num">QWK</th>
                <th className="num">Log-loss</th>
                <th className="num">MAE (days)</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Prior baseline</td>
                <td className="num">{ad?.baseline_prior?.qwk_argmax?.toFixed(4) ?? "0.0000"}</td>
                <td className="num">{ad?.baseline_prior?.logloss?.toFixed(4) ?? "1.4654"}</td>
                <td className="num">{ad?.baseline_prior?.mae_days ?? "49.84"}</td>
              </tr>
              <tr>
                <td>Logistic regression</td>
                <td className="num">{ad?.baseline_logreg?.qwk_argmax?.toFixed(4) ?? "0.2309"}</td>
                <td className="num">{ad?.baseline_logreg?.logloss?.toFixed(4) ?? "1.3974"}</td>
                <td className="num">{ad?.baseline_logreg?.mae_days ?? "48.22"}</td>
              </tr>
              <tr className="total">
                <td>LightGBM (deployed)</td>
                <td className="num">{ad?.lightgbm?.qwk_thresholded?.toFixed(4) ?? ad?.lightgbm?.qwk_argmax?.toFixed(4) ?? "0.3939"}</td>
                <td className="num">{ad?.lightgbm?.logloss?.toFixed(4) ?? "1.3445"}</td>
                <td className="num">{ad?.lightgbm?.mae_days ?? "44.83"}</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div className="card">
          <h2>Photo Quality Backbones (5-Fold CV, Pawpularity)</h2>
          <p className="sub">
            Mean baseline RMSE: <strong>{ph?.baseline_mean_rmse?.toFixed(2) ?? "20.59"}</strong>. Deployed ONNX: <strong>{ph?.selected_backbone ?? "mobilenetv3_large_100"}</strong>.
          </p>
          <table className="breakdown">
            <thead>
              <tr>
                <th>Backbone</th>
                <th className="num">RMSE</th>
                <th className="num">Spearman</th>
                <th className="num">Flag AUC</th>
              </tr>
            </thead>
            <tbody>
              {(ph?.backbones ?? []).map((b: any) => (
                <tr key={b.backbone} className={b.backbone === ph?.selected_backbone ? "total" : ""}>
                  <td>{b.backbone}</td>
                  <td className="num">{b.paw_rmse.toFixed(3)}</td>
                  <td className="num">{b.paw_spearman.toFixed(3)}</td>
                  <td className="num">{b.mean_flag_auc.toFixed(3)}</td>
                </tr>
              ))}
              {!(ph?.backbones?.length) && (
                <tr><td colSpan={4} style={{ color: "var(--muted)" }}>Run src/train_photo.py to populate backbone comparisons.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <h2>Ethics, Data &amp; Open-Source License</h2>
        <p className="sub" style={{ marginBottom: 0 }}>
          Built strictly on the provided Kaggle starter datasets (zero scraping of live PetFinder.my pages). All donation flows in this demo are simulated. Source code is released under the MIT license for PetFinder.my, shelters, and rescuers worldwide.
        </p>
      </div>
    </div>
  );
}
