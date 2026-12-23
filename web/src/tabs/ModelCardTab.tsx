import metrics from "../data/metrics_summary.json";
import { pct } from "../lib/format";

const base = import.meta.env.BASE_URL || "./";

export default function ModelCardTab() {
  const lw = metrics.long_wait_model;
  const leak = lw.leakage_diagnostic;
  const g = lw.lightgbm_grouped;
  const cal = lw.calibration;
  const fg = metrics.fraud_guard.models;
  const paw = metrics.pawpularity_coach;
  const al = metrics.allocation_backtest.policies;
  const ci = (m: { estimate: number; ci_low: number; ci_high: number }, d = 4) => m.estimate.toFixed(d) + " [" + m.ci_low.toFixed(d) + ", " + m.ci_high.toFixed(d) + "]";

  return (
    <div className="space-y-6">
      <section className="card p-5">
        <h2 className="font-display text-2xl text-forest">Model Card & Validation</h2>
        <p className="text-sm text-muted mt-1">Every number below comes from <code>metrics_summary.json</code>, produced by <code>python -m ml.pipeline</code> and reproduced end-to-end in the public Kaggle notebook. Seed {metrics.seed}. Data: {metrics.data.adoption_train_rows.toLocaleString()} adoption listings from {metrics.data.unique_rescuers.toLocaleString()} rescuers and {metrics.data.pawpularity_train_rows.toLocaleString()} Pawpularity photos — official starter datasets only; nothing was scraped from PetFinder.my.</p>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 mt-4">
          <Kpi label="Long-wait ROC AUC (grouped CV)" value={g.roc_auc.estimate.toFixed(4)} sub={"95% CI " + g.roc_auc.ci_low.toFixed(3) + "–" + g.roc_auc.ci_high.toFixed(3)} />
          <Kpi label="Platt calibration ECE" value={cal.platt.ece_quantile10.toFixed(4)} sub={"uncalibrated " + cal.uncalibrated.ece_quantile10.toFixed(4)} />
          <Kpi label="Fraud guard bot recall" value={pct(fg.lightgbm_small.bot_recall_at_fpr_below_1pct, 2)} sub={"at genuine FPR " + pct(fg.lightgbm_small.achieved_genuine_fpr, 2)} />
          <Kpi label="Allocation lift vs random" value={al.C_fair_capped_risk_weighted.lift_over_random.toFixed(2) + "×"} sub={pct(al.C_fair_capped_risk_weighted.share_of_pool_to_long_wait_pets, 2) + " of pool to long-wait pets"} />
        </div>
      </section>

      <section className="card p-5">
        <h3 className="font-display text-xl text-forest">1 · Long-wait risk model (P(AdoptionSpeed = 4))</h3>
        <p className="text-sm text-muted mt-1">{lw.n_features} features computable from a listing form; validation: {lw.cv}; 95% CIs from 1,000 bootstrap resamples of rescuers.</p>
        <div className="grid gap-4 lg:grid-cols-2 mt-3">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-xs text-muted text-left"><tr><th className="py-1">Model</th><th>ROC AUC</th><th>PR AUC</th><th>Brier</th><th>ECE (10 quantile bins)</th></tr></thead>
              <tbody>
                <tr className="border-t border-sand/60"><td className="py-1.5">Logistic regression (grouped)</td><td>{ci(lw.logistic_regression_grouped.roc_auc)}</td><td>{ci(lw.logistic_regression_grouped.pr_auc)}</td><td>{ci(lw.logistic_regression_grouped.brier)}</td><td>{lw.logistic_regression_grouped.ece_quantile10.estimate.toFixed(4)}</td></tr>
                <tr className="border-t border-sand/60"><td className="py-1.5">LightGBM (grouped)</td><td>{ci(g.roc_auc)}</td><td>{ci(g.pr_auc)}</td><td>{ci(g.brier)}</td><td>{g.ece_quantile10.estimate.toFixed(4)}</td></tr>
                <tr className="border-t border-sand/60"><td className="py-1.5">LightGBM + Platt (cross-fitted)</td><td>{ci(lw.lightgbm_grouped_calibrated.roc_auc)}</td><td>{ci(lw.lightgbm_grouped_calibrated.pr_auc)}</td><td>{ci(lw.lightgbm_grouped_calibrated.brier)}</td><td>{lw.lightgbm_grouped_calibrated.ece_quantile10.estimate.toFixed(4)}</td></tr>
              </tbody>
            </table>
            <div className="mt-3 rounded-xl bg-cream p-3 text-sm">
              <b>Leakage audit:</b> a naive stratified K-fold gives ROC AUC {leak.naive_stratified_kfold_lgbm.roc_auc.toFixed(4)}, but {pct(leak.naive_stratified_kfold_lgbm.share_of_val_rows_with_rescuer_in_train, 1)} of its validation rows have their rescuer in training. Grouping by RescuerID gives {leak.grouped_kfold_rescuer_lgbm.roc_auc.toFixed(4)} — an inflation of <b>+{leak.auc_inflation_from_naive_split.toFixed(4)}</b>. We report the grouped numbers.
            </div>
            <div className="mt-3 rounded-xl bg-cream p-3 text-sm">
              <b>Calibration:</b> Platt ECE {cal.platt.ece_quantile10.toFixed(4)} vs isotonic {cal.isotonic.ece_quantile10.toFixed(4)} vs uncalibrated {cal.uncalibrated.ece_quantile10.toFixed(4)}; chosen: {cal.chosen_method}. Brier: uncalibrated {cal.uncalibrated.brier.toFixed(4)}, Platt {cal.platt.brier.toFixed(4)}. Final exported model: {lw.final_model.n_trees} trees.
            </div>
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <img src={base + "figures/calibration_curve.png"} alt="Calibration curve" className="rounded-xl border border-sand w-full" loading="lazy" />
            <img src={base + "figures/leakage_comparison.png"} alt="Leakage comparison" className="rounded-xl border border-sand w-full" loading="lazy" />
          </div>
        </div>
        <details className="mt-4">
          <summary className="cursor-pointer font-semibold text-forest text-sm">Subgroup performance (calibrated OOF predictions)</summary>
          <div className="grid gap-4 md:grid-cols-2 mt-3">
            <SubTable title="Species" rows={lw.subgroups.Type} />
            <SubTable title="Age" rows={lw.subgroups.AgeBucket} />
            <SubTable title="Fee tier" rows={lw.subgroups.FeeTier} />
            <SubTable title="State" rows={lw.subgroups.State} />
          </div>
          <p className="text-xs text-muted mt-2">Small states (e.g. Melaka n=137, Sarawak n=13) show larger calibration gaps; predictions there should be treated as indicative and monitored after launch.</p>
        </details>
        <details className="mt-2">
          <summary className="cursor-pointer font-semibold text-forest text-sm">Top features by gain</summary>
          <div className="mt-2 space-y-1">
            {lw.final_model.top_features_by_gain.map((f) => (
              <div key={f.feature} className="flex items-center gap-2 text-xs"><span className="w-40 text-muted">{f.feature}</span><div className="flex-1 h-3 bg-cream-2 rounded"><div className="h-3 bg-terra rounded" style={{ width: (f.gain_share / lw.final_model.top_features_by_gain[0].gain_share) * 100 + "%" }} /></div><span className="w-12 text-right">{pct(f.gain_share)}</span></div>
            ))}
          </div>
        </details>
      </section>

      <section className="card p-5">
        <h3 className="font-display text-xl text-forest">2 · Fraud guard for sponsor-matched check-ins</h3>
        <p className="text-sm text-muted mt-1">{metrics.fraud_guard.simulation.label}: {metrics.fraud_guard.simulation.n_events.toLocaleString()} events, {metrics.fraud_guard.simulation.n_accounts.toLocaleString()} accounts, {metrics.fraud_guard.simulation.days} days. {metrics.fraud_guard.split.rule}.</p>
        <div className="grid gap-4 lg:grid-cols-2 mt-3">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-xs text-muted text-left"><tr><th className="py-1">Metric (held-out)</th><th>Logistic</th><th>Small GBDT (deployed)</th></tr></thead>
              <tbody>
                <tr className="border-t border-sand/60"><td className="py-1.5">ROC AUC</td><td>{fg.logistic.roc_auc.toFixed(4)}</td><td>{fg.lightgbm_small.roc_auc.toFixed(4)}</td></tr>
                <tr className="border-t border-sand/60"><td className="py-1.5">PR AUC</td><td>{fg.logistic.pr_auc.toFixed(4)}</td><td>{fg.lightgbm_small.pr_auc.toFixed(4)}</td></tr>
                <tr className="border-t border-sand/60"><td className="py-1.5">Bot recall @ &lt;1% FPR</td><td>{pct(fg.logistic.bot_recall_at_fpr_below_1pct, 2)}</td><td><b>{pct(fg.lightgbm_small.bot_recall_at_fpr_below_1pct, 2)}</b></td></tr>
                <tr className="border-t border-sand/60"><td className="py-1.5">Achieved genuine FPR</td><td>{pct(fg.logistic.achieved_genuine_fpr, 2)}</td><td>{pct(fg.lightgbm_small.achieved_genuine_fpr, 2)}</td></tr>
                {Object.entries(fg.lightgbm_small.per_pattern_recall).map(([k, v]) => (
                  <tr key={k} className="border-t border-sand/60"><td className="py-1.5">Recall · {k.replace(/_/g, " ")} (n={v.n.toLocaleString()})</td><td>{pct(fg.logistic.per_pattern_recall[k as keyof typeof fg.logistic.per_pattern_recall].recall_at_threshold, 2)}</td><td>{pct(v.recall_at_threshold, 2)}</td></tr>
                ))}
              </tbody>
            </table>
            <p className="text-xs text-muted mt-2">Thresholds must be re-validated on real check-in logs before production use. In the web app, the duplicate signal is a real 64-bit dHash of the uploaded photo compared with earlier check-ins stored in localStorage.</p>
          </div>
          <img src={base + "figures/antifraud_roc_fpr.png"} alt="Anti-fraud ROC" className="rounded-xl border border-sand w-full self-start" loading="lazy" />
        </div>
      </section>

      <section className="card p-5">
        <h3 className="font-display text-xl text-forest">3 · Rescue-pool allocation backtest (pool RM {metrics.allocation_backtest.pool_rm.toLocaleString()})</h3>
        <div className="grid gap-4 lg:grid-cols-2 mt-3">
          <table className="w-full text-sm">
            <thead className="text-xs text-muted text-left"><tr><th className="py-1">Policy</th><th>Share to long-wait pets</th><th>RM</th><th>Lift</th><th>Max rescuer share</th></tr></thead>
            <tbody>
              {([["A · Random", al.A_uniform_random], ["B · Greedy top-risk", al.B_topk_risk_greedy], ["C · Fairness-capped risk-weighted", al.C_fair_capped_risk_weighted]] as const).map(([n, p]) => (
                <tr key={n} className="border-t border-sand/60"><td className="py-1.5">{n}</td><td>{pct(p.share_of_pool_to_long_wait_pets, 2)}</td><td>{p.rm_to_long_wait_pets.toLocaleString("en-US", { maximumFractionDigits: 0 })}</td><td>{p.lift_over_random.toFixed(2)}×</td><td>{pct(p.max_rescuer_share, 2)}</td></tr>
              ))}
            </tbody>
          </table>
          <img src={base + "figures/allocation_policy_backtest.png"} alt="Allocation backtest" className="rounded-xl border border-sand w-full" loading="lazy" />
        </div>
      </section>

      <section className="card p-5">
        <h3 className="font-display text-xl text-forest">4 · Photo Coach — honest negative result</h3>
        <div className="grid gap-4 lg:grid-cols-2 mt-3">
          <div className="text-sm space-y-2">
            <p>The 12 Pawpularity metadata attributes carry almost no predictive signal ({paw.n_rows.toLocaleString()} photos, 5-fold CV):</p>
            <table className="w-full text-sm">
              <thead className="text-xs text-muted text-left"><tr><th>Model</th><th>RMSE</th><th>R²</th></tr></thead>
              <tbody>
                <tr className="border-t border-sand/60"><td className="py-1">Ridge</td><td>{paw.cv_5fold.ridge.rmse.toFixed(3)}</td><td>{paw.cv_5fold.ridge.r2.toFixed(5)}</td></tr>
                <tr className="border-t border-sand/60"><td className="py-1">LightGBM</td><td>{paw.cv_5fold.lightgbm.rmse.toFixed(3)}</td><td>{paw.cv_5fold.lightgbm.r2.toFixed(5)}</td></tr>
                <tr className="border-t border-sand/60"><td className="py-1">Mean baseline</td><td>{paw.cv_5fold.mean_baseline.rmse.toFixed(3)}</td><td>{paw.cv_5fold.mean_baseline.r2.toFixed(5)}</td></tr>
              </tbody>
            </table>
            <p>So the coach does <b>not</b> promise popularity gains from attributes. It relies on directly measured technical quality (sharpness, exposure, framing) and presents attribute effects only as gentle observational suggestions.</p>
          </div>
          <img src={base + "figures/pawpularity_attribute_effects.png"} alt="Pawpularity attribute effects" className="rounded-xl border border-sand w-full" loading="lazy" />
        </div>
      </section>

      <section className="card p-5">
        <h3 className="font-display text-xl text-forest">5 · In-browser parity, licensing & responsible use</h3>
        <ul className="text-sm list-disc pl-5 mt-2 space-y-1">
          <li>Exported JSON evaluators match LightGBM within {metrics.export_parity_tests.tolerance} ({metrics.export_parity_tests.n_long_wait_vectors} vectors; max JS diff {metrics.export_parity_tests.long_wait_js_vs_lightgbm_calibrated_max_abs_diff.toExponential(2)}). The web feature builder is checked by <code>node tests/test_web_ml_parity.mjs</code>.</li>
          <li>Model sizes: long-wait {metrics.exported_model_sizes_bytes["long_wait_model.json"].toLocaleString()} B · fraud-guard GBDT {metrics.exported_model_sizes_bytes["fraud_guard_gbdt.json"].toLocaleString()} B · Pawpularity coach {metrics.exported_model_sizes_bytes["pawpularity_coach.json"].toLocaleString()} B.</li>
          <li>Intended use: prioritising support for shelter listings and deterring check-in abuse. Not for decisions about individual animals' welfare or for penalising users without human review; flagged check-ins go to review, not bans.</li>
          <li>Privacy: photos are analysed on-device; only a 64-bit perceptual hash and check-in metadata are stored locally.</li>
          <li>Licenses: code under the <b>MIT License</b>; documentation and writeup under <b>CC BY 4.0</b>. Starter datasets remain subject to the competition rules and are not redistributed.</li>
        </ul>
      </section>
    </div>
  );
}

function Kpi({ label, value, sub }: { label: string; value: string; sub: string }) {
  return <div className="rounded-xl p-4 border bg-cream border-sand"><div className="text-xs text-muted font-semibold">{label}</div><div className="text-2xl font-bold mt-1 text-forest">{value}</div><div className="text-[11px] text-muted mt-1">{sub}</div></div>;
}

function SubTable({ title, rows }: { title: string; rows: { group: string; n: number; prevalence: number; mean_pred_calibrated: number; roc_auc?: number; ece_calibrated?: number }[] }) {
  return (
    <div>
      <div className="text-sm font-semibold mb-1">{title}</div>
      <table className="w-full text-xs">
        <thead className="text-muted text-left"><tr><th>Group</th><th>n</th><th>Actual rate</th><th>Mean pred.</th><th>ROC AUC</th><th>ECE</th></tr></thead>
        <tbody>{rows.map((r) => <tr key={r.group} className="border-t border-sand/60"><td className="py-1">{r.group}</td><td>{r.n.toLocaleString()}</td><td>{pct(r.prevalence)}</td><td>{pct(r.mean_pred_calibrated)}</td><td>{r.roc_auc !== undefined ? r.roc_auc.toFixed(3) : "—"}</td><td>{r.ece_calibrated !== undefined ? r.ece_calibrated.toFixed(3) : "—"}</td></tr>)}</tbody>
      </table>
    </div>
  );
}
