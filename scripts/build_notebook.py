"""Builds notebooks/petfinder_modeling_and_simulation.ipynb (unexecuted)."""
import nbformat as nbf
from pathlib import Path

BT = chr(96)
ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md = lambda s: nbf.v4.new_markdown_cell(s.replace("@", BT))
code = nbf.v4.new_code_cell
cells = []

cells.append(md("""# PawHearth — modeling, validation and simulation
**Kaggle: PetFinder.my - AI Fur Good**

PawHearth turns *verified daily pet-care check-ins* into *simulated brand-sponsor matching*, then allocates the matched rescue pool with a calibrated long-wait risk model under a per-rescuer fairness cap. Low-cost premium features (pet-care yearbook, memorial/share cards, photo coach) add a second revenue stream.

This notebook reproduces every number in @metrics_summary.json@:

1. **Long-wait rescue risk** — P(AdoptionSpeed = 4, not adopted after 100 days), @GroupKFold(5)@ by @RescuerID@, leakage diagnostic vs naive @StratifiedKFold@, calibration, subgroup analysis, compact JSON export.
2. **Photo-quality / Pawpularity coach** — 12 interpretable photo attributes to Pawpularity, marginal lift per attribute.
3. **Anti-bot / anti-fraud guard** — SYNTHETIC check-in logs, temporal + user-grouped hold-out, bot recall at < 1% genuine false-positive rate.
4. **Rescue-pool allocation backtest** (RM 50,000) and **fundraising unit economics** (3 scenarios).
5. **Browser parity tests** for the exported JSON models (Python and Node.js evaluators vs LightGBM).

**Data rules.** Only the official starter datasets (@petfinder-adoption-prediction@, @petfinder-pawpularity-score@) are used. Nothing is scraped from PetFinder.my. All check-in / fraud logs are synthetic and labelled as such.
"""))

cells.append(code("""import os, sys, json, platform
from pathlib import Path

# Locate the repository root (works locally and on Kaggle if the repo is attached as a dataset)
def find_root():
    for c in [Path.cwd(), Path.cwd().parent, Path("/kaggle/working/petfinder-fur-good")]:
        if (c / "ml" / "pipeline.py").exists():
            return c
    if Path("/kaggle/input").exists():
        for hit in Path("/kaggle/input").rglob("ml/pipeline.py"):
            return hit.parents[1]
    raise FileNotFoundError("repository root with ml/pipeline.py not found")

ROOT = find_root()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# Data paths: Kaggle competition inputs are auto-detected by ml.common; otherwise local data/ is used.
from ml.common import adoption_dir, pawpularity_dir
print("repo:", ROOT)
print("adoption data:", adoption_dir())
print("pawpularity data:", pawpularity_dir())
import numpy, pandas, sklearn, lightgbm
print("python", platform.python_version(), "| numpy", numpy.__version__, "| pandas", pandas.__version__,
      "| scikit-learn", sklearn.__version__, "| lightgbm", lightgbm.__version__)"""))

cells.append(md("""## 0. Data check
On Kaggle, attach *PetFinder.my Adoption Prediction* and *PetFinder.my Pawpularity Contest* (the starter datasets listed on the competition Data page). Locally, place them in @data/adoption/@ and @data/pawpularity/@ (see @data/SOURCES.md@)."""))

cells.append(code("""import pandas as pd
from ml.pipeline import load_data
train, paw, states, breeds, colors, data_info = load_data()
print(json.dumps(data_info, indent=1))
assert data_info["adoption_train_rows"] == 14993, "unexpected adoption train size"
assert data_info["pawpularity_train_rows"] == 9912, "unexpected pawpularity train size"
display(train.head(3))
display(paw.head(3))"""))

cells.append(md("""## 1–5. Run the full pipeline
The pipeline trains every model, computes every metric (1,000-resample bootstrap CIs grouped by rescuer), exports the browser JSON models, runs the parity tests, builds the demo catalog and saves all figures."""))

cells.append(code("""from ml.pipeline import main
summary = main(log=print)"""))

cells.append(md("""## 1. Long-wait rescue risk model
Target: @AdoptionSpeed == 4@. Features are restricted to what a browser form can collect for a new listing (tabular fields + description length / lexicon sentiment / completeness). Early stopping uses a grouped inner split of each training fold, so validation folds are never touched."""))

cells.append(code("""lw = summary["long_wait_model"]
ld = lw["leakage_diagnostic"]
rows = []
for name, blk in [("Logistic regression (grouped)", lw["logistic_regression_grouped"]),
                  ("LightGBM (grouped)", lw["lightgbm_grouped"]),
                  ("LightGBM (grouped, calibrated)", lw["lightgbm_grouped_calibrated"])]:
    rows.append({"model": name, **{k: f"{v['estimate']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}]" for k, v in blk.items()}})
display(pd.DataFrame(rows).set_index("model"))

leak = pd.DataFrame({
    "ROC-AUC": [ld["naive_stratified_kfold_lgbm"]["roc_auc"], ld["grouped_kfold_rescuer_lgbm"]["roc_auc"]],
    "PR-AUC": [ld["naive_stratified_kfold_lgbm"]["pr_auc"], ld["grouped_kfold_rescuer_lgbm"]["pr_auc"]],
    "Brier": [ld["naive_stratified_kfold_lgbm"]["brier"], ld["grouped_kfold_rescuer_lgbm"]["brier"]],
    "val rows whose rescuer is in train": [ld["naive_stratified_kfold_lgbm"]["share_of_val_rows_with_rescuer_in_train"], 0.0],
}, index=["Naive StratifiedKFold", "GroupKFold(RescuerID)"])
display(leak.round(4))
print(f"Naive splitting inflates ROC-AUC by {ld['auc_inflation_from_naive_split']:+.4f}.")"""))

cells.append(code("""from IPython.display import Image, display
display(Image(str(ROOT / "docs/figures/leakage_comparison.png")))"""))

cells.append(md("""### Calibration
Calibrated out-of-fold predictions are cross-fitted: each fold is calibrated by a calibrator fitted on the other folds' out-of-fold predictions. Platt and isotonic are compared; the lower-Brier method is exported."""))
cells.append(code("""display(pd.DataFrame(lw["calibration"]).T)
display(Image(str(ROOT / "docs/figures/calibration_curve.png")))"""))

cells.append(md("""### Subgroup error and calibration analysis"""))
cells.append(code("""for grp, rows in lw["subgroups"].items():
    print(f"--- {grp} ---")
    display(pd.DataFrame(rows).round(4))"""))

cells.append(code("""print("Final model trees:", lw["final_model"]["n_trees"])
display(pd.DataFrame(lw["final_model"]["top_features_by_gain"]).round(4))"""))

cells.append(md("""## 2. Photo-quality / Pawpularity coach"""))
cells.append(code("""pc = summary["pawpularity_coach"]
display(pd.DataFrame(pc["cv_5fold"]).T.round(4))
display(pd.DataFrame(pc["attribute_effects"]).round(3))
print(json.dumps(pc["example_coach_output"], indent=1))
display(Image(str(ROOT / "docs/figures/pawpularity_attribute_effects.png")))"""))

cells.append(md("""## 3. Anti-bot / anti-fraud sponsor-matching guard
> **SYNTHETIC data.** Check-in logs are generated by @ml/fraud_guard.py@ with a fixed seed: genuine owners vs four abuse patterns (burst scripting, recycled / near-duplicate photos, machine-regular cadence, multi-account bursts)."""))
cells.append(code("""fg = summary["fraud_guard"]
print(json.dumps(fg["simulation"], indent=1))
print(json.dumps(fg["split"], indent=1))
rows = []
for name, m in fg["models"].items():
    rows.append({"model": name, "ROC-AUC": m["roc_auc"], "PR-AUC": m["pr_auc"],
                 "bot recall @ <1% FPR": m["bot_recall_at_fpr_below_1pct"], "achieved FPR": m["achieved_genuine_fpr"],
                 **{f"recall {p}": v["recall_at_threshold"] for p, v in m["per_pattern_recall"].items()}})
display(pd.DataFrame(rows).set_index("model").round(4))
display(Image(str(ROOT / "docs/figures/antifraud_roc_fpr.png")))"""))

cells.append(md("""## 4. Rescue-pool allocation backtest and unit economics
Pool: RM 50,000 simulated monthly pool, split over the 20% of listings each policy funds, scored with out-of-fold calibrated risks.
- **A** uniform / random
- **B** naive top-K risk greedy (equal split, no rescuer cap)
- **C** fairness-capped risk-weighted (calibrated risk × urgency boost, each rescuer ≤ 15% of the pool)"""))
cells.append(code("""ab = summary["allocation_backtest"]
display(pd.DataFrame(ab["policies"]).T.round(4))
display(Image(str(ROOT / "docs/figures/allocation_policy_backtest.png")))"""))
cells.append(code("""ue = summary["unit_economics"]
print(ue["basis"], "| RM per USD assumption:", ue["rm_per_usd_assumption"])
display(pd.DataFrame(ue["scenarios"]).T.drop(columns=["assumptions"]).round(4))
display(pd.DataFrame({k: v["assumptions"] for k, v in ue["scenarios"].items()}).T)
display(Image(str(ROOT / "docs/figures/unit_economics_sensitivity.png")))"""))

cells.append(md("""## 5. Exported browser models and parity tests"""))
cells.append(code("""for k, v in summary["exported_model_sizes_bytes"].items():
    print(f"{k:28s} {v/1024:8.1f} KB")
print(json.dumps(summary["export_parity_tests"], indent=1))
assert summary["export_parity_tests"]["passed"], "parity test failed"
print("demo catalog pets:", summary["demo_catalog_count"])"""))

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = ROOT / "notebooks" / "petfinder_modeling_and_simulation.ipynb"
nbf.write(nb, out)
print("wrote", out)
