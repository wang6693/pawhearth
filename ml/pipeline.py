"""End-to-end PawHearth pipeline. Run: python -m ml.pipeline"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, brier_score_loss, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold

from . import allocation as alloc
from . import fraud_guard as fg
from . import pawpularity as pw
from .common import ROOT, SEED, adoption_dir, expected_calibration_error, pawpularity_dir, reliability_table, save_json
from .export_trees import export_lgbm, predict_proba_json
from .features import FEATURE_SCHEMA, build_features
from .long_wait import (N_SPLITS, apply_calibration, cross_fit_calibration, cv_oof, fit_isotonic,
                        fit_platt, grouped_folds, metric_block, state_subgroups, subgroup_analysis,
                        train_final_lgb)

MODELS = ROOT / "web" / "public" / "models"
DATA_OUT = ROOT / "web" / "public" / "data"
FIGS = ROOT / "docs" / "figures"
N_BOOT = 1000


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load_data():
    ad, pw_ = adoption_dir(), pawpularity_dir()
    train = pd.read_csv(ad / "train.csv")
    paw = pd.read_csv(pw_ / "train.csv")
    states = pd.read_csv(ad / "state_labels.csv")
    breeds = pd.read_csv(ad / "breed_labels.csv")
    colors = pd.read_csv(ad / "color_labels.csv")
    info = {
        "adoption_dir": str(ad), "pawpularity_dir": str(pw_),
        "adoption_train_rows": int(len(train)), "adoption_train_cols": int(train.shape[1]),
        "adoption_train_md5": md5(ad / "train.csv"),
        "unique_rescuers": int(train["RescuerID"].nunique()),
        "adoption_speed_counts": {int(k): int(v) for k, v in train["AdoptionSpeed"].value_counts().sort_index().items()},
        "pawpularity_train_rows": int(len(paw)), "pawpularity_train_cols": int(paw.shape[1]),
        "pawpularity_train_md5": md5(pw_ / "train.csv"),
        "label_definitions": {"long_wait": "AdoptionSpeed == 4 (not adopted after 100 days)"},
    }
    info["long_wait_prevalence"] = float((train["AdoptionSpeed"] == 4).mean())
    return train, paw, states, breeds, colors, info


# ============================================================ module 1
def run_long_wait(train, states, log=print):
    y = (train["AdoptionSpeed"] == 4).astype(int).to_numpy()
    groups = train["RescuerID"].to_numpy()
    X = build_features(train)
    gfolds = grouped_folds(groups, N_SPLITS)
    sfolds = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED).split(X, y))

    res = {"n_rows": int(len(y)), "n_features": int(X.shape[1]), "features": list(X.columns),
           "prevalence": float(y.mean()), "cv": f"GroupKFold({N_SPLITS}) by RescuerID"}

    # leakage diagnostic
    log("leakage diagnostic...")
    oof_naive, it_naive = cv_oof(X, y, sfolds, "lgb", inner_group=None)
    oof_group, it_group = cv_oof(X, y, gfolds, "lgb", inner_group=groups)
    oof_lr, _ = cv_oof(X, y, gfolds, "lr")
    naive_auc = roc_auc_score(y, oof_naive)
    group_auc = roc_auc_score(y, oof_group)
    # how many validation rows share a rescuer with their training fold, in the naive split
    leak = []
    for tr, va in sfolds:
        seen = set(groups[tr])
        leak.append(np.mean([g in seen for g in groups[va]]))
    res["leakage_diagnostic"] = {
        "naive_stratified_kfold_lgbm": {"roc_auc": float(naive_auc), "pr_auc": float(average_precision_score(y, oof_naive)),
                                        "brier": float(brier_score_loss(y, oof_naive)),
                                        "share_of_val_rows_with_rescuer_in_train": float(np.mean(leak)),
                                        "best_iterations": it_naive},
        "grouped_kfold_rescuer_lgbm": {"roc_auc": float(group_auc), "pr_auc": float(average_precision_score(y, oof_group)),
                                       "brier": float(brier_score_loss(y, oof_group)),
                                       "share_of_val_rows_with_rescuer_in_train": 0.0,
                                       "best_iterations": it_group},
        "auc_inflation_from_naive_split": float(naive_auc - group_auc),
    }

    log("metrics + bootstrap CIs...")
    res["logistic_regression_grouped"] = metric_block(y, oof_lr, groups, N_BOOT)
    res["lightgbm_grouped"] = metric_block(y, oof_group, groups, N_BOOT)

    # calibration (cross-fitted, honest)
    log("calibration...")
    cal_oof = cross_fit_calibration(oof_group, y, gfolds)
    cal_summary = {"uncalibrated": {"brier": float(brier_score_loss(y, oof_group)),
                                    "ece_quantile10": float(expected_calibration_error(y, oof_group)),
                                    "ece_uniform10": float(expected_calibration_error(y, oof_group, 10, "uniform"))}}
    for m, p in cal_oof.items():
        cal_summary[m] = {"brier": float(brier_score_loss(y, p)),
                          "ece_quantile10": float(expected_calibration_error(y, p)),
                          "ece_uniform10": float(expected_calibration_error(y, p, 10, "uniform")),
                          "roc_auc": float(roc_auc_score(y, p))}
    chosen = min(["platt", "isotonic"], key=lambda m: cal_summary[m]["brier"])
    cal_summary["chosen_method"] = chosen
    cal_summary["note"] = "calibrated OOF predictions are cross-fitted: each fold is calibrated by a calibrator fitted on the other folds"
    res["calibration"] = cal_summary
    p_cal = cal_oof[chosen]
    res["lightgbm_grouped_calibrated"] = metric_block(y, p_cal, groups, N_BOOT)
    final_cal = fit_platt(oof_group, y) if chosen == "platt" else fit_isotonic(oof_group, y)

    # subgroups
    st_map = dict(zip(states["StateID"], states["StateName"]))
    res["subgroups"] = subgroup_analysis(train, y, oof_group, p_cal)
    res["subgroups"]["State"] = state_subgroups(train, y, oof_group, p_cal, st_map)

    # final model + export
    log("final model + export...")
    final, best = train_final_lgb(X, y, groups)
    imp = sorted(zip(X.columns, final.booster_.feature_importance("gain")), key=lambda t: -t[1])
    tot = sum(v for _, v in imp) or 1
    res["final_model"] = {"n_trees": int(best), "params": {k: v for k, v in final.get_params().items() if k in
                          ("learning_rate", "num_leaves", "min_child_samples", "feature_fraction", "lambda_l2")},
                          "top_features_by_gain": [{"feature": f, "gain_share": float(v / tot)} for f, v in imp[:15]]}
    model_json = export_lgbm(final, list(X.columns), calibration=final_cal,
                             extra={"model_name": "PawHearth long-wait rescue risk",
                                    "target": "P(AdoptionSpeed == 4)",
                                    "validation": res["cv"],
                                    "feature_schema": FEATURE_SCHEMA,
                                    "training_rows": int(len(y))})
    MODELS.mkdir(parents=True, exist_ok=True)
    mp = MODELS / "long_wait_model.json"
    mp.write_text(json.dumps(model_json, separators=(",", ":")))

    oof = pd.DataFrame({"PetID": train["PetID"], "RescuerID": train["RescuerID"], "y_long_wait": y,
                        "oof_lgb": oof_group, "oof_lgb_calibrated": p_cal, "oof_lr": oof_lr,
                        "oof_lgb_naive_split": oof_naive})
    return res, oof, X, model_json, final


# ============================================================ module 2
def run_pawpularity(paw, log=print):
    res, oof = pw.cv_pawpularity(paw, 5)
    model_json, rows = pw.fit_coach(paw)
    model_json["cv_metrics"] = res
    save_json(model_json, MODELS / "pawpularity_coach.json", indent=1)
    ex = {"Blur": 1, "Eyes": 0, "Subject Focus": 1}
    base = {a: 0 for a in pw.ATTRS}
    base.update(ex)
    demo = pw.coach_advice(model_json, base)
    return {"cv_5fold": res, "attribute_effects": rows, "example_coach_output": {"input": base, **demo},
            "n_rows": int(len(paw))}, model_json


# ============================================================ module 3
def run_fraud(log=print):
    t0 = time.time()
    sim = fg.simulate_checkins()
    df, feat = fg.build_fraud_features(sim)
    res, models, scores, (trm, tem) = fg.train_guard(df, feat)
    res["simulation"] = {
        "label": "SYNTHETIC behavioural data generated by ml/fraud_guard.py (seeded)",
        "n_events": int(len(df)), "n_accounts": int(df.account.nunique()), "n_devices": int(df.device.nunique()),
        "events_by_pattern": {k: int(v) for k, v in df.pattern.value_counts().items()},
        "fraud_rate": float(df.label.mean()), "days": fg.N_DAYS, "runtime_s": round(time.time() - t0, 1),
    }
    lr_thr = res["models"]["logistic"]["operating_threshold"]
    guard_json = fg.export_logistic_guard(models["logistic"], lr_thr)
    guard_json["held_out_metrics"] = res["models"]["logistic"]
    save_json(guard_json, MODELS / "fraud_guard.json", indent=1)
    # also export the small GBDT guard for comparison / optional use
    from .export_trees import export_lgbm as ex
    gb_json = ex(models["lightgbm_small"], fg.FRAUD_FEATURES,
                 extra={"model_name": "PawHearth fraud guard (small GBDT, comparison)",
                        "held_out_metrics": res["models"]["lightgbm_small"]})
    save_json(gb_json, MODELS / "fraud_guard_gbdt.json")
    y = df["label"].to_numpy()
    curves = {k: roc_curve(y[tem], s) for k, s in scores.items()}
    return res, guard_json, curves, (df, feat, tem)


# ============================================================ parity
def parity_tests(X, model_json, final, paw_model, guard_json, fraud_feat, n=500):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), n, replace=False)
    Xs = X.iloc[idx].copy()
    # inject some missing values to exercise default_left branches
    Xm = Xs.to_numpy(float).copy()
    Xm[0, 2] = np.nan
    lgb_raw = final.predict_proba(Xm, raw_score=True)
    lgb_p = final.predict_proba(Xm)[:, 1]
    py_raw_p = predict_proba_json(model_json, Xm, calibrated=False)
    py_cal = predict_proba_json(model_json, Xm, calibrated=True)
    exp_cal = apply_calibration(model_json["calibration"], lgb_p)

    vectors = {"long_wait": [[None if np.isnan(v) else float(v) for v in row] for row in Xm]}
    # pawpularity vectors: all 2^12 combos is 4096, use 512 random
    P = rng.integers(0, 2, (512, len(pw.ATTRS))).astype(float)
    vectors["pawpularity"] = P.tolist()
    F = fraud_feat.sample(400, random_state=SEED).to_numpy(float)
    vectors["fraud"] = F.tolist()
    vpath = ROOT / "tests" / "parity_vectors.json"
    vpath.write_text(json.dumps(vectors))
    js = json.loads(subprocess.check_output(["node", str(ROOT / "tests" / "js_parity_runner.js"), str(MODELS), str(vpath)]))

    def py_lin(m, Xm_):
        out = []
        for x in Xm_:
            x = np.asarray(x, float)
            v = m["intercept"] + np.sum(np.asarray(m["coef"]) * (x - np.asarray(m["mean"])) / np.asarray(m["scale"]))
            if m.get("link") == "logit":
                v = 1 / (1 + np.exp(-v))
            out.append(v)
        return np.array(out)

    js_lw_raw = np.array([d["probability"] for d in js["long_wait"]])
    js_lw_cal = np.array([d["calibrated"] for d in js["long_wait"]])
    paw_py = py_lin(paw_model, P)
    fr_py = py_lin(guard_json, F)
    out = {
        "n_long_wait_vectors": int(len(Xm)),
        "long_wait_python_json_vs_lightgbm_raw_prob_max_abs_diff": float(np.max(np.abs(py_raw_p - lgb_p))),
        "long_wait_python_json_vs_lightgbm_raw_score_max_abs_diff": float(np.max(np.abs(np.log(py_raw_p / (1 - py_raw_p)) - lgb_raw))),
        "long_wait_js_vs_lightgbm_raw_prob_max_abs_diff": float(np.max(np.abs(js_lw_raw - lgb_p))),
        "long_wait_js_vs_lightgbm_calibrated_max_abs_diff": float(np.max(np.abs(js_lw_cal - exp_cal))),
        "long_wait_python_json_calibrated_vs_lightgbm_max_abs_diff": float(np.max(np.abs(py_cal - exp_cal))),
        "pawpularity_js_vs_python_max_abs_diff": float(np.max(np.abs(np.array(js["pawpularity"]) - paw_py))),
        "fraud_guard_js_vs_python_max_abs_diff": float(np.max(np.abs(np.array(js["fraud"]) - fr_py))),
        "tolerance": 1e-6,
    }
    keys = [k for k in out if k.endswith("diff")]
    out["passed"] = bool(all(out[k] < 1e-6 for k in keys))
    return out


# ============================================================ catalog
def build_catalog(train, oof, breeds, colors, states, n=120, seed=SEED):
    b = dict(zip(breeds["BreedID"], breeds["BreedName"]))
    c = dict(zip(colors["ColorID"], colors["ColorName"]))
    s = dict(zip(states["StateID"], states["StateName"]))
    rng = np.random.default_rng(seed)
    # stratified sample over risk deciles so the demo shows the full range
    d = train.copy()
    d["risk"] = oof["oof_lgb_calibrated"].to_numpy()
    d["dec"] = pd.qcut(d["risk"], 10, labels=False, duplicates="drop")
    picks = []
    per = n // d["dec"].nunique()
    for _, g in d.groupby("dec"):
        picks.append(g.sample(min(per, len(g)), random_state=seed))
    sel = pd.concat(picks)
    recs = []
    for i, (_, r) in enumerate(sel.iterrows()):
        desc = "" if pd.isna(r["Description"]) else str(r["Description"])
        recs.append({
            "demo_id": f"PH-{i+1:03d}",
            "source_pet_id": r["PetID"],
            "type": "Dog" if r["Type"] == 1 else "Cat",
            "age_months": int(r["Age"]),
            "breed": b.get(r["Breed1"], "Unknown"),
            "breed2": b.get(r["Breed2"]) if r["Breed2"] else None,
            "gender": {1: "Male", 2: "Female", 3: "Mixed"}[int(r["Gender"])],
            "colors": [c[int(v)] for v in (r["Color1"], r["Color2"], r["Color3"]) if v and int(v) in c],
            "maturity_size": int(r["MaturitySize"]), "fur_length": int(r["FurLength"]),
            "vaccinated": int(r["Vaccinated"]), "dewormed": int(r["Dewormed"]), "sterilized": int(r["Sterilized"]),
            "health": int(r["Health"]), "quantity": int(r["Quantity"]), "fee_rm": int(r["Fee"]),
            "state": s.get(r["State"], str(r["State"])),
            "photo_count": int(r["PhotoAmt"]), "video_count": int(r["VideoAmt"]),
            "has_name": bool(pd.notna(r["Name"])),
            "description_excerpt": desc[:240],
            "long_wait_risk_oof_calibrated": round(float(r["risk"]), 4),
            "actual_long_wait": bool(r["AdoptionSpeed"] == 4),
            "model_input": {k: (None if pd.isna(r[k]) else (r[k].item() if hasattr(r[k], "item") else r[k]))
                            for k in FEATURE_SCHEMA["raw_inputs"]},
        })
    cat = {
        "title": "PawHearth demo shelter catalog",
        "attribution": "Listing attributes from the PetFinder.my Adoption Prediction starter dataset provided for the Kaggle competition 'PetFinder.my - AI Fur Good'. Used only to demonstrate the system, per the host's clarification on Rules section 4b. No data was scraped from PetFinder.my.",
        "notes": ["Pet names are withheld; demo_id is a display label.",
                  "long_wait_risk_oof_calibrated is the out-of-fold prediction (model never saw this pet's rescuer).",
                  "actual_long_wait is revealed only for demo/evaluation purposes."],
        "count": len(recs), "pets": recs,
    }
    save_json(cat, DATA_OUT / "shelter_catalog.json", indent=1)
    return cat


# ============================================================ figures
def make_figures(lw, oof, y, alloc_res, fraud_curves, fraud_res, econ, paw_rows):
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    paths = {}
    # calibration curve
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="perfect")
    chosen = lw["calibration"]["chosen_method"]
    for col, lab in [("oof_lgb", "LightGBM raw"), ("oof_lgb_calibrated", f"after {chosen} (cross-fitted)")]:
        t = reliability_table(y, oof[col].to_numpy(), 10)
        ax.plot([r["mean_pred"] for r in t], [r["frac_pos"] for r in t], "o-", label=lab)
    c = lw["calibration"]
    ax.set_xlabel("Mean predicted P(long wait)"); ax.set_ylabel("Observed share long wait")
    ax.set_title(f"Calibration (rescuer-grouped OOF)\nBrier {c['uncalibrated']['brier']:.4f} -> {c[chosen]['brier']:.4f}, "
                 f"ECE {c['uncalibrated']['ece_quantile10']:.4f} -> {c[chosen]['ece_quantile10']:.4f}")
    ax.legend(fontsize=8)
    fig.tight_layout(); p = FIGS / "calibration_curve.png"; fig.savefig(p); plt.close(fig); paths["calibration_curve"] = str(p)

    # leakage comparison
    ld = lw["leakage_diagnostic"]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    labels = ["Naive\nStratifiedKFold", "GroupKFold\n(RescuerID)"]
    vals_auc = [ld["naive_stratified_kfold_lgbm"]["roc_auc"], ld["grouped_kfold_rescuer_lgbm"]["roc_auc"]]
    vals_pr = [ld["naive_stratified_kfold_lgbm"]["pr_auc"], ld["grouped_kfold_rescuer_lgbm"]["pr_auc"]]
    x = np.arange(2)
    ax.bar(x - 0.18, vals_auc, 0.36, label="ROC-AUC", color="#3b7dd8")
    ax.bar(x + 0.18, vals_pr, 0.36, label="PR-AUC", color="#f2a541")
    for i in range(2):
        ax.text(x[i] - 0.18, vals_auc[i] + 0.005, f"{vals_auc[i]:.3f}", ha="center", fontsize=8)
        ax.text(x[i] + 0.18, vals_pr[i] + 0.005, f"{vals_pr[i]:.3f}", ha="center", fontsize=8)
    ax.axhline(lw["prevalence"], color="gray", ls=":", label=f"prevalence {lw['prevalence']:.3f}")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1)
    ax.set_title(f"Leakage diagnostic: naive split inflates AUC by {ld['auc_inflation_from_naive_split']:+.3f}\n"
                 f"{ld['naive_stratified_kfold_lgbm']['share_of_val_rows_with_rescuer_in_train']:.0%} of naive validation rows share a rescuer with training")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); p = FIGS / "leakage_comparison.png"; fig.savefig(p); plt.close(fig); paths["leakage_comparison"] = str(p)

    # allocation
    pols = list(alloc_res.keys())
    names = ["A: Uniform /\nrandom", "B: Top-K risk\ngreedy", "C: Fairness-capped\nrisk-weighted"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    share = [alloc_res[p]["share_of_pool_to_long_wait_pets"] for p in pols]
    axes[0].bar(names, share, color=["#9aa5b1", "#3b7dd8", "#2a9d8f"])
    for i, v in enumerate(share):
        axes[0].text(i, v + 0.01, f"{v:.1%}\n({alloc_res[pols[i]]['lift_over_random']:.2f}x)", ha="center", fontsize=8)
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("Share of RM 50,000 pool reaching long-wait pets")
    axes[0].set_title("Allocation backtest (OOF risks)")
    mx = [alloc_res[p]["max_rescuer_share"] for p in pols]
    gi = [alloc_res[p]["rescuer_gini_all_rescuers"] for p in pols]
    axes[1].bar(np.arange(3) - 0.18, mx, 0.36, label="max rescuer share", color="#e76f51")
    axes[1].bar(np.arange(3) + 0.18, gi, 0.36, label="rescuer Gini (all rescuers)", color="#6d597a")
    axes[1].axhline(0.15, ls="--", color="#e76f51", lw=1, label="15% cap")
    for i in range(3):
        axes[1].text(i - 0.18, mx[i] + 0.01, f"{mx[i]:.1%}", ha="center", fontsize=8)
        axes[1].text(i + 0.18, gi[i] + 0.01, f"{gi[i]:.3f}", ha="center", fontsize=8)
    axes[1].set_xticks(range(3)); axes[1].set_xticklabels(names); axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Concentration across rescuers"); axes[1].legend(fontsize=7)
    fig.tight_layout(); p = FIGS / "allocation_policy_backtest.png"; fig.savefig(p); plt.close(fig); paths["allocation_policy_backtest"] = str(p)

    # fraud ROC
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for k, (fpr, tpr, _) in fraud_curves.items():
        m = fraud_res["models"][k]
        axes[0].plot(fpr, tpr, label=f"{k} (AUC {m['roc_auc']:.3f})")
        axes[1].plot(fpr, tpr, label=f"{k}: recall {m['bot_recall_at_fpr_below_1pct']:.1%} @ FPR {m['achieved_genuine_fpr']:.2%}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[0].set_xlabel("False-positive rate (genuine)"); axes[0].set_ylabel("Bot recall"); axes[0].set_title("Anti-fraud guard ROC (held-out future, unseen devices)")
    axes[0].legend(fontsize=8)
    axes[1].axvline(0.01, color="red", ls=":", label="1% FPR limit")
    axes[1].set_xlim(0, 0.05); axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("False-positive rate (genuine)"); axes[1].set_title("Low-FPR region"); axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("SYNTHETIC check-in simulation", fontsize=9, y=1.02)
    fig.tight_layout(); p = FIGS / "antifraud_roc_fpr.png"; fig.savefig(p, bbox_inches="tight"); plt.close(fig); paths["antifraud_roc_fpr"] = str(p)

    # unit economics
    sc = econ["scenarios"]
    names = list(sc.keys())
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    sp = [sc[n]["sponsor_match_rm"] for n in names]
    pr = [sc[n]["premium_rm"] for n in names]
    ax.bar(names, sp, label="simulated sponsor match", color="#2a9d8f")
    ax.bar(names, pr, bottom=sp, label="premium features", color="#f2a541")
    for i, n in enumerate(names):
        ax.text(i, sp[i] + pr[i] + 10, f"RM {sc[n]['gross_funds_rm_per_1000_mau']:,.0f}\nnet margin {sc[n]['net_margin_after_gateway_fees']:.1%} after fees", ha="center", fontsize=8)
    ax.set_ylabel("RM per 1,000 monthly active users / month")
    ax.set_ylim(0, max(a + b for a, b in zip(sp, pr)) * 1.25)
    ax.set_title("Fundraising sensitivity (ASSUMPTIONS)\nhosting + in-browser inference cost: $0.00 per 1,000 users")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); p = FIGS / "unit_economics_sensitivity.png"; fig.savefig(p); plt.close(fig); paths["unit_economics_sensitivity"] = str(p)

    # pawpularity attribute lifts (extra)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    rows = sorted(paw_rows, key=lambda r: r["ridge_marginal_lift"])
    ax.barh([r["attribute"] for r in rows], [r["ridge_marginal_lift"] for r in rows], color="#3b7dd8")
    ax.axvline(0, color="gray", lw=1)
    ax.set_xlabel("Ridge marginal effect on Pawpularity (points, 0 -> 1)")
    ax.set_title("Photo-coach attribute effects")
    fig.tight_layout(); p = FIGS / "pawpularity_attribute_effects.png"; fig.savefig(p); plt.close(fig); paths["pawpularity_attribute_effects"] = str(p)
    return paths


# ============================================================ main
def main(log=print):
    t0 = time.time()
    train, paw, states, breeds, colors, data_info = load_data()
    log(json.dumps(data_info, indent=1))
    lw, oof, X, model_json, final = run_long_wait(train, states, log)
    y = oof["y_long_wait"].to_numpy()
    pwres, paw_model = run_pawpularity(paw, log)
    fres, guard_json, fraud_curves, (fdf, ffeat, ftem) = run_fraud(log)
    log("allocation backtest...")
    ares = alloc.backtest(oof["oof_lgb_calibrated"].to_numpy(), y, train)
    econ = alloc.unit_economics()
    log("parity tests...")
    par = parity_tests(X, model_json, final, paw_model, guard_json, ffeat)
    cat = build_catalog(train, oof, breeds, colors, states)
    figs = make_figures(lw, oof, y, ares, fraud_curves, fres, econ, pwres["attribute_effects"])
    (ROOT / "docs").mkdir(exist_ok=True)
    oof.to_csv(ROOT / "docs" / "oof_long_wait.csv", index=False)
    sizes = {p.name: p.stat().st_size for p in sorted(MODELS.glob("*.json"))}
    summary = {
        "product": "PawHearth",
        "competition": "PetFinder.my - AI Fur Good",
        "generated_by": "python -m ml.pipeline (also executed inside notebooks/petfinder_modeling_and_simulation.ipynb)",
        "seed": SEED,
        "data": data_info,
        "long_wait_model": lw,
        "pawpularity_coach": pwres,
        "fraud_guard": fres,
        "allocation_backtest": {"pool_rm": alloc.POOL_RM, "top_fraction_funded": 0.2, "rescuer_cap": alloc.RESCUER_CAP,
                                "policies": ares},
        "unit_economics": econ,
        "export_parity_tests": par,
        "exported_model_sizes_bytes": sizes,
        "demo_catalog_count": cat["count"],
        "figures": figs,
        "runtime_s": round(time.time() - t0, 1),
    }
    save_json(summary, ROOT / "metrics_summary.json", indent=2)
    log(f"done in {summary['runtime_s']}s; parity passed={par['passed']}")
    return summary


if __name__ == "__main__":
    main()
