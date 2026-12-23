"""Long-wait rescue risk model: P(AdoptionSpeed == 4) = not adopted after 100 days.

Validation is GroupKFold(5) by RescuerID (the competition's hidden test rescuers do not
appear in training). A leakage diagnostic compares naive StratifiedKFold with GroupKFold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression

from .common import SEED, bootstrap_ci, expected_calibration_error

N_SPLITS = 5

LGB_PARAMS = dict(
    objective="binary",
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=40,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=2.0,
    n_estimators=3000,
    verbosity=-1,
    seed=SEED,
    deterministic=True,
    force_row_wise=True,
    num_threads=4,
)
EARLY_STOP = 100


def make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))


def _fit_lgb_es(Xtr, ytr, Xva, yva, params=None):
    p = dict(LGB_PARAMS if params is None else params)
    m = lgb.LGBMClassifier(**p)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
          callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    return m


def grouped_folds(groups, n_splits=N_SPLITS):
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups))


def cv_oof(X, y, folds, model="lgb", inner_group=None, params=None):
    """OOF predictions. For LightGBM, early stopping uses an inner split of the TRAIN fold
    (grouped by rescuer when inner_group is given), so the validation fold is never touched."""
    oof = np.zeros(len(y))
    best_iters = []
    for k, (tr, va) in enumerate(folds):
        if model == "lr":
            m = make_lr().fit(X.iloc[tr], y[tr])
            oof[va] = m.predict_proba(X.iloc[va])[:, 1]
            continue
        if inner_group is not None:
            inner = GroupKFold(n_splits=5).split(tr, groups=inner_group[tr])
        else:
            inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + k).split(tr, y[tr])
        itr_rel, iva_rel = next(inner)
        itr, iva = tr[itr_rel], tr[iva_rel]
        m = _fit_lgb_es(X.iloc[itr], y[itr], X.iloc[iva], y[iva], params)
        best_iters.append(int(m.best_iteration_))
        oof[va] = m.predict_proba(X.iloc[va], num_iteration=m.best_iteration_)[:, 1]
    return oof, best_iters


def metric_block(y, p, groups, n_boot=1000):
    fns = {
        "roc_auc": roc_auc_score,
        "pr_auc": average_precision_score,
        "brier": brier_score_loss,
        "ece_quantile10": lambda a, b: expected_calibration_error(a, b, 10, "quantile"),
    }
    out = {}
    for name, fn in fns.items():
        out[name] = bootstrap_ci(fn, y, p, groups=groups, n_boot=n_boot)
    return out


# ------------------------------------------------------------- calibration
def fit_platt(p, y):
    z = _logit(p).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return {"method": "platt", "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}


def fit_isotonic(p, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    return {"method": "isotonic", "x": [float(v) for v in iso.X_thresholds_],
            "y": [float(v) for v in iso.y_thresholds_]}


def apply_calibration(cal, p):
    p = np.asarray(p, float)
    if cal is None or cal.get("method") == "none":
        return p
    if cal["method"] == "platt":
        return 1.0 / (1.0 + np.exp(-(cal["a"] * _logit(p) + cal["b"])))
    if cal["method"] == "isotonic":
        return np.interp(p, cal["x"], cal["y"])
    raise ValueError(cal["method"])


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def cross_fit_calibration(p, y, folds):
    """Honest calibrated OOF: for each fold, fit calibrator on the other folds' OOF preds."""
    res = {}
    for method, fitter in [("platt", fit_platt), ("isotonic", fit_isotonic)]:
        out = np.zeros_like(p)
        for tr, va in folds:
            cal = fitter(p[tr], y[tr])
            out[va] = apply_calibration(cal, p[va])
        res[method] = out
    return res


# ------------------------------------------------------------- subgroups
def subgroup_analysis(df, y, p_raw, p_cal, min_n=50):
    age = df["Age"].to_numpy()
    fee = df["Fee"].to_numpy()
    defs = {
        "Type": pd.Series(np.where(df["Type"] == 1, "Dog", "Cat")),
        "AgeBucket": pd.Series(np.select([age <= 4, age <= 12, age <= 36], ["<=4 mo", "5-12 mo", "13-36 mo"], "37+ mo")),
        "FeeTier": pd.Series(np.select([fee == 0, fee <= 50], ["Free (0)", "1-50"], "51+")),
    }
    out = {}
    for name, s in defs.items():
        out[name] = _subgroup_rows(s.to_numpy(), y, p_raw, p_cal, min_n)
    return out


def _subgroup_rows(labels, y, p_raw, p_cal, min_n):
    rows = []
    for lab in pd.unique(labels):
        m = labels == lab
        row = {"group": str(lab), "n": int(m.sum()), "prevalence": float(y[m].mean()),
               "mean_pred_calibrated": float(p_cal[m].mean()),
               "calibration_gap": float(p_cal[m].mean() - y[m].mean())}
        if m.sum() >= min_n and len(np.unique(y[m])) == 2:
            row["roc_auc"] = float(roc_auc_score(y[m], p_raw[m]))
            row["brier_raw"] = float(brier_score_loss(y[m], p_raw[m]))
            row["brier_calibrated"] = float(brier_score_loss(y[m], p_cal[m]))
            row["ece_calibrated"] = float(expected_calibration_error(y[m], p_cal[m], 10, "quantile"))
        rows.append(row)
    return sorted(rows, key=lambda r: -r["n"])


def state_subgroups(df, y, p_raw, p_cal, state_labels):
    names = df["State"].map(state_labels).fillna(df["State"].astype(str)).to_numpy()
    return _subgroup_rows(names, y, p_raw, p_cal, 50)


# ------------------------------------------------------------- final model
def train_final_lgb(X, y, groups, params=None):
    """Pick n_estimators by early stopping on one grouped inner split, then refit on all rows."""
    itr_rel, iva_rel = next(GroupKFold(n_splits=5).split(X, groups=groups))
    m = _fit_lgb_es(X.iloc[itr_rel], y[itr_rel], X.iloc[iva_rel], y[iva_rel], params)
    best = int(m.best_iteration_)
    p = dict(LGB_PARAMS if params is None else params)
    p["n_estimators"] = best
    full = lgb.LGBMClassifier(**p).fit(X, y)
    return full, best
