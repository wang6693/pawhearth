"""Photo-quality coach: the 12 interpretable Pawpularity metadata attributes -> Pawpularity.

Ridge regression (interpretable, tiny JSON) compared with LightGBM on the same 5 folds.
Marginal lift per attribute = ridge coefficient (points of Pawpularity for 0 -> 1, holding
the other attributes fixed) plus the unadjusted mean difference as a sanity check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score

from .common import SEED

ATTRS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage",
         "Human", "Occlusion", "Info", "Blur"]

COACH_TEXT = {
    "Subject Focus": "Subject-focus flag (weak association in this dataset)",
    "Eyes": "Eyes-visible flag (weak association in this dataset)",
    "Face": "Show the pet's face front-on",
    "Near": "Move closer so the pet fills most of the frame",
    "Action": "Action-shot flag (rare, weak association)",
    "Accessory": "Add a simple accessory (toy, bandana)",
    "Group": "More than one animal in the photo",
    "Collage": "Use a single photo instead of a collage",
    "Human": "A person appears in the photo",
    "Occlusion": "Keep the pet unobstructed (no cages, bars or objects in front)",
    "Info": "Remove text or logos overlaid on the photo",
    "Blur": "Use a sharp, well-lit photo; avoid blur",
}


def cv_pawpularity(df, n_splits=5):
    X = df[ATTRS].to_numpy(float)
    y = df["Pawpularity"].to_numpy(float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = {"ridge": np.zeros(len(y)), "lightgbm": np.zeros(len(y)), "mean_baseline": np.zeros(len(y))}
    for tr, va in kf.split(X):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1
        r = Ridge(alpha=1.0).fit((X[tr] - mu) / sd, y[tr])
        oof["ridge"][va] = r.predict((X[va] - mu) / sd)
        g = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                              verbose=-1, random_state=SEED).fit(X[tr], y[tr])
        oof["lightgbm"][va] = g.predict(X[va])
        oof["mean_baseline"][va] = y[tr].mean()
    res = {}
    for k, p in oof.items():
        res[k] = {"rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": float(r2_score(y, p))}
    return res, oof


def fit_coach(df):
    X = df[ATTRS].to_numpy(float)
    y = df["Pawpularity"].to_numpy(float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    r = Ridge(alpha=1.0).fit((X - mu) / sd, y)
    raw_coef = r.coef_ / sd  # effect of a 0->1 change in original units
    rows = []
    for j, a in enumerate(ATTRS):
        on, off = y[X[:, j] == 1], y[X[:, j] == 0]
        rows.append({
            "attribute": a,
            "share_of_photos": float(X[:, j].mean()),
            "ridge_marginal_lift": float(raw_coef[j]),
            "unadjusted_diff": float(on.mean() - off.mean()) if len(on) and len(off) else None,
            "mean_when_1": float(on.mean()) if len(on) else None,
            "mean_when_0": float(off.mean()) if len(off) else None,
            "coach_tip": COACH_TEXT[a],
        })
    model_json = {
        "format": "pawhearth-linear-v1",
        "model_type": "ridge",
        "target": "Pawpularity",
        "features": ATTRS,
        "mean": [float(v) for v in mu],
        "scale": [float(v) for v in sd],
        "coef": [float(v) for v in r.coef_],
        "intercept": float(r.intercept_),
        "link": "identity",
        "clip_output": [1, 100],
        "attribute_effects": rows,
        "evidence_note": "The 12 metadata flags explain almost none of the variance in Pawpularity (5-fold CV R^2 near 0). Tips are ranked associations, not proven causal effects; the web app should present them as gentle suggestions.",
    "usage": "Coach compares predicted Pawpularity of the current photo attributes with the same attributes after applying a tip (e.g. Blur 1->0, Eyes 0->1) and reports the difference.",
    }
    return model_json, rows


def coach_advice(model_json, attrs: dict, top_k=3):
    """Return the top-k single-attribute changes that raise predicted Pawpularity."""
    feats = model_json["features"]
    x = np.array([attrs.get(f, 0) for f in feats], float)
    base = predict_linear(model_json, x)
    tips = []
    for row in model_json["attribute_effects"]:
        j = feats.index(row["attribute"])
        lift = row["ridge_marginal_lift"]
        # desirable direction: move toward the value that raises the score
        target = 1 if lift > 0 else 0
        if x[j] != target:
            x2 = x.copy(); x2[j] = target
            tips.append({"attribute": row["attribute"], "change": f"{int(x[j])}->{target}",
                         "expected_lift": float(predict_linear(model_json, x2) - base),
                         "tip": row["coach_tip"]})
    tips.sort(key=lambda t: -t["expected_lift"])
    return {"predicted_pawpularity": float(base), "tips": tips[:top_k]}


def predict_linear(m, x):
    x = np.asarray(x, float)
    return float(m["intercept"] + np.sum(np.asarray(m["coef"]) * (x - np.asarray(m["mean"])) / np.asarray(m["scale"])))
