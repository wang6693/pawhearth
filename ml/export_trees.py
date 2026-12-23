"""Compact pure-JSON export of a LightGBM binary classifier + standalone evaluators.

Tree encoding (flat arrays, one entry per node, DFS pre-order):
  f[i]  : split feature index, or -1 for a leaf
  t[i]  : threshold (numeric "<=" split) ; for leaves, the leaf value
  l[i]  : index of the left child
  r[i]  : index of the right child
  m[i]  : 1 if missing values go left
  d/c[i]: 1 if the split is a categorical "==" split; then t[i] indexes cat_sets
Thresholds are stored at full float64 precision: LightGBM encodes "split at 0" for
zero-vs-nonzero features with thresholds around 1e-35, which rounding would destroy.
Raw score = sum of leaf values; probability = sigmoid(raw score).
"""
from __future__ import annotations

import json
import math

import numpy as np


def _encode_tree(node, feats, thr, left, right, miss, cat, cat_sets):
    idx = len(feats)
    feats.append(-1); thr.append(0.0); left.append(-1); right.append(-1); miss.append(0); cat.append(0)
    if "leaf_value" in node:
        thr[idx] = float(node["leaf_value"])
        return idx
    feats[idx] = int(node["split_feature"])
    if node.get("decision_type") == "==":
        members = [int(v) for v in str(node["threshold"]).split("||")]
        cat[idx] = 1
        thr[idx] = float(len(cat_sets))
        cat_sets.append(members)
    else:
        thr[idx] = float(node["threshold"])
    miss[idx] = 1 if node.get("default_left", True) else 0
    left[idx] = _encode_tree(node["left_child"], feats, thr, left, right, miss, cat, cat_sets)
    right[idx] = _encode_tree(node["right_child"], feats, thr, left, right, miss, cat, cat_sets)
    return idx


def export_lgbm(model, feature_names, calibration=None, extra=None):
    booster = model.booster_ if hasattr(model, "booster_") else model
    dump = booster.dump_model()
    assert dump.get("objective", "").startswith("binary"), dump.get("objective")
    names = list(booster.feature_name())
    assert names == list(feature_names), "feature order mismatch"
    trees, cat_sets = [], []
    for t in dump["tree_info"]:
        feats, thr, left, right, miss, cat = [], [], [], [], [], []
        _encode_tree(t["tree_structure"], feats, thr, left, right, miss, cat, cat_sets)
        trees.append({"f": feats, "t": thr, "l": left, "r": right, "m": miss, "c": cat})
    out = {
        "format": "pawhearth-lgbm-binary-v1",
        "features": names,
        "n_trees": len(trees),
        "cat_sets": cat_sets,
        "trees": trees,
        "calibration": calibration or {"method": "none"},
    }
    if extra:
        out.update(extra)
    return out


# ------------------------------------------------------------- python evaluator
def _eval_tree(tr, x, cat_sets):
    f, t, l, r, m, c = tr["f"], tr["t"], tr["l"], tr["r"], tr["m"], tr["c"]
    i = 0
    while f[i] != -1:
        v = x[f[i]]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            go_left = m[i] == 1
        elif c[i] == 1:
            go_left = int(v) in cat_sets[int(t[i])]
        else:
            go_left = v <= t[i]
        i = l[i] if go_left else r[i]
    return t[i]


def predict_raw_json(model_json, X):
    X = np.asarray(X, float)
    cat_sets = [set(s) for s in model_json["cat_sets"]]
    out = np.zeros(len(X))
    for k in range(len(X)):
        row = X[k]
        s = 0.0
        for tr in model_json["trees"]:
            s += _eval_tree(tr, row, cat_sets)
        out[k] = s
    return out


def apply_calibration_json(cal, p):
    p = np.asarray(p, float)
    if not cal or cal.get("method", "none") == "none":
        return p
    if cal["method"] == "platt":
        pc = np.clip(p, 1e-7, 1 - 1e-7)
        z = np.log(pc / (1 - pc))
        return 1.0 / (1.0 + np.exp(-(cal["a"] * z + cal["b"])))
    if cal["method"] == "isotonic":
        return np.interp(p, cal["x"], cal["y"])
    raise ValueError(cal)


def predict_proba_json(model_json, X, calibrated=True):
    raw = predict_raw_json(model_json, X)
    p = 1.0 / (1.0 + np.exp(-raw))
    return apply_calibration_json(model_json.get("calibration"), p) if calibrated else p


def dumps_compact(obj):
    return json.dumps(obj, separators=(",", ":"))
