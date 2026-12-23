"""Shared paths, constants and metric helpers."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

SEED = 2026
ROOT = Path(__file__).resolve().parents[1]

KAGGLE_ADOPTION_CANDIDATES = [
    "/kaggle/input/petfinder-adoption-prediction",
    "/kaggle/input/competitions/petfinder-adoption-prediction",
    "/kaggle/input/petfinder-ai-fur-good/petfinder-adoption-prediction",
]
KAGGLE_PAWPULARITY_CANDIDATES = [
    "/kaggle/input/petfinder-pawpularity-score",
    "/kaggle/input/competitions/petfinder-pawpularity-score",
    "/kaggle/input/petfinder-ai-fur-good/petfinder-pawpularity-score",
]


def _find(cands, local):
    env = os.environ.get("PAWHEARTH_DATA_DIR")
    if env:
        p = Path(env) / Path(local).name
        if (p / "train.csv").exists():
            return p
    for c in cands:
        if (Path(c) / "train.csv").exists():
            return Path(c)
    # Kaggle sometimes nests the files one level deeper
    if Path("/kaggle/input").exists():
        for hit in Path("/kaggle/input").rglob("train.csv"):
            if Path(local).name.replace("_", "-") in str(hit.parent).replace("_", "-"):
                return hit.parent
    return ROOT / "data" / local


def adoption_dir() -> Path:
    return _find(KAGGLE_ADOPTION_CANDIDATES, "adoption")


def pawpularity_dir() -> Path:
    return _find(KAGGLE_PAWPULARITY_CANDIDATES, "pawpularity")


def save_json(obj, path: Path, indent=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, separators=None if indent else (",", ":"), default=_json_default)
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


# ---------------------------------------------------------------- metrics
def expected_calibration_error(y, p, n_bins=10, strategy="quantile"):
    """ECE. Quantile bins by default (equal-mass), which is robust to skewed scores."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_table(y, p, n_bins=10):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            rows.append({"bin": b, "n": int(m.sum()), "mean_pred": float(p[m].mean()), "frac_pos": float(y[m].mean())})
    return rows


def bootstrap_ci(fn, y, p, groups=None, n_boot=1000, seed=SEED, alpha=0.05):
    """Percentile bootstrap CI. If groups is given, resample whole groups (rescuers)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    vals = []
    if groups is None:
        n = len(y)
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            if len(np.unique(y[i])) < 2:
                continue
            vals.append(fn(y[i], p[i]))
    else:
        groups = np.asarray(groups)
        uniq, inv = np.unique(groups, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        sorted_inv = inv[order]
        starts = np.searchsorted(sorted_inv, np.arange(len(uniq)))
        ends = np.searchsorted(sorted_inv, np.arange(len(uniq)), side="right")
        members = [order[s:e] for s, e in zip(starts, ends)]
        for _ in range(n_boot):
            g = rng.integers(0, len(uniq), len(uniq))
            i = np.concatenate([members[k] for k in g])
            if len(np.unique(y[i])) < 2:
                continue
            vals.append(fn(y[i], p[i]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(fn(y, p)), "ci_low": float(lo), "ci_high": float(hi),
            "n_boot": len(vals), "resample_unit": "row" if groups is None else "RescuerID"}


def gini(x):
    x = np.sort(np.asarray(x, float))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)
