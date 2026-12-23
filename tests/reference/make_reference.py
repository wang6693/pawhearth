"""Write Python reference features + final-model predictions for the web parity test.
Run from repo root: python tests/reference/make_reference.py
Outputs tests/reference/python_reference.json (no PetIDs)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ml.features import build_features, FEATURE_SCHEMA

raw = FEATURE_SCHEMA["raw_inputs"]
model = lgb.Booster(model_file=str(ROOT / "ml" / "artifacts" / "long_wait_final.txt")) if (ROOT / "ml" / "artifacts" / "long_wait_final.txt").exists() else None
lw = json.load(open(ROOT / "web/public/models/long_wait_model.json"))

def py_json_eval(model, x):
    # independent python traversal of exported JSON (same as ml/export_trees)
    total = 0.0
    for tr in model["trees"]:
        i = 0
        while tr["f"][i] != -1:
            v = x[tr["f"][i]]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                go = tr["m"][i] == 1
            else:
                go = v <= tr["t"][i]
            i = tr["l"][i] if go else tr["r"][i]
        total += tr["t"][i]
    return total

def score(feats):
    out = []
    for row in feats:
        x = [None if (isinstance(v, float) and np.isnan(v)) else float(v) for v in row]
        raw = py_json_eval(lw, x)
        p = 1 / (1 + np.exp(-raw))
        pc = min(max(p, 1e-7), 1 - 1e-7)
        z = np.log(pc / (1 - pc))
        cal = 1 / (1 + np.exp(-(lw["calibration"]["a"] * z + lw["calibration"]["b"])))
        out.append({"raw": raw, "cal": float(cal)})
    return out

def rows_to_inputs(df):
    recs = []
    for _, r in df.iterrows():
        rec = {}
        for k in raw:
            v = r[k]
            if pd.isna(v):
                rec[k] = None
            elif k in ("Name", "Description"):
                rec[k] = str(v)
            else:
                rec[k] = v.item() if hasattr(v, "item") else v
        recs.append(rec)
    return recs

out = {}
cat = json.load(open(ROOT / "web/public/data/shelter_catalog.json"))
cdf = pd.DataFrame([p["model_input"] for p in cat["pets"]])
cf = build_features(cdf)
out["catalog"] = {
    "inputs": [p["model_input"] for p in cat["pets"]],
    "features": [[None if np.isnan(v) else float(v) for v in row] for row in cf.to_numpy()],
    "scores": score(cf.to_numpy()),
    "oof_calibrated_rounded4": [p["long_wait_risk_oof_calibrated"] for p in cat["pets"]],
}
train_path = ROOT / "data/adoption/train.csv"
if train_path.exists():
    tr = pd.read_csv(train_path)
    tf = build_features(tr)
    out["full_train"] = {
        "inputs": rows_to_inputs(tr),
        "features": [[None if np.isnan(v) else float(v) for v in row] for row in tf.to_numpy()],
        "scores": score(tf.to_numpy()),
    }
json.dump(out, open(ROOT / "tests/reference/python_reference.json", "w"), ensure_ascii=False)
print({k: len(v["inputs"]) for k, v in out.items()})
