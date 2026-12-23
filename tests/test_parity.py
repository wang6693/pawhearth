"""Parity test: standalone JSON evaluators (Python + Node.js) must reproduce LightGBM within 1e-6.

Run: python -m pytest tests/  (or python tests/test_parity.py)
Uses the parity vectors written by the pipeline and re-evaluates the exported JSON models.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.export_trees import predict_proba_json  # noqa: E402

MODELS = ROOT / "web" / "public" / "models"
TOL = 1e-6


def _linear(m, X):
    X = np.asarray(X, float)
    v = m["intercept"] + ((X - np.asarray(m["mean"])) / np.asarray(m["scale"])) @ np.asarray(m["coef"])
    return 1 / (1 + np.exp(-v)) if m.get("link") == "logit" else v


def run():
    vec = json.loads((ROOT / "tests" / "parity_vectors.json").read_text())
    lw = json.loads((MODELS / "long_wait_model.json").read_text())
    paw = json.loads((MODELS / "pawpularity_coach.json").read_text())
    fg = json.loads((MODELS / "fraud_guard.json").read_text())
    js = json.loads(subprocess.check_output(["node", str(ROOT / "tests" / "js_parity_runner.js"), str(MODELS),
                                             str(ROOT / "tests" / "parity_vectors.json")]))
    X = np.array([[np.nan if v is None else v for v in row] for row in vec["long_wait"]], float)
    py_raw = predict_proba_json(lw, X, calibrated=False)
    py_cal = predict_proba_json(lw, X, calibrated=True)
    js_raw = np.array([d["probability"] for d in js["long_wait"]])
    js_cal = np.array([d["calibrated"] for d in js["long_wait"]])
    res = {
        "long_wait_js_vs_python_json_raw_max_abs_diff": float(np.max(np.abs(js_raw - py_raw))),
        "long_wait_js_vs_python_json_calibrated_max_abs_diff": float(np.max(np.abs(js_cal - py_cal))),
        "pawpularity_js_vs_python_max_abs_diff": float(np.max(np.abs(np.array(js["pawpularity"]) - _linear(paw, vec["pawpularity"])))),
        "fraud_guard_js_vs_python_max_abs_diff": float(np.max(np.abs(np.array(js["fraud"]) - _linear(fg, vec["fraud"])))),
    }
    summary = json.loads((ROOT / "metrics_summary.json").read_text())["export_parity_tests"]
    res["pipeline_json_vs_lightgbm_max_abs_diff"] = summary["long_wait_js_vs_lightgbm_calibrated_max_abs_diff"]
    res["passed"] = all(v < TOL for k, v in res.items() if k.endswith("diff"))
    return res


def test_parity():
    res = run()
    assert res["passed"], res


if __name__ == "__main__":
    r = run()
    print(json.dumps(r, indent=1))
    sys.exit(0 if r["passed"] else 1)
