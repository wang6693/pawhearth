// Web ML parity test: TypeScript feature builder + typed evaluator vs Python reference.
// usage: node tests/test_web_ml_parity.mjs
// 1. Generates tests/reference/python_reference.json with Python (ml/features.py + exported JSON model)
//    when a Python with pandas is available; otherwise reuses the existing reference file.
// 2. Runs web/src/ml/features.ts + web/src/ml/lgbmEval.ts on the 120 catalog pets (and all 14,993
//    training listings when the starter data is present) and checks features and calibrated scores.
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(here, "..");
const REF = path.join(ROOT, "tests/reference/python_reference.json");
const TOL = 1e-5;

const { buildFeatures, FEATURE_ORDER } = await import(path.join(ROOT, "web/src/ml/features.ts"));
const { predictLongWait, predictLinear } = await import(path.join(ROOT, "web/src/ml/lgbmEval.ts"));

function regenReference() {
  const script = path.join(ROOT, "tests/reference/make_reference.py");
  const candidates = [process.env.PYTHON, "/workspace/.venv-petfinder/bin/python", "python3", "python"].filter(Boolean);
  for (const py of candidates) {
    const r = spawnSync(py, [script], { cwd: ROOT, encoding: "utf8" });
    if (r.status === 0) { console.log("[ref] regenerated with " + py + ": " + r.stdout.trim()); return true; }
  }
  return false;
}
if (!regenReference()) {
  if (!fs.existsSync(REF)) { console.error("No Python reference and no Python with pandas available."); process.exit(2); }
  console.log("[ref] Python unavailable; using existing", path.relative(ROOT, REF));
}

const ref = JSON.parse(fs.readFileSync(REF, "utf8"));
const lw = JSON.parse(fs.readFileSync(path.join(ROOT, "web/public/models/long_wait_model.json"), "utf8"));
const catalog = JSON.parse(fs.readFileSync(path.join(ROOT, "web/public/data/shelter_catalog.json"), "utf8"));
const paw = JSON.parse(fs.readFileSync(path.join(ROOT, "web/public/models/pawpularity_coach.json"), "utf8"));
const fraud = JSON.parse(fs.readFileSync(path.join(ROOT, "web/public/models/fraud_guard_gbdt.json"), "utf8"));
const vectors = JSON.parse(fs.readFileSync(path.join(ROOT, "tests/parity_vectors.json"), "utf8"));

if (JSON.stringify(lw.features) !== JSON.stringify(FEATURE_ORDER)) {
  console.error("Feature order mismatch between features.ts and long_wait_model.json"); process.exit(1);
}

let failures = 0;
function checkSet(name, set) {
  let maxFeat = 0, maxScore = 0, featMismatchRows = 0;
  const worst = [];
  set.inputs.forEach((inp, i) => {
    const x = buildFeatures(inp, lw.features);
    let rowMax = 0;
    for (let j = 0; j < x.length; j++) {
      const a = x[j], b = set.features[i][j];
      const d = (a === null || Number.isNaN(a)) && b === null ? 0 : Math.abs(a - b);
      if (!(d <= rowMax)) rowMax = d;
    }
    if (rowMax > 0) { featMismatchRows++; if (worst.length < 5) worst.push({ row: i, maxFeatureDiff: rowMax }); }
    maxFeat = Math.max(maxFeat, rowMax);
    const p = predictLongWait(lw, x).calibrated;
    maxScore = Math.max(maxScore, Math.abs(p - set.scores[i].cal));
  });
  const ok = maxFeat <= TOL && maxScore <= TOL;
  if (!ok) failures++;
  console.log("[" + name + "] n=" + set.inputs.length + " max|feature diff|=" + maxFeat.toExponential(3) + " rows with any feature diff=" + featMismatchRows + " max|calibrated score diff vs Python|=" + maxScore.toExponential(3) + " -> " + (ok ? "PASS" : "FAIL"));
  if (worst.length) console.log("   worst rows:", JSON.stringify(worst));
  return ok;
}

checkSet("catalog (120 demo pets, raw model_input -> features -> long_wait_model.json)", ref.catalog);
if (ref.full_train) checkSet("full starter training set", ref.full_train);

// Catalog pets: compare browser final-model score with the stored out-of-fold calibrated risk.
// NOTE: the catalog stores OOF predictions from the fold models (model never saw the pet's rescuer),
// while the browser runs the final model trained on all rows, so these are expected to differ.
let maxOof = 0, sumOof = 0, within5 = 0;
const jsScores = [];
catalog.pets.forEach((p, i) => {
  const s = predictLongWait(lw, buildFeatures(p.model_input, lw.features)).calibrated;
  jsScores.push(s);
  const d = Math.abs(s - p.long_wait_risk_oof_calibrated);
  maxOof = Math.max(maxOof, d); sumOof += d; if (d <= 0.05) within5++;
  const dref = Math.abs(s - ref.catalog.scores[i].cal);
  if (dref > TOL) failures++;
});
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const oof = catalog.pets.map((p) => p.long_wait_risk_oof_calibrated);
const mx = mean(jsScores), my = mean(oof);
let sxy = 0, sxx = 0, syy = 0;
jsScores.forEach((v, i) => { sxy += (v - mx) * (oof[i] - my); sxx += (v - mx) ** 2; syy += (oof[i] - my) ** 2; });
console.log("[catalog vs stored OOF] informational: Pearson r=" + (sxy / Math.sqrt(sxx * syy)).toFixed(4) + ", mean|diff|=" + (sumOof / oof.length).toFixed(4) + ", max|diff|=" + maxOof.toFixed(4) + ", share within 0.05=" + (within5 / oof.length * 100).toFixed(1) + "% (final full-data model vs fold OOF models)");

let pawFinite = vectors.pawpularity.every((x) => Number.isFinite(predictLinear(paw, x)));
let fraudFinite = vectors.fraud.every((x) => Number.isFinite(predictLongWait(fraud, x).probability));
console.log("[evaluators] pawpularity ridge outputs finite=" + pawFinite + ", fraud GBDT outputs finite=" + fraudFinite + ", fraud threshold=" + fraud.held_out_metrics.operating_threshold);
if (!pawFinite || !fraudFinite) failures++;

console.log(failures === 0 ? "\nPARITY PASSED (tolerance " + TOL + ")" : "\nPARITY FAILED (" + failures + " checks)");
process.exit(failures === 0 ? 0 : 1);
