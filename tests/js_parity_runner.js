// usage: node js_parity_runner.js <models_dir> <vectors.json>
const fs = require("fs");
const path = require("path");
const M = require(path.join(process.argv[2], "lgbm_eval.js"));
const dir = process.argv[2];
const vec = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const out = {};
if (vec.long_wait) {
  const model = JSON.parse(fs.readFileSync(path.join(dir, "long_wait_model.json"), "utf8"));
  out.long_wait = vec.long_wait.map((x) => M.predictLongWait(model, x));
}
if (vec.pawpularity) {
  const model = JSON.parse(fs.readFileSync(path.join(dir, "pawpularity_coach.json"), "utf8"));
  out.pawpularity = vec.pawpularity.map((x) => M.predictLinear(model, x));
}
if (vec.fraud) {
  const model = JSON.parse(fs.readFileSync(path.join(dir, "fraud_guard.json"), "utf8"));
  out.fraud = vec.fraud.map((x) => model.model_type === "lgbm" ? M.predictLongWait(model, x).calibrated : M.predictLinear(model, x));
}
process.stdout.write(JSON.stringify(out));
