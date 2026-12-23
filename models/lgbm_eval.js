// Standalone evaluator for PawHearth JSON models (pawhearth-lgbm-binary-v1 and linear models).
// Works in the browser (window.PawHearthModels) and in Node (module.exports). No dependencies.
(function (root) {
  function evalTree(tr, x, catSets) {
    var f = tr.f, t = tr.t, l = tr.l, r = tr.r, m = tr.m, c = tr.c, i = 0;
    while (f[i] !== -1) {
      var v = x[f[i]];
      var goLeft;
      if (v === null || v === undefined || Number.isNaN(v)) {
        goLeft = m[i] === 1;
      } else if (c[i] === 1) {
        goLeft = catSets[Math.trunc(t[i])].indexOf(Math.trunc(v)) !== -1;
      } else {
        goLeft = v <= t[i];
      }
      i = goLeft ? l[i] : r[i];
    }
    return t[i];
  }

  function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

  function applyCalibration(cal, p) {
    if (!cal || !cal.method || cal.method === "none") return p;
    if (cal.method === "platt") {
      var pc = Math.min(Math.max(p, 1e-7), 1 - 1e-7);
      var z = Math.log(pc / (1 - pc));
      return sigmoid(cal.a * z + cal.b);
    }
    if (cal.method === "isotonic") {
      var xs = cal.x, ys = cal.y, n = xs.length;
      if (p <= xs[0]) return ys[0];
      if (p >= xs[n - 1]) return ys[n - 1];
      var lo = 0, hi = n - 1;
      while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (xs[mid] <= p) lo = mid; else hi = mid; }
      if (xs[hi] === xs[lo]) return ys[hi];
      return ys[lo] + (ys[hi] - ys[lo]) * (p - xs[lo]) / (xs[hi] - xs[lo]);
    }
    throw new Error("unknown calibration " + cal.method);
  }

  // x: array ordered as model.features
  function predictLongWait(model, x, calibrated) {
    var sets = model.cat_sets.map(function (s) { return s; });
    var raw = 0;
    for (var k = 0; k < model.trees.length; k++) raw += evalTree(model.trees[k], x, sets);
    var p = sigmoid(raw);
    return { raw: raw, probability: p, calibrated: calibrated === false ? p : applyCalibration(model.calibration, p) };
  }

  // Linear / ridge model on standardized inputs: y = b + sum(coef_j * (x_j - mean_j) / scale_j)
  function predictLinear(model, x) {
    var y = model.intercept;
    for (var j = 0; j < model.coef.length; j++) {
      var v = x[j];
      if (v === null || v === undefined || Number.isNaN(v)) v = model.impute ? model.impute[j] : model.mean[j];
      y += model.coef[j] * ((v - model.mean[j]) / model.scale[j]);
    }
    if (model.link === "logit") y = sigmoid(y);
    return y;
  }

  var api = { predictLongWait: predictLongWait, predictLinear: predictLinear, applyCalibration: applyCalibration };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.PawHearthModels = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
