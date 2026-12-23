/**
 * Typed port of web/public/models/lgbm_eval.js (pawhearth-lgbm-binary-v1 + linear models).
 * Logic is identical to the standalone evaluator that passed the Phase-1 parity tests.
 */
export interface TreeArrays { f: number[]; t: number[]; l: number[]; r: number[]; m: number[]; c: number[] }
export interface Calibration { method: "none" | "platt" | "isotonic"; a?: number; b?: number; x?: number[]; y?: number[] }
export interface LgbmModel {
  format: string; features: string[]; n_trees: number; cat_sets: number[][]; trees: TreeArrays[];
  calibration: Calibration; model_name?: string; flag_threshold?: number;
  held_out_metrics?: Record<string, unknown>;
}
export interface LinearModel {
  format: string; model_type: string; features: string[]; mean: number[]; scale: number[]; coef: number[];
  intercept: number; link: string; impute?: number[]; clip_output?: [number, number];
  attribute_effects?: AttributeEffect[];
}
export interface AttributeEffect {
  attribute: string; share_of_photos: number; ridge_marginal_lift: number; unadjusted_diff: number;
  mean_when_1: number; mean_when_0: number; coach_tip: string;
}

function evalTree(tr: TreeArrays, x: ArrayLike<number | null>, catSets: number[][]): number {
  const { f, t, l, r, m, c } = tr;
  let i = 0;
  while (f[i] !== -1) {
    const v = x[f[i]];
    let goLeft: boolean;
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

export function sigmoid(z: number): number { return 1 / (1 + Math.exp(-z)); }

export function applyCalibration(cal: Calibration | undefined, p: number): number {
  if (!cal || !cal.method || cal.method === "none") return p;
  if (cal.method === "platt") {
    const pc = Math.min(Math.max(p, 1e-7), 1 - 1e-7);
    const z = Math.log(pc / (1 - pc));
    return sigmoid(cal.a! * z + cal.b!);
  }
  if (cal.method === "isotonic") {
    const xs = cal.x!, ys = cal.y!, n = xs.length;
    if (p <= xs[0]) return ys[0];
    if (p >= xs[n - 1]) return ys[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] <= p) lo = mid; else hi = mid; }
    if (xs[hi] === xs[lo]) return ys[hi];
    return ys[lo] + (ys[hi] - ys[lo]) * (p - xs[lo]) / (xs[hi] - xs[lo]);
  }
  throw new Error("unknown calibration " + cal.method);
}

export function predictLongWait(model: LgbmModel, x: ArrayLike<number | null>, calibrated = true) {
  const sets = model.cat_sets.map((s) => s);
  let raw = 0;
  for (let k = 0; k < model.trees.length; k++) raw += evalTree(model.trees[k], x, sets);
  const p = sigmoid(raw);
  return { raw, probability: p, calibrated: calibrated === false ? p : applyCalibration(model.calibration, p) };
}

export function predictLinear(model: LinearModel, x: ArrayLike<number | null>): number {
  let y = model.intercept;
  for (let j = 0; j < model.coef.length; j++) {
    let v = x[j];
    if (v === null || v === undefined || Number.isNaN(v)) v = model.impute ? model.impute[j] : model.mean[j];
    y += model.coef[j] * ((v! - model.mean[j]) / model.scale[j]);
  }
  if (model.link === "logit") y = sigmoid(y);
  return y;
}

/** Predict from a {feature: value} map, ordered by model.features. */
export function vectorFromMap(model: { features: string[] }, m: Record<string, number>): number[] {
  return model.features.map((k) => m[k]);
}
