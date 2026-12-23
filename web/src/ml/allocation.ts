/** Rescue-pool allocation, mirroring ml/allocation.py (policy C: top 20% by risk, risk x urgency weights, 15% rescuer cap). */
import type { CatalogPet } from "./assets";

export const RESCUER_CAP = 0.15;
export const TOP_FRACTION = 0.2;

export function urgencyBoost(health: number, quantity: number, ageMonths: number): number {
  let b = 1;
  if (health > 1) b *= 1.15;
  if (quantity >= 3) b *= 1.1;
  if (ageMonths >= 84) b *= 1.1;
  return b;
}

export const PREVALENCE = 0.2799306342960048;

export type RiskTier = "Low" | "Moderate" | "High" | "Very high";
export function riskTier(p: number): RiskTier {
  if (p < 0.15) return "Low";
  if (p < PREVALENCE) return "Moderate";
  if (p < 0.45) return "High";
  return "Very high";
}
export const TIER_COLORS: Record<RiskTier, string> = {
  Low: "#2f7d5b", Moderate: "#b8860b", High: "#c85a32", "Very high": "#8f2d1c",
};

/** Demo allocation over the public catalog. RescuerIDs are withheld from the catalog, so the
 * per-rescuer 15% cap cannot be re-applied here (it is applied in the notebook backtest). */
export function allocateCatalog(pets: CatalogPet[], risks: number[], pool: number): number[] {
  const n = pets.length;
  const k = Math.round(TOP_FRACTION * n);
  const order = risks.map((_, i) => i).sort((a, b) => risks[b] - risks[a] || a - b);
  const chosen = new Set(order.slice(0, k));
  const w = pets.map((p, i) => chosen.has(i) ? risks[i] * urgencyBoost(p.health, p.quantity, p.age_months) : 0);
  const sum = w.reduce((s, v) => s + v, 0);
  return w.map((v) => (sum > 0 ? (pool * v) / sum : 0));
}

export const POLICY_BACKTEST = [
  { id: "A", name: "Random (uniform)", share: 0.27892630876958985, lift: 1.0, color: "#b8a99a",
    desc: "Fund 20% of listings chosen at random." },
  { id: "B", name: "Greedy top-risk", share: 0.567189063021007, lift: 2.0334728033472804, color: "#1F4E46",
    desc: "Fund the 20% highest predicted long-wait risk, equal amounts." },
  { id: "C", name: "PawHearth fairness-capped risk-weighted", share: 0.5805977317287723, lift: 2.0815452450144507, color: "#C85A32",
    desc: "Top 20% by risk, amounts weighted by risk x urgency, max 15% of pool per rescuer." },
];
