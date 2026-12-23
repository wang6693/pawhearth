import type { LgbmModel, LinearModel } from "./lgbmEval";

export interface CatalogPet {
  demo_id: string; source_pet_id: string; type: "Dog" | "Cat"; age_months: number; breed: string; breed2: string | null;
  gender: string; colors: string[]; maturity_size: number; fur_length: number; vaccinated: number; dewormed: number;
  sterilized: number; health: number; quantity: number; fee_rm: number; state: string; photo_count: number;
  video_count: number; has_name: boolean; description_excerpt: string; long_wait_risk_oof_calibrated: number;
  actual_long_wait: boolean; model_input: import("./features").ListingInput;
}
export interface Catalog { title: string; attribution: string; notes: string[]; count: number; pets: CatalogPet[] }
export interface Labels {
  breeds: { id: number; type: number; name: string }[];
  states: { id: number; name: string }[];
  colors: { id: number; name: string }[];
}

export interface LoadedAssets {
  longWait: LgbmModel;
  fraudGuard: LgbmModel;
  pawpularity: LinearModel;
  catalog: Catalog;
  labels: Labels;
}

const base = import.meta.env.BASE_URL || "./";
async function getJson<T>(p: string): Promise<T> {
  const res = await fetch(base + p);
  if (!res.ok) throw new Error("Failed to load " + p + " (" + res.status + ")");
  return (await res.json()) as T;
}

let cache: Promise<LoadedAssets> | null = null;
export function loadAssets(): Promise<LoadedAssets> {
  if (!cache) {
    cache = Promise.all([
      getJson<LgbmModel>("models/long_wait_model.json"),
      getJson<LgbmModel>("models/fraud_guard_gbdt.json"),
      getJson<LinearModel>("models/pawpularity_coach.json"),
      getJson<Catalog>("data/shelter_catalog.json"),
      getJson<Labels>("data/labels.json"),
    ]).then(([longWait, fraudGuard, pawpularity, catalog, labels]) => ({ longWait, fraudGuard, pawpularity, catalog, labels }));
  }
  return cache;
}

/** Operating threshold of the GBDT fraud guard (held-out genuine FPR 0.9813%). */
export function fraudThreshold(m: LgbmModel): number {
  const hm = m.held_out_metrics as { operating_threshold?: number } | undefined;
  return hm?.operating_threshold ?? 0.2110388785741515;
}
