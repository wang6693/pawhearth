/**
 * Check-in ledger + causal fraud-guard features, mirroring ml/fraud_guard.py::build_fraud_features.
 * Each event only looks at the same account's PAST events. The ledger lives in localStorage.
 */
import { hammingHex } from "./photo";

export type TaskId = "feeding" | "walk" | "vaccination" | "deworming" | "grooming" | "vet";

export interface CheckinEvent {
  id: string;
  ts: number;            // epoch ms
  account: string;
  device: string;
  task: TaskId;
  dhash: string | null;  // null when no photo
  captionLen: number;
  photoDelayS: number;   // seconds between choosing the photo and submitting
  status: "approved" | "review" | "rejected";
  botProb: number;
  sponsorRm: number;
  simulated?: boolean;   // injected by the "Simulate bot attack" demo
  note?: string;
}

export interface Ledger {
  version: 1;
  accountCreated: number;
  events: CheckinEvent[];
}

const KEY = "pawhearth.ledger.v1";
const HASH_KEY = "pawhearth.photoHashes.v1";
export const ACCOUNT = "owner_local";
export const DEVICE = "device_local";

export function loadLedger(): Ledger {
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) return JSON.parse(raw) as Ledger;
  } catch { /* ignore */ }
  // Demo convenience: a fresh visitor starts as a 14-day-old account so the very first check-in is not
  // treated as a brand-new account (account age is one of the guard's inputs). Disclosed in the UI.
  return { version: 1, accountCreated: Date.now() - 14 * 86400000, events: [] };
}
export const DEMO_HISTORY_ACCOUNT_AGE_DAYS = 14;

/** Adds 7 days of realistic genuine check-in history (labelled "demo history") so judges can see approvals immediately. */
export function withDemoHistory(l: Ledger, hashes: string[], now = Date.now()): Ledger {
  const events = l.events.filter((e) => !e.simulated && e.note !== "demo history");
  const tasks: TaskId[] = ["feeding", "walk", "feeding", "grooming", "feeding", "walk", "vet"];
  const hours = [8.2, 19.6, 7.9, 20.4, 12.8, 8.6, 19.1];
  const caps = [42, 55, 31, 60, 47, 38, 52];
  const delays = [26, 18, 33, 21, 29, 24, 31];
  const hist: CheckinEvent[] = [];
  for (let k = 7; k >= 1; k--) {
    const d = new Date(now - k * 86400000);
    const hr = hours[7 - k];
    d.setHours(Math.floor(hr), Math.round((hr % 1) * 60), 0, 0);
    hist.push({ id: "demo_" + k, ts: d.getTime(), account: ACCOUNT, device: DEVICE, task: tasks[7 - k],
      dhash: hashes[(7 - k) % hashes.length], captionLen: caps[7 - k], photoDelayS: delays[7 - k],
      status: "approved", botProb: 0, sponsorRm: 1.5, note: "demo history" });
  }
  return { ...l, accountCreated: Math.min(l.accountCreated, now - DEMO_HISTORY_ACCOUNT_AGE_DAYS * 86400000),
    events: [...hist, ...events].sort((a, b) => a.ts - b.ts) };
}
export function saveLedger(l: Ledger) {
  try { localStorage.setItem(KEY, JSON.stringify(l)); } catch { /* quota */ }
}
export function loadPhotoHashes(): { dhash: string; ts: number }[] {
  try { return JSON.parse(localStorage.getItem(HASH_KEY) || "[]"); } catch { return []; }
}
export function savePhotoHashes(h: { dhash: string; ts: number }[]) {
  try { localStorage.setItem(HASH_KEY, JSON.stringify(h.slice(-500))); } catch { /* quota */ }
}

export const FRAUD_FEATURES = [
  "log_gap_prev_min", "gap_regular_score", "hour_sin", "hour_cos", "is_night",
  "checkins_last_1h", "checkins_last_24h", "dup_hash_min_dist", "dup_hash_exact",
  "device_accounts", "account_age_days_log", "photo_submit_delay_log", "tasks_repeat_ratio",
  "caption_len_log", "session_burst_10min",
];

export interface FraudEventInput {
  ts: number;
  account: string;
  device: string;
  task: string;
  dhash: string | null;
  captionLen: number;
  photoDelayS: number;
  accountCreated: number;
}

export interface FraudFeatureResult {
  vector: number[];
  map: Record<string, number>;
  dupMinDist: number;
  dupExact: boolean;
  nearestHash: string | null;
}

/** past: earlier events of ANY account (filtered internally), in any order. */
export function buildFraudFeatures(ev: FraudEventInput, past: CheckinEvent[]): FraudFeatureResult {
  const mine = past.filter((p) => p.account === ev.account && p.ts <= ev.ts).sort((a, b) => a.ts - b.ts);
  const tsMin = ev.ts / 60000;
  const t = mine.map((p) => p.ts / 60000);
  let gapPrev = NaN;
  let regular = 0;
  const histGaps: number[] = [];
  for (let j = 1; j < t.length; j++) histGaps.push(t[j] - t[j - 1]);
  if (t.length > 0) {
    const g = tsMin - t[t.length - 1];
    gapPrev = g;
    if (histGaps.length >= 2) {
      const arr = [...histGaps.slice(-5), g];
      const m = arr.reduce((s, v) => s + v, 0) / arr.length;
      const sd = Math.sqrt(arr.reduce((s, v) => s + (v - m) ** 2, 0) / arr.length); // numpy std (population)
      regular = Math.min(Math.max(1 - sd / (m + 1e-9), 0), 1);
    }
  }
  const within = (mins: number) => t.filter((v) => v >= tsMin - mins).length;
  let minDist = 64;
  let nearest: string | null = null;
  if (ev.dhash) {
    for (const p of mine) {
      if (!p.dhash) continue;
      const d = hammingHex(p.dhash, ev.dhash);
      if (d < minDist) { minDist = d; nearest = p.dhash; }
    }
  }
  const d = new Date(ev.ts);
  const hour = (d.getHours() * 60 + d.getMinutes() + d.getSeconds() / 60) / 60;
  const seenTasks: Record<string, number> = {};
  for (const p of mine) seenTasks[p.task] = (seenTasks[p.task] || 0) + 1;
  seenTasks[ev.task] = (seenTasks[ev.task] || 0) + 1;
  const repeat = Math.max(...Object.values(seenTasks)) / (mine.length + 1);
  const devAccounts = new Set(past.filter((p) => p.device === ev.device && p.ts <= ev.ts).map((p) => p.account));
  devAccounts.add(ev.account);
  const ageDays = Math.max((ev.ts - ev.accountCreated) / 86400000, 0);
  const map: Record<string, number> = {
    log_gap_prev_min: Math.log1p(Number.isNaN(gapPrev) ? 1440 * 7 : gapPrev),
    gap_regular_score: regular,
    hour_sin: Math.sin((2 * Math.PI * hour) / 24),
    hour_cos: Math.cos((2 * Math.PI * hour) / 24),
    is_night: hour < 5 ? 1 : 0,
    checkins_last_1h: within(60),
    checkins_last_24h: within(1440),
    dup_hash_min_dist: minDist,
    dup_hash_exact: minDist === 0 ? 1 : 0,
    device_accounts: devAccounts.size,
    account_age_days_log: Math.log1p(ageDays),
    photo_submit_delay_log: Math.log1p(ev.photoDelayS),
    tasks_repeat_ratio: repeat,
    caption_len_log: Math.log1p(ev.captionLen),
    session_burst_10min: within(10),
  };
  return {
    vector: FRAUD_FEATURES.map((k) => map[k]),
    map,
    dupMinDist: minDist,
    dupExact: minDist === 0,
    nearestHash: nearest,
  };
}

// ---------------------------------------------------------------- streaks
export function dayKey(ts: number): string {
  const d = new Date(ts);
  return d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0");
}

export function computeStreaks(events: CheckinEvent[], now = Date.now()) {
  const days = new Set(events.filter((e) => e.status === "approved" && !e.simulated).map((e) => dayKey(e.ts)));
  let current = 0;
  const cursor = new Date(now);
  if (!days.has(dayKey(cursor.getTime()))) cursor.setDate(cursor.getDate() - 1);
  while (days.has(dayKey(cursor.getTime()))) { current++; cursor.setDate(cursor.getDate() - 1); }
  const sorted = [...days].sort();
  let best = 0, run = 0, prev: string | null = null;
  for (const k of sorted) {
    if (prev) {
      const diff = (new Date(k).getTime() - new Date(prev).getTime()) / 86400000;
      run = Math.round(diff) === 1 ? run + 1 : 1;
    } else run = 1;
    best = Math.max(best, run);
    prev = k;
  }
  return { current, best, activeDays: days.size };
}
