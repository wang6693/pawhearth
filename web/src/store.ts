import { useSyncExternalStore } from "react";

export interface PremiumState { yearbook: boolean; coach: boolean }
const KEY = "pawhearth.premium.v1";

function read(): PremiumState {
  try { return { yearbook: false, coach: false, ...JSON.parse(localStorage.getItem(KEY) || "{}") }; }
  catch { return { yearbook: false, coach: false }; }
}
let state: PremiumState = typeof localStorage !== "undefined" ? read() : { yearbook: false, coach: false };
const listeners = new Set<() => void>();

export function setPremium(patch: Partial<PremiumState>) {
  state = { ...state, ...patch };
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* ignore */ }
  listeners.forEach((l) => l());
}

export function usePremium(): PremiumState {
  return useSyncExternalStore(
    (cb) => { listeners.add(cb); return () => listeners.delete(cb); },
    () => state,
  );
}

// simple cross-tab refresh signal for ledger changes
const ledgerListeners = new Set<() => void>();
let ledgerVersion = 0;
export function notifyLedgerChanged() { ledgerVersion++; ledgerListeners.forEach((l) => l()); }
export function useLedgerVersion(): number {
  return useSyncExternalStore(
    (cb) => { ledgerListeners.add(cb); return () => ledgerListeners.delete(cb); },
    () => ledgerVersion,
  );
}
