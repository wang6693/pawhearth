import { useEffect, useState } from "react";
import { CalendarCheck, HandHeart, Crown, BarChart3, FileCheck2, ExternalLink } from "lucide-react";
import { loadAssets, type LoadedAssets } from "./ml/assets";
import CheckInTab from "./tabs/CheckInTab";
import RescueTab from "./tabs/RescueTab";
import PremiumTab from "./tabs/PremiumTab";
import SponsorTab from "./tabs/SponsorTab";
import ModelCardTab from "./tabs/ModelCardTab";

const TABS = [
  { id: "checkin", label: "Daily Care Check-In", short: "Check-In", icon: CalendarCheck },
  { id: "rescue", label: "Rescue Pool & Risk Scorer", short: "Rescue Pool", icon: HandHeart },
  { id: "premium", label: "Premium Care Studio", short: "Premium", icon: Crown },
  { id: "sponsor", label: "Sponsor & Unit Economics", short: "Economics", icon: BarChart3 },
  { id: "model", label: "Model Card & Validation", short: "Model Card", icon: FileCheck2 },
] as const;
type TabId = (typeof TABS)[number]["id"];

function tabFromHash(): TabId {
  const h = window.location.hash.replace("#", "") as TabId;
  return TABS.some((t) => t.id === h) ? h : "checkin";
}

export default function App() {
  const [assets, setAssets] = useState<LoadedAssets | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [tab, setTab] = useState<TabId>(tabFromHash);

  useEffect(() => { loadAssets().then(setAssets).catch((e) => setErr(String(e))); }, []);
  useEffect(() => {
    const onHash = () => setTab(tabFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  const go = (id: TabId) => { window.location.hash = id; setTab(id); window.scrollTo({ top: 0 }); };

  return (
    <div className="min-h-screen flex flex-col">
      <header className="bg-forest text-white">
        <div className="max-w-7xl mx-auto px-4 pt-5 pb-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-11 h-11 rounded-2xl bg-terra flex items-center justify-center text-2xl">🐾</div>
            <div>
              <h1 className="font-display text-2xl leading-tight">PawHearth</h1>
              <p className="text-xs text-white/75">Verified daily care check-ins → sponsor matching → a fairly allocated rescue pool for PetFinder.my</p>
            </div>
          </div>
          <div className="flex flex-wrap gap-2 items-center text-xs">
            <span className="chip sim-badge">Simulated Sandbox · payments & sponsor matching are demos</span>
            <span className="chip bg-white/10 text-white">100% in-browser ML · US$0/mo hosting</span>
            <a className="chip bg-white/10 text-white hover:bg-white/20" href="https://www.petfinder.my/" target="_blank" rel="noopener noreferrer">PetFinder.my <ExternalLink size={11} /></a>
          </div>
        </div>
        <nav className="max-w-7xl mx-auto px-2 flex gap-1 overflow-x-auto" role="tablist">
          {TABS.map((t) => {
            const Icon = t.icon;
            const active = tab === t.id;
            return (
              <button key={t.id} role="tab" aria-selected={active} onClick={() => go(t.id)}
                className={"flex items-center gap-2 whitespace-nowrap px-3 sm:px-4 py-2.5 rounded-t-xl text-sm font-semibold transition " + (active ? "bg-cream text-forest" : "text-white/80 hover:bg-white/10")}>
                <Icon size={16} /><span className="hidden sm:inline">{t.label}</span><span className="sm:hidden">{t.short}</span>
              </button>
            );
          })}
        </nav>
      </header>
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 py-6">
        {err && <div className="card p-5 text-terra">Could not load models: {err}</div>}
        {!assets && !err && <div className="card p-8 text-center text-muted">Loading in-browser models…</div>}
        {assets && tab === "checkin" && <CheckInTab assets={assets} />}
        {assets && tab === "rescue" && <RescueTab assets={assets} />}
        {assets && tab === "premium" && <PremiumTab assets={assets} />}
        {tab === "sponsor" && <SponsorTab />}
        {tab === "model" && <ModelCardTab />}
      </main>
      <footer className="border-t border-sand bg-cream-2 text-xs text-muted">
        <div className="max-w-7xl mx-auto px-4 py-4 flex flex-wrap justify-between gap-2">
          <span>PawHearth · entry for Kaggle "PetFinder.my – AI Fur Good". Demo listings come from the official starter dataset; no data was scraped from PetFinder.my.</span>
          <span>Code MIT · Docs CC BY 4.0 · Check-in data stays on your device</span>
        </div>
      </footer>
    </div>
  );
}
