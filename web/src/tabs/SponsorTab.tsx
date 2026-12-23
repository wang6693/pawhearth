import { useMemo, useState } from "react";
import { ArrowRight, HeartHandshake, ShieldCheck, Store, Home, Sparkles } from "lucide-react";
import metrics from "../data/metrics_summary.json";
import { rm } from "../lib/format";

type Scenario = "Conservative" | "Base" | "Optimistic";
const SCENARIOS: Scenario[] = ["Conservative", "Base", "Optimistic"];

export default function SponsorTab() {
  const [scenario, setScenario] = useState<Scenario>("Base");
  const [mau, setMau] = useState(1000);
  const econ = metrics.unit_economics.scenarios as Record<Scenario, {
    assumptions: { checkin_participants_per_1000: number; verified_checkins_per_participant: number; sponsor_match_rm_per_verified_checkin: number; premium_buyers_per_1000: number; premium_price_rm: number };
    verified_checkins_per_1000_mau: number; sponsor_match_rm: number; premium_rm: number; gross_funds_rm_per_1000_mau: number;
    gross_funds_usd_per_1000_mau: number; hosting_plus_inference_cost_usd: number; gateway_fees_rm_on_premium: number; net_margin_after_gateway_fees: number;
  }>;
  const s = econ[scenario];
  const scale = mau / 1000;
  const net = useMemo(() => s.gross_funds_rm_per_1000_mau - s.gateway_fees_rm_on_premium, [s]);
  const maxGross = Math.max(...SCENARIOS.map((k) => econ[k].gross_funds_rm_per_1000_mau));

  return (
    <div className="space-y-6">
      <section className="card p-5">
        <h2 className="font-display text-2xl text-forest">How the money flows</h2>
        <p className="text-sm text-muted mt-1">Two income streams feed one Rescue Pool. Payouts go to PetFinder.my, partner shelters and registered rescuers, split by the fairness-capped, risk-weighted allocation.</p>
        <div className="mt-5 grid gap-3 md:grid-cols-[1fr_auto_1fr_auto_1fr_auto_1fr] items-stretch">
          <FlowNode icon={<Home />} title="Pet owners" text="Log daily care with a photo" />
          <Arrow />
          <FlowNode icon={<ShieldCheck />} title="Verified check-ins" text="Canvas photo audit + dHash duplicate check + fraud-guard GBDT, all in the browser" />
          <Arrow />
          <div className="space-y-3">
            <FlowNode icon={<Store />} title="Brand sponsor matching" text="Sponsor pledges RM per verified check-in (simulated in this demo)" sim />
            <FlowNode icon={<Sparkles />} title="Optional premium add-ons" text="Yearbook RM 12 · Photo Coach RM 9 (simulated checkout)" sim />
          </div>
          <Arrow />
          <FlowNode icon={<HeartHandshake />} title="Rescue Pool" text="Allocated monthly to PetFinder.my / shelters / rescuers, prioritising long-wait pets" accent />
        </div>
        <div className="mt-4 rounded-xl bg-cream p-3 text-xs text-muted">
          <span className="chip sim-badge mr-2">Simulated Sandbox</span>
          Sponsor matching and premium checkout are simulated in this prototype: no money moves and no card data is collected. In production, sponsors would be invoiced against verified check-in counts and premium payments would settle through a licensed payment gateway directly to PetFinder.my's account.
        </div>
      </section>

      <section className="card p-5">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="font-display text-2xl text-forest">Unit Economics Simulator · per 1,000 MAU</h2>
            <p className="text-sm text-muted mt-1">All behavioural inputs are assumptions (no real conversion data yet). Exchange-rate assumption: RM {metrics.unit_economics.rm_per_usd_assumption} = US$1.</p>
          </div>
          <div className="flex gap-2">
            {SCENARIOS.map((k) => <button key={k} className={"btn " + (scenario === k ? "btn-primary" : "btn-ghost")} onClick={() => setScenario(k)}>{k}</button>)}
          </div>
        </div>
        <div className="mt-4 grid gap-4 md:grid-cols-4">
          <Kpi label="Gross funds / month" value={rm(s.gross_funds_rm_per_1000_mau * scale, 0)} sub={"US$" + (s.gross_funds_usd_per_1000_mau * scale).toFixed(2)} />
          <Kpi label="Hosting + inference cost" value="US$0.00 / mo" sub="Static hosting on GitHub / Cloudflare Pages; inference runs on the visitor's device" good />
          <Kpi label="Gateway fees on premium" value={rm(s.gateway_fees_rm_on_premium * scale)} sub="3% + RM 1 per premium transaction" />
          <Kpi label="Net margin after gateway fees" value={(s.net_margin_after_gateway_fees * 100).toFixed(2) + "%"} sub={"Net to Rescue Pool " + rm(net * scale, 0)} good />
        </div>
        <div className="mt-4">
          <label className="label">Scale: monthly active users = <b>{mau.toLocaleString()}</b></label>
          <input type="range" min={1000} max={100000} step={1000} value={mau} onChange={(e) => setMau(Number(e.target.value))} className="w-full" />
        </div>
        <div className="grid gap-6 lg:grid-cols-2 mt-4">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-xs text-muted text-left"><tr><th className="py-1">Assumption</th>{SCENARIOS.map((k) => <th key={k} className={k === scenario ? "text-terra" : ""}>{k}</th>)}</tr></thead>
              <tbody>
                <Row label="Check-in participants / 1,000 MAU" vals={SCENARIOS.map((k) => String(econ[k].assumptions.checkin_participants_per_1000))} />
                <Row label="Verified check-ins / participant / month" vals={SCENARIOS.map((k) => String(econ[k].assumptions.verified_checkins_per_participant))} />
                <Row label="Sponsor match per verified check-in" vals={SCENARIOS.map((k) => rm(econ[k].assumptions.sponsor_match_rm_per_verified_checkin))} />
                <Row label="Premium buyers / 1,000 MAU" vals={SCENARIOS.map((k) => String(econ[k].assumptions.premium_buyers_per_1000))} />
                <Row label="Average premium price" vals={SCENARIOS.map((k) => rm(econ[k].assumptions.premium_price_rm))} />
                <Row label="Verified check-ins / 1,000 MAU" vals={SCENARIOS.map((k) => econ[k].verified_checkins_per_1000_mau.toLocaleString())} bold />
                <Row label="Sponsor matching (RM)" vals={SCENARIOS.map((k) => rm(econ[k].sponsor_match_rm, 0))} />
                <Row label="Premium revenue (RM)" vals={SCENARIOS.map((k) => rm(econ[k].premium_rm, 0))} />
                <Row label="Gross funds / 1,000 MAU" vals={SCENARIOS.map((k) => rm(econ[k].gross_funds_rm_per_1000_mau, 0))} bold />
                <Row label="Net margin after gateway fees" vals={SCENARIOS.map((k) => (econ[k].net_margin_after_gateway_fees * 100).toFixed(2) + "%")} bold />
              </tbody>
            </table>
          </div>
          <div>
            <div className="text-sm font-semibold text-forest mb-2">Gross monthly funds per 1,000 MAU</div>
            {SCENARIOS.map((k) => {
              const e = econ[k];
              return (
                <div key={k} className="mb-3">
                  <div className="flex justify-between text-xs mb-1"><span className={k === scenario ? "font-bold text-terra" : ""}>{k}</span><span>{rm(e.gross_funds_rm_per_1000_mau, 0)}</span></div>
                  <div className="h-6 flex rounded-lg overflow-hidden bg-cream-2" style={{ width: (e.gross_funds_rm_per_1000_mau / maxGross) * 100 + "%" }}>
                    <div className="bg-forest h-full" style={{ width: (e.sponsor_match_rm / e.gross_funds_rm_per_1000_mau) * 100 + "%" }} title="Sponsor matching" />
                    <div className="bg-terra h-full" style={{ width: (e.premium_rm / e.gross_funds_rm_per_1000_mau) * 100 + "%" }} title="Premium" />
                  </div>
                </div>
              );
            })}
            <div className="text-xs text-muted flex gap-4"><span><i className="inline-block w-3 h-3 bg-forest rounded-sm mr-1" />Sponsor matching</span><span><i className="inline-block w-3 h-3 bg-terra rounded-sm mr-1" />Premium add-ons</span></div>
            <img src="./figures/unit_economics_sensitivity.png" alt="Unit economics sensitivity chart from the notebook" className="mt-4 rounded-xl border border-sand w-full" loading="lazy" />
          </div>
        </div>
      </section>

      <section className="card p-5">
        <h2 className="font-display text-2xl text-forest">Why it costs ~US$0 per month</h2>
        <div className="grid gap-3 md:grid-cols-3 mt-3 text-sm">
          <div className="rounded-xl bg-cream p-4"><b>Static front-end</b><p className="text-muted mt-1">Vite build of HTML/CSS/JS plus ~360 KB of JSON models. Free tiers of GitHub Pages / Cloudflare Pages cover this comfortably.</p></div>
          <div className="rounded-xl bg-cream p-4"><b>On-device inference</b><p className="text-muted mt-1">Long-wait scoring, fraud guard, photo metrics and card rendering all run in the visitor's browser. No GPU, no inference server.</p></div>
          <div className="rounded-xl bg-cream p-4"><b>Local-first data</b><p className="text-muted mt-1">Check-ins and photo hashes stay in the browser's localStorage in this prototype, so there is no database bill and photos never leave the device.</p></div>
        </div>
        <p className="text-xs text-muted mt-3">A production launch with cross-device accounts, sponsor invoicing and payouts would add modest backend costs (managed database/auth free tiers, payment fees); the core experience itself needs none.</p>
      </section>
    </div>
  );
}

function FlowNode({ icon, title, text, sim, accent }: { icon: React.ReactNode; title: string; text: string; sim?: boolean; accent?: boolean }) {
  return (
    <div className={"rounded-xl border p-4 flex flex-col gap-1 " + (accent ? "bg-forest text-white border-forest" : "bg-cream border-sand")}>
      <div className={accent ? "text-[#f2b27a]" : "text-terra"}>{icon}</div>
      <div className="font-semibold">{title}</div>
      <div className={"text-xs " + (accent ? "text-white/80" : "text-muted")}>{text}</div>
      {sim && <span className="chip sim-badge self-start mt-1">Simulated Sandbox</span>}
    </div>
  );
}
function Arrow() { return <div className="hidden md:flex items-center justify-center text-terra"><ArrowRight /></div>; }
function Kpi({ label, value, sub, good }: { label: string; value: string; sub: string; good?: boolean }) {
  return <div className={"rounded-xl p-4 border " + (good ? "bg-forest/5 border-forest/20" : "bg-cream border-sand")}><div className="text-xs text-muted font-semibold">{label}</div><div className="text-2xl font-bold mt-1">{value}</div><div className="text-[11px] text-muted mt-1">{sub}</div></div>;
}
function Row({ label, vals, bold }: { label: string; vals: string[]; bold?: boolean }) {
  return <tr className="border-t border-sand/60"><td className={"py-1.5 " + (bold ? "font-semibold" : "")}>{label}</td>{vals.map((v, i) => <td key={i} className={bold ? "font-semibold" : ""}>{v}</td>)}</tr>;
}
