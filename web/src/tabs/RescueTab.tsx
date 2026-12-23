import { useMemo, useState } from "react";
import { Search, Sparkles, ExternalLink } from "lucide-react";
import type { LoadedAssets, CatalogPet } from "../ml/assets";
import { buildFeatureMap, textStats, type ListingInput } from "../ml/features";
import { predictLongWait } from "../ml/lgbmEval";
import { allocateCatalog, POLICY_BACKTEST, PREVALENCE, riskTier, TIER_COLORS, urgencyBoost, type RiskTier } from "../ml/allocation";
import { pct, rm } from "../lib/format";

const CARE = { 1: "Yes", 2: "No", 3: "Not sure" } as Record<number, string>;
const HEALTH = { 1: "Healthy", 2: "Minor injury", 3: "Serious injury" } as Record<number, string>;

function scoreListing(assets: LoadedAssets, inp: ListingInput) {
  const t0 = performance.now();
  const fmap = buildFeatureMap(inp);
  const x = assets.longWait.features.map((k) => fmap[k]);
  const r = predictLongWait(assets.longWait, x);
  return { fmap, raw: r.probability, calibrated: r.calibrated, ms: performance.now() - t0 };
}

export default function RescueTab({ assets }: { assets: LoadedAssets }) {
  const pets = assets.catalog.pets;
  const finalScores = useMemo(() => pets.map((p) => scoreListing(assets, p.model_input).calibrated), [assets, pets]);
  const [pool, setPool] = useState(50000);
  const alloc = useMemo(() => allocateCatalog(pets, pets.map((p) => p.long_wait_risk_oof_calibrated), pool), [pets, pool]);

  return (
    <div className="space-y-6">
      <CatalogBrowser assets={assets} finalScores={finalScores} alloc={alloc} pool={pool} />
      <ScoreForm assets={assets} />
      <PolicyComparator pool={pool} setPool={setPool} />
    </div>
  );
}

function TierBadge({ tier }: { tier: RiskTier }) {
  return <span className="chip text-white" style={{ background: TIER_COLORS[tier] }}>{tier}</span>;
}

function CatalogBrowser({ assets, finalScores, alloc, pool }: { assets: LoadedAssets; finalScores: number[]; alloc: number[]; pool: number }) {
  const pets = assets.catalog.pets;
  const [q, setQ] = useState("");
  const [type, setType] = useState("all");
  const [age, setAge] = useState("all");
  const [state, setState] = useState("all");
  const [fee, setFee] = useState("all");
  const [tier, setTier] = useState("all");
  const [sort, setSort] = useState("risk_desc");
  const [open, setOpen] = useState<string | null>(null);
  const states = [...new Set(pets.map((p) => p.state))].sort();

  const rows = useMemo(() => {
    const idx = pets.map((p, i) => ({ p, i }));
    const out = idx.filter(({ p }) => {
      if (type !== "all" && p.type !== type) return false;
      if (state !== "all" && p.state !== state) return false;
      if (age === "baby" && p.age_months > 4) return false;
      if (age === "young" && (p.age_months < 5 || p.age_months > 12)) return false;
      if (age === "adult" && (p.age_months < 13 || p.age_months > 83)) return false;
      if (age === "senior" && p.age_months < 84) return false;
      if (fee === "free" && p.fee_rm !== 0) return false;
      if (fee === "low" && (p.fee_rm < 1 || p.fee_rm > 50)) return false;
      if (fee === "high" && p.fee_rm < 51) return false;
      if (tier !== "all" && riskTier(p.long_wait_risk_oof_calibrated) !== tier) return false;
      if (q && !(p.demo_id + " " + p.breed + " " + (p.breed2 ?? "") + " " + p.state).toLowerCase().includes(q.toLowerCase())) return false;
      return true;
    });
    const cmp: Record<string, (a: typeof out[0], b: typeof out[0]) => number> = {
      risk_desc: (a, b) => b.p.long_wait_risk_oof_calibrated - a.p.long_wait_risk_oof_calibrated, risk_asc: (a, b) => a.p.long_wait_risk_oof_calibrated - b.p.long_wait_risk_oof_calibrated,
      age_desc: (a, b) => b.p.age_months - a.p.age_months, age_asc: (a, b) => a.p.age_months - b.p.age_months,
      fee_desc: (a, b) => b.p.fee_rm - a.p.fee_rm, alloc_desc: (a, b) => alloc[b.i] - alloc[a.i],
      id: (a, b) => a.p.demo_id.localeCompare(b.p.demo_id),
    };
    return out.sort(cmp[sort]);
  }, [pets, q, type, age, state, fee, tier, sort, alloc]);

  const funded = alloc.filter((a) => a > 0).length;
  return (
    <section className="card p-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="font-display text-2xl text-forest">Rescue Pool · Shelter Profiles</h2>
          <p className="text-sm text-muted mt-1">{pets.length} attributed listings from the official starter dataset. Risk = out-of-fold calibrated P(not adopted after 100 days); the model never saw each pet's rescuer.</p>
        </div>
        <div className="text-sm text-right"><div className="text-xs text-muted">Demo pool</div><div className="font-bold text-forest">{rm(pool, 0)} → {funded} listings funded</div></div>
      </div>
      <div className="grid gap-2 grid-cols-2 md:grid-cols-4 lg:grid-cols-7 mt-4">
        <div className="relative col-span-2 md:col-span-1"><Search size={14} className="absolute left-2 top-3 text-muted" /><input className="input pl-7" placeholder="Search" value={q} onChange={(e) => setQ(e.target.value)} /></div>
        <select className="input" value={type} onChange={(e) => setType(e.target.value)}><option value="all">Dogs & cats</option><option value="Dog">Dogs</option><option value="Cat">Cats</option></select>
        <select className="input" value={age} onChange={(e) => setAge(e.target.value)}><option value="all">All ages</option><option value="baby">≤ 4 months</option><option value="young">5–12 months</option><option value="adult">13–83 months</option><option value="senior">Senior ≥ 84 months</option></select>
        <select className="input" value={state} onChange={(e) => setState(e.target.value)}><option value="all">All states</option>{states.map((s) => <option key={s}>{s}</option>)}</select>
        <select className="input" value={fee} onChange={(e) => setFee(e.target.value)}><option value="all">Any fee</option><option value="free">Free</option><option value="low">RM 1–50</option><option value="high">RM 51+</option></select>
        <select className="input" value={tier} onChange={(e) => setTier(e.target.value)}><option value="all">All risk tiers</option>{(["Low", "Moderate", "High", "Very high"] as RiskTier[]).map((t) => <option key={t}>{t}</option>)}</select>
        <select className="input" value={sort} onChange={(e) => setSort(e.target.value)}><option value="risk_desc">Risk: high → low</option><option value="risk_asc">Risk: low → high</option><option value="alloc_desc">Allocated RM</option><option value="age_desc">Age: oldest</option><option value="age_asc">Age: youngest</option><option value="fee_desc">Fee: highest</option><option value="id">ID</option></select>
      </div>
      <p className="text-xs text-muted mt-2">{rows.length} of {pets.length} listings shown</p>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 mt-3">
        {rows.map(({ p, i }) => (
          <PetCard key={p.demo_id} p={p} risk={p.long_wait_risk_oof_calibrated} finalScore={finalScores[i]} alloc={alloc[i]} open={open === p.demo_id} onToggle={() => setOpen(open === p.demo_id ? null : p.demo_id)} />
        ))}
      </div>
      <p className="text-[11px] text-muted mt-4">{assets.catalog.attribution}</p>
    </section>
  );
}

function PetCard({ p, risk, finalScore, alloc, open, onToggle }: { p: CatalogPet; risk: number; finalScore: number; alloc: number; open: boolean; onToggle: () => void }) {
  const tier = riskTier(risk);
  return (
    <article className="rounded-xl border border-sand bg-white overflow-hidden flex flex-col">
      <div className="h-20 flex items-center justify-center text-4xl" style={{ background: p.type === "Dog" ? "linear-gradient(135deg,#f6e3c5,#e9c79a)" : "linear-gradient(135deg,#e3ece8,#c7d9d2)" }}>
        {p.type === "Dog" ? "🐶" : "🐱"}
      </div>
      <div className="p-3 flex-1 flex flex-col gap-1.5">
        <div className="flex justify-between items-start gap-2">
          <div><div className="font-bold">{p.demo_id} · {p.breed}</div><div className="text-xs text-muted">{p.type} · {p.age_months} mo · {p.gender} · {p.state}</div></div>
          <TierBadge tier={tier} />
        </div>
        <div>
          <div className="flex justify-between text-xs"><span className="text-muted">Long-wait risk (OOF, calibrated)</span><b>{pct(risk)}</b></div>
          <div className="h-2 bg-sand rounded-full overflow-hidden mt-1"><div className="h-full" style={{ width: pct(risk), background: TIER_COLORS[tier] }} /></div>
        </div>
        <div className="flex justify-between text-xs"><span className="text-muted">Fee</span><span>{p.fee_rm === 0 ? "Free" : rm(p.fee_rm, 0)}</span></div>
        <div className="flex justify-between text-xs"><span className="text-muted">Allocated share</span><b className={alloc > 0 ? "text-terra" : "text-muted"}>{alloc > 0 ? rm(alloc) : "not in top 20%"}</b></div>
        <button className="text-xs text-forest underline text-left mt-1" onClick={onToggle}>{open ? "Hide details" : "Details"}</button>
        {open && (
          <div className="text-xs space-y-1 border-t border-sand pt-2">
            <div>Breed 2: {p.breed2 ?? "—"} · Colors: {p.colors.join(", ") || "—"}</div>
            <div>Vaccinated: {CARE[p.vaccinated]} · Dewormed: {CARE[p.dewormed]} · Sterilized: {CARE[p.sterilized]}</div>
            <div>Health: {HEALTH[p.health]} · Quantity: {p.quantity} · Photos: {p.photo_count} · Videos: {p.video_count}</div>
            <div>Urgency boost: ×{urgencyBoost(p.health, p.quantity, p.age_months).toFixed(2)}</div>
            <div>Browser final-model score (trained on all rows): {pct(finalScore)}</div>
            <div>Actual outcome (revealed for demo only): {p.actual_long_wait ? "waited > 100 days" : "adopted within 100 days"}</div>
            {p.description_excerpt && <p className="text-muted italic">"{p.description_excerpt}{p.description_excerpt.length >= 240 ? "…" : ""}"</p>}
          </div>
        )}
      </div>
    </article>
  );
}

interface FormState {
  Type: number; Age: number; Breed1: number; mixed: boolean; Gender: number; Color1: number; Color2: number; Color3: number;
  MaturitySize: number; FurLength: number; Vaccinated: number; Dewormed: number; Sterilized: number; Health: number;
  Quantity: number; Fee: number; State: number; PhotoAmt: number; VideoAmt: number; Name: string; Description: string;
}

function ScoreForm({ assets }: { assets: LoadedAssets }) {
  const { breeds, states, colors } = assets.labels;
  const [f, setF] = useState<FormState>({
    Type: 1, Age: 36, Breed1: 307, mixed: true, Gender: 1, Color1: 1, Color2: 0, Color3: 0, MaturitySize: 2, FurLength: 1,
    Vaccinated: 1, Dewormed: 1, Sterilized: 2, Health: 1, Quantity: 1, Fee: 0, State: 41326, PhotoAmt: 1, VideoAmt: 0,
    Name: "", Description: "Adult dog, calm and gentle.",
  });
  const set = <K extends keyof FormState>(k: K, v: FormState[K]) => setF((s) => ({ ...s, [k]: v }));
  const breedOptions = breeds.filter((b) => b.type === f.Type);
  const mixedIds = breeds.filter((b) => b.name === "Mixed Breed").map((b) => b.id);

  const input: ListingInput = {
    Type: f.Type, Name: f.Name.trim() === "" ? null : f.Name, Age: f.Age, Breed1: f.Breed1,
    Breed2: f.mixed ? (mixedIds.find((id) => id !== f.Breed1) ?? 307) : 0,
    Gender: f.Gender, Color1: f.Color1, Color2: f.Color2, Color3: f.Color3, MaturitySize: f.MaturitySize, FurLength: f.FurLength,
    Vaccinated: f.Vaccinated, Dewormed: f.Dewormed, Sterilized: f.Sterilized, Health: f.Health, Quantity: f.Quantity,
    Fee: f.Fee, State: f.State, VideoAmt: f.VideoAmt, PhotoAmt: f.PhotoAmt,
    Description: f.Description.trim() === "" ? null : f.Description,
  };
  const res = scoreListing(assets, input);
  const p = res.calibrated;
  const tier = riskTier(p);
  const boost = urgencyBoost(f.Health, f.Quantity, f.Age);
  const priority = (p / PREVALENCE) * boost;
  const ts = textStats(input.Description);

  const tips: string[] = [];
  if (f.PhotoAmt === 0) tips.push("Add photos: listings without photos give adopters nothing to connect with. Aim for 3+ clear photos per pet.");
  else if (f.PhotoAmt / Math.max(f.Quantity, 1) < 2) tips.push("Add more photos per pet (currently " + (f.PhotoAmt / Math.max(f.Quantity, 1)).toFixed(1) + " per pet); photo coverage is among the model's strongest signals.");
  if (input.Description === null) tips.push("Write a description: missing descriptions reduce listing completeness.");
  else if (ts.desc_word_count < 25) tips.push("Expand the description (currently " + ts.desc_word_count + " words): describe personality, habits, and the ideal home.");
  if (input.Name === null) tips.push("Give the pet a name in the listing; named pets are easier to remember and share.");
  if (f.VideoAmt === 0) tips.push("Consider adding a short video to show temperament.");
  if (f.Sterilized !== 1) tips.push("If the pet is sterilised, mark it; if not, note whether the adopter fee can cover sterilisation.");
  if (f.Vaccinated === 3 || f.Dewormed === 3 || f.Sterilized === 3) tips.push("Replace 'Not sure' care statuses with confirmed information where possible.");
  if (f.Age >= 12) tips.push("Highlight adult/senior strengths (house-trained, calm, good with kids) — older pets wait longer on average.");
  if (tips.length === 0) tips.push("This listing is already quite complete. Keep photos fresh and share it through community channels.");

  const numField = (k: keyof FormState, label: string, min = 0, max = 999, step = 1) => (
    <div><label className="label">{label}</label><input type="number" className="input" min={min} max={max} step={step} value={f[k] as number}
      onChange={(e) => set(k, Math.max(min, Math.min(max, Number(e.target.value))) as never)} /></div>
  );
  const selField = (k: keyof FormState, label: string, opts: [number, string][]) => (
    <div><label className="label">{label}</label><select className="input" value={f[k] as number} onChange={(e) => set(k, Number(e.target.value) as never)}>{opts.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></div>
  );

  return (
    <section className="card p-5">
      <div className="flex items-center gap-2"><Sparkles className="text-terra" /><h2 className="font-display text-2xl text-forest">Score Any New Pet</h2></div>
      <p className="text-sm text-muted mt-1">Enter a brand-new listing. The 262-tree LightGBM model (<code>long_wait_model.json</code>) and its Platt calibrator run live in your browser — nothing is sent to a server.</p>
      <div className="grid gap-6 lg:grid-cols-5 mt-4">
        <div className="lg:col-span-3 grid gap-3 grid-cols-2 md:grid-cols-3">
          <div><label className="label">Type</label><select className="input" value={f.Type} onChange={(e) => { const t = Number(e.target.value); setF((s) => ({ ...s, Type: t, Breed1: breeds.find((b) => b.type === t)!.id })); }}><option value={1}>Dog</option><option value={2}>Cat</option></select></div>
          {numField("Age", "Age (months)", 0, 255)}
          <div><label className="label">Primary breed</label><select className="input" value={f.Breed1} onChange={(e) => set("Breed1", Number(e.target.value))}>{breedOptions.map((b) => <option key={b.id} value={b.id}>{b.name}</option>)}</select></div>
          <div><label className="label">Breed / mix</label><select className="input" value={f.mixed ? "mix" : "pure"} onChange={(e) => set("mixed", e.target.value === "mix")}><option value="pure">Pure breed / single breed</option><option value="mix">Mixed breed</option></select></div>
          {selField("Gender", f.Quantity > 1 ? "Gender (group)" : "Gender", [[1, "Male"], [2, "Female"], [3, "Mixed"]])}
          {selField("MaturitySize", "Size", [[1, "Small"], [2, "Medium"], [3, "Large"], [4, "Extra large"]])}
          {selField("FurLength", "Fur length", [[1, "Short"], [2, "Medium"], [3, "Long"]])}
          {selField("Color1", "Primary colour", colors.map((c) => [c.id, c.name] as [number, string]))}
          {selField("Color2", "Second colour", [[0, "None"], ...colors.map((c) => [c.id, c.name] as [number, string])])}
          {selField("Vaccinated", "Vaccinated", [[1, "Yes"], [2, "No"], [3, "Not sure"]])}
          {selField("Dewormed", "Dewormed", [[1, "Yes"], [2, "No"], [3, "Not sure"]])}
          {selField("Sterilized", "Sterilized", [[1, "Yes"], [2, "No"], [3, "Not sure"]])}
          {selField("Health", "Health", [[1, "Healthy"], [2, "Minor injury"], [3, "Serious injury"]])}
          {numField("Quantity", "Quantity (pets in listing)", 1, 20)}
          {numField("Fee", "Adoption fee (RM)", 0, 3000)}
          <div><label className="label">State</label><select className="input" value={f.State} onChange={(e) => set("State", Number(e.target.value))}>{states.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}</select></div>
          {numField("PhotoAmt", "Photo count", 0, 30)}
          {numField("VideoAmt", "Video count", 0, 10)}
          <div><label className="label">Pet name (blank = unnamed)</label><input className="input" value={f.Name} onChange={(e) => set("Name", e.target.value)} /></div>
          <div className="col-span-2 md:col-span-3"><label className="label">Description</label><textarea className="input min-h-24" value={f.Description} onChange={(e) => set("Description", e.target.value)} /></div>
        </div>
        <div className="lg:col-span-2 space-y-3">
          <div className="rounded-2xl p-5 text-white" style={{ background: "linear-gradient(135deg,#1F4E46,#2E6B60)" }}>
            <div className="text-xs uppercase tracking-wide opacity-80">Calibrated long-wait probability</div>
            <div className="text-5xl font-bold mt-1">{pct(p)}</div>
            <div className="mt-2 flex items-center gap-2"><TierBadge tier={tier} /><span className="text-xs opacity-80">raw model output {pct(res.raw)}</span></div>
            <div className="h-2 bg-white/20 rounded-full mt-3 overflow-hidden"><div className="h-full bg-[#f2b27a]" style={{ width: pct(p) }} /></div>
            <div className="text-[11px] opacity-75 mt-1">Dataset base rate: {pct(PREVALENCE)} of listings waited &gt; 100 days.</div>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-xl bg-cream p-3"><div className="text-xs text-muted">Allocation priority multiplier</div><div className="text-2xl font-bold text-terra">×{priority.toFixed(2)}</div><div className="text-[11px] text-muted">risk ÷ base rate × urgency ×{boost.toFixed(2)}</div></div>
            <div className="rounded-xl bg-cream p-3"><div className="text-xs text-muted">Inference time</div><div className="text-2xl font-bold text-forest">{res.ms.toFixed(1)} ms</div><div className="text-[11px] text-muted">features + 262 trees + Platt</div></div>
          </div>
          <div className="rounded-xl border border-sand p-4">
            <div className="font-semibold text-forest mb-1">Listing tips</div>
            <ul className="text-sm list-disc pl-4 space-y-1">{tips.map((t) => <li key={t}>{t}</li>)}</ul>
            <p className="text-[11px] text-muted mt-2">Tips are practical listing-quality suggestions based on which inputs the model uses; they are not guaranteed causal effects on adoption.</p>
          </div>
          <details className="text-xs">
            <summary className="cursor-pointer font-semibold text-forest">Show the 47 model features computed for this input</summary>
            <div className="grid grid-cols-2 gap-1 mt-2">{assets.longWait.features.map((k) => <div key={k} className="flex justify-between border-b border-sand/60 py-0.5"><span className="text-muted">{k}</span><span className="font-mono">{Number.isFinite(res.fmap[k]) ? +res.fmap[k].toFixed(4) : "NaN"}</span></div>)}</div>
          </details>
        </div>
      </div>
    </section>
  );
}

function PolicyComparator({ pool, setPool }: { pool: number; setPool: (v: number) => void }) {
  const max = Math.max(...POLICY_BACKTEST.map((p) => p.share));
  return (
    <section className="card p-5">
      <h2 className="font-display text-2xl text-forest">Allocation Policy Comparator</h2>
      <p className="text-sm text-muted mt-1">Backtest on all 14,993 starter listings using out-of-fold risks: share of a monthly pool that reaches pets which actually waited &gt; 100 days. Each policy funds the same number of listings (top 20%).</p>
      <div className="mt-4">
        <label className="label">Monthly Rescue Pool: <b className="text-terra">{rm(pool, 0)}</b></label>
        <input type="range" min={10000} max={100000} step={1000} value={pool} onChange={(e) => setPool(Number(e.target.value))} className="w-full" />
        <div className="flex justify-between text-[11px] text-muted"><span>RM 10k</span><span>RM 100k</span></div>
      </div>
      <div className="space-y-4 mt-4">
        {POLICY_BACKTEST.map((p) => (
          <div key={p.id}>
            <div className="flex justify-between text-sm mb-1"><span className="font-semibold">{p.id}. {p.name}</span><span><b>{pct(p.share, 2)}</b> · {rm(p.share * pool, 0)} to long-wait pets · {p.lift.toFixed(2)}× vs random</span></div>
            <div className="h-6 bg-cream-2 rounded-lg overflow-hidden"><div className="h-full rounded-lg transition-all" style={{ width: (p.share / max) * 100 + "%", background: p.color }} /></div>
            <div className="text-xs text-muted mt-0.5">{p.desc}</div>
          </div>
        ))}
      </div>
      <p className="text-xs text-muted mt-4">PawHearth's policy also limits any single rescuer to 15% of the pool (water-filling), spreading funds across more rescuers. <ExternalLink size={11} className="inline" /> Catalog cards show this demo allocation over the 120 public listings.</p>
    </section>
  );
}
