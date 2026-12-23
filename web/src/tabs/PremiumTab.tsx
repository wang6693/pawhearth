import { useEffect, useMemo, useRef, useState } from "react";
import { BookHeart, Camera, Download, ExternalLink, Lock, Unlock, X } from "lucide-react";
import type { LoadedAssets } from "../ml/assets";
import { predictLinear } from "../ml/lgbmEval";
import { analyzeCanvas, fileToCanvas, makeSampleCanvas, SAMPLE_LABELS, type PhotoMetrics, type SampleId } from "../ml/photo";
import { computeStreaks, loadLedger, type CheckinEvent } from "../ml/checkin";
import { downloadCanvas, drawCover, rm, roundRect } from "../lib/format";
import { setPremium, useLedgerVersion, usePremium } from "../store";

const TASK_LABEL: Record<string, string> = { feeding: "Feeding", walk: "Walk / Play", vaccination: "Vaccination", deworming: "Deworming", grooming: "Grooming", vet: "Vet visit" };

export default function PremiumTab({ assets }: { assets: LoadedAssets }) {
  const premium = usePremium();
  const ledgerVersion = useLedgerVersion();
  const [checkout, setCheckout] = useState<null | "yearbook" | "coach">(null);
  const [photo, setPhoto] = useState<{ canvas: HTMLCanvasElement; url: string } | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const ledger = useMemo(() => loadLedger(), [ledgerVersion]);
  const approved = ledger.events.filter((e) => e.status === "approved" && !e.simulated);

  const pickPhoto = async (f?: File) => { if (!f) return; const c = await fileToCanvas(f); setPhoto({ canvas: c, url: c.toDataURL("image/jpeg", 0.9) }); };
  const sample = (s: SampleId) => { const c = makeSampleCanvas(s); setPhoto({ canvas: c, url: c.toDataURL("image/jpeg", 0.9) }); };

  return (
    <div className="space-y-6">
      <section className="card p-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="font-display text-2xl text-forest">Premium Care Studio</h2>
          <p className="text-sm text-muted mt-1">Optional keepsakes and tools for pet owners. Every ringgit from premium add-ons goes to the Rescue Pool after payment-gateway fees.</p>
        </div>
        <div className="flex flex-wrap gap-2 items-center">
          <span className="chip sim-badge">Simulated Sandbox</span>
          <a className="btn btn-forest" href="https://www.petfinder.my/" target="_blank" rel="noopener noreferrer">Donate / adopt on PetFinder.my <ExternalLink size={14} /></a>
        </div>
      </section>

      <section className="card p-5">
        <div className="flex flex-wrap gap-4 items-center">
          <div className="w-40 aspect-[4/3] rounded-xl overflow-hidden bg-cream border border-sand flex items-center justify-center">
            {photo ? <img src={photo.url} className="w-full h-full object-cover" alt="Studio pet" /> : <Camera className="text-muted" />}
          </div>
          <div className="space-y-2">
            <div className="label">Photo used for the yearbook and photo coach</div>
            <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={(e) => pickPhoto(e.target.files?.[0])} />
            <div className="flex flex-wrap gap-2">
              <button className="btn btn-ghost" onClick={() => fileRef.current?.click()}>Upload photo</button>
              {(Object.keys(SAMPLE_LABELS) as SampleId[]).map((s) => <button key={s} className="btn btn-ghost text-sm" onClick={() => sample(s)}>{SAMPLE_LABELS[s]}</button>)}
            </div>
            <div className="text-xs text-muted">{approved.length} verified check-in{approved.length === 1 ? "" : "s"} from the Daily Care tab will appear in your yearbook.</div>
          </div>
        </div>
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        <Yearbook unlocked={premium.yearbook} onUnlock={() => setCheckout("yearbook")} photo={photo?.canvas ?? null} events={approved} />
        <PhotoCoach assets={assets} unlocked={premium.coach} onUnlock={() => setCheckout("coach")} canvas={photo?.canvas ?? null} />
      </div>

      {checkout && <CheckoutModal product={checkout} onClose={() => setCheckout(null)} onDone={() => { setPremium({ [checkout]: true }); setCheckout(null); }} />}
    </div>
  );
}

// ------------------------------------------------------------------ Yearbook
function Yearbook({ unlocked, onUnlock, photo, events }: { unlocked: boolean; onUnlock: () => void; photo: HTMLCanvasElement | null; events: CheckinEvent[] }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [petName, setPetName] = useState(() => localStorage.getItem("pawhearth.petName") || "Mochi");
  const [style, setStyle] = useState<"yearbook" | "milestone">("yearbook");
  const streaks = computeStreaks(events);

  useEffect(() => {
    const c = canvasRef.current; if (!c) return;
    if (style === "yearbook") drawYearbook(c, petName, photo, events, streaks);
    else drawMilestone(c, petName, photo, events, streaks);
  }, [petName, photo, events, style, streaks.current, streaks.best]);

  return (
    <section className="card p-5 flex flex-col">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2"><BookHeart className="text-terra" /><h3 className="font-display text-xl text-forest">Pet Care Yearbook & Milestone Card</h3></div>
        {unlocked ? <span className="chip bg-forest/10 text-forest"><Unlock size={12} />Unlocked (simulated)</span> : <span className="chip bg-cream-2 text-muted"><Lock size={12} />RM 12 · ~US$2.70</span>}
      </div>
      <p className="text-sm text-muted mt-1">A high-resolution keepsake generated on your device from your logged check-ins and photo.</p>
      <div className="flex flex-wrap gap-2 mt-3">
        <input className="input max-w-40" value={petName} onChange={(e) => setPetName(e.target.value)} maxLength={24} />
        <button className={"btn " + (style === "yearbook" ? "btn-forest" : "btn-ghost")} onClick={() => setStyle("yearbook")}>Yearbook</button>
        <button className={"btn " + (style === "milestone" ? "btn-forest" : "btn-ghost")} onClick={() => setStyle("milestone")}>Milestone card</button>
      </div>
      <div className="relative mt-3 rounded-xl overflow-hidden border border-sand bg-cream">
        <canvas ref={canvasRef} className="w-full h-auto block" />
        {!unlocked && (
          <div className="absolute inset-0 backdrop-blur-[2px] bg-white/30 flex flex-col items-center justify-center gap-2">
            <div className="text-5xl font-display text-forest/30 rotate-[-18deg] select-none">PREVIEW</div>
            <button className="btn btn-primary" onClick={onUnlock}><Lock size={15} />Unlock for RM 12 (simulated)</button>
          </div>
        )}
      </div>
      <button className="btn btn-forest mt-3 self-start" disabled={!unlocked} onClick={() => canvasRef.current && downloadCanvas(canvasRef.current, "pawhearth-" + style + "-" + petName.toLowerCase().replace(/\W+/g, "-") + ".png")}>
        <Download size={16} />Download PNG {style === "yearbook" ? "(1600×2200)" : "(1800×1200)"}
      </button>
    </section>
  );
}

function careCounts(events: CheckinEvent[]) {
  const m: Record<string, number> = {};
  for (const e of events) m[e.task] = (m[e.task] || 0) + 1;
  return m;
}

function drawYearbook(c: HTMLCanvasElement, name: string, photo: HTMLCanvasElement | null, events: CheckinEvent[], streaks: { current: number; best: number; activeDays: number }) {
  const W = 1600, H = 2200; c.width = W; c.height = H;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#FAF7F2"; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#C85A32"; ctx.fillRect(0, 0, W, 40);
  ctx.fillStyle = "#1F4E46"; ctx.font = "700 64px Georgia, serif"; ctx.fillText("PawHearth", 110, 170);
  ctx.fillStyle = "#6F655C"; ctx.font = "400 40px sans-serif"; ctx.fillText("Pet Care Yearbook · " + new Date().getFullYear(), 110, 230);
  ctx.save(); roundRect(ctx, 110, 290, 1380, 900, 48); ctx.clip();
  if (photo) drawCover(ctx, photo, 110, 290, 1380, 900);
  else { ctx.fillStyle = "#F3ECE2"; ctx.fillRect(110, 290, 1380, 900); ctx.fillStyle = "#b8a99a"; ctx.font = "400 60px sans-serif"; ctx.fillText("Add a photo in the studio", 520, 760); }
  ctx.restore();
  ctx.fillStyle = "#2B2622"; ctx.font = "700 120px Georgia, serif"; ctx.fillText(name, 110, 1340);
  const counts = careCounts(events);
  const stats: [string, string][] = [
    ["Verified check-ins", String(events.length)], ["Active days", String(streaks.activeDays)],
    ["Best streak", streaks.best + (streaks.best === 1 ? " day" : " days")], ["Sponsor matches", rm(events.reduce((s, e) => s + e.sponsorRm, 0))],
  ];
  stats.forEach(([k, v], i) => {
    const x = 110 + (i % 4) * 350, y = 1400;
    ctx.fillStyle = "#fff"; roundRect(ctx, x, y, 320, 210, 28); ctx.fill(); ctx.strokeStyle = "#E8DCCB"; ctx.lineWidth = 3; ctx.stroke();
    ctx.fillStyle = "#6F655C"; ctx.font = "600 32px sans-serif"; ctx.fillText(k, x + 28, y + 64);
    ctx.fillStyle = "#1F4E46"; ctx.font = "700 64px sans-serif"; ctx.fillText(v, x + 28, y + 150);
  });
  ctx.fillStyle = "#1F4E46"; ctx.font = "700 52px Georgia, serif"; ctx.fillText("Care moments", 110, 1710);
  const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const maxC = Math.max(1, ...entries.map((e) => e[1]));
  if (entries.length === 0) { ctx.fillStyle = "#6F655C"; ctx.font = "400 38px sans-serif"; ctx.fillText("No verified check-ins yet — log some in the Daily Care tab.", 110, 1780); }
  entries.slice(0, 6).forEach(([k, v], i) => {
    const y = 1760 + i * 60;
    ctx.fillStyle = "#2B2622"; ctx.font = "500 36px sans-serif"; ctx.fillText(TASK_LABEL[k] ?? k, 110, y + 32);
    ctx.fillStyle = "#F3ECE2"; roundRect(ctx, 420, y, 900, 40, 20); ctx.fill();
    ctx.fillStyle = "#C85A32"; roundRect(ctx, 420, y, Math.max(40, 900 * v / maxC), 40, 20); ctx.fill();
    ctx.fillStyle = "#2B2622"; ctx.font = "700 32px sans-serif"; ctx.fillText(String(v), 1350, y + 32);
  });
  ctx.fillStyle = "#8a5a00"; ctx.font = "600 30px sans-serif"; ctx.fillText("Simulated sandbox keepsake · sponsor matches are demo amounts", 110, 2150);
}

function drawMilestone(c: HTMLCanvasElement, name: string, photo: HTMLCanvasElement | null, events: CheckinEvent[], streaks: { current: number; best: number; activeDays: number }) {
  const W = 1800, H = 1200; c.width = W; c.height = H;
  const ctx = c.getContext("2d")!;
  const g = ctx.createLinearGradient(0, 0, W, H); g.addColorStop(0, "#1F4E46"); g.addColorStop(1, "#2E6B60");
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  ctx.save(); ctx.beginPath(); ctx.arc(560, 600, 400, 0, Math.PI * 2); ctx.clip();
  if (photo) drawCover(ctx, photo, 160, 200, 800, 800); else { ctx.fillStyle = "#F3ECE2"; ctx.fillRect(160, 200, 800, 800); }
  ctx.restore();
  ctx.strokeStyle = "#f2b27a"; ctx.lineWidth = 18; ctx.beginPath(); ctx.arc(560, 600, 410, 0, Math.PI * 2); ctx.stroke();
  ctx.fillStyle = "#f2b27a"; ctx.font = "700 48px sans-serif"; ctx.fillText("MILESTONE", 1060, 300);
  ctx.fillStyle = "#fff"; ctx.font = "700 130px Georgia, serif"; ctx.fillText(streaks.best + (streaks.best === 1 ? " day" : " days"), 1060, 450);
  ctx.font = "400 56px Georgia, serif"; ctx.fillText("best care streak with " + name, 1060, 530);
  ctx.font = "400 44px sans-serif"; ctx.fillStyle = "#F3ECE2";
  ctx.fillText(events.length + (events.length === 1 ? " verified care check-in" : " verified care check-ins"), 1060, 660);
  ctx.fillText(streaks.activeDays + (streaks.activeDays === 1 ? " active care day" : " active care days"), 1060, 730);
  ctx.fillText(rm(events.reduce((s, e) => s + e.sponsorRm, 0)) + " simulated sponsor matches", 1060, 800);
  ctx.fillStyle = "#f2b27a"; ctx.font = "700 40px sans-serif"; ctx.fillText("PawHearth · supporting", 1060, 940);
  ctx.fillText("PetFinder.my shelter pets", 1060, 995);
}

// ------------------------------------------------------------------ Photo coach
const BLUR_THRESHOLD = 60;     // Laplacian variance below this => likely blurry (heuristic)
const DARK_THRESHOLD = 70;     // mean luma
const BRIGHT_THRESHOLD = 200;

function PhotoCoach({ assets, unlocked, onUnlock, canvas }: { assets: LoadedAssets; unlocked: boolean; onUnlock: () => void; canvas: HTMLCanvasElement | null }) {
  const model = assets.pawpularity;
  const [attrs, setAttrs] = useState<Record<string, number>>({ "Subject Focus": 0, Eyes: 1, Face: 1, Near: 1, Action: 0, Accessory: 0, Group: 0, Collage: 0, Human: 0, Occlusion: 0, Info: 0, Blur: 0 });
  const metrics: PhotoMetrics | null = useMemo(() => (canvas ? analyzeCanvas(canvas) : null), [canvas]);
  const vec = model.features.map((f) => attrs[f] ?? 0);
  const pred = predictLinear(model, vec);
  const effects = model.attribute_effects ?? [];

  const audit: { label: string; ok: boolean; detail: string }[] = [];
  if (metrics) {
    audit.push({ label: "Sharpness", ok: metrics.sharpness >= BLUR_THRESHOLD, detail: "Laplacian variance " + metrics.sharpness.toFixed(0) + (metrics.sharpness >= BLUR_THRESHOLD ? " · looks sharp" : " · possibly blurry, hold steady or tap to focus") });
    audit.push({ label: "Lighting", ok: metrics.brightness >= DARK_THRESHOLD && metrics.brightness <= BRIGHT_THRESHOLD, detail: "mean brightness " + metrics.brightness.toFixed(0) + "/255" + (metrics.brightness < DARK_THRESHOLD ? " · too dark, face a window" : metrics.brightness > BRIGHT_THRESHOLD ? " · overexposed" : " · good") });
    audit.push({ label: "Contrast", ok: metrics.contrast >= 30, detail: "luma std-dev " + metrics.contrast.toFixed(1) + (metrics.contrast < 30 ? " · flat, try brighter light" : " · good") });
    const ar = metrics.aspectRatio;
    audit.push({ label: "Framing / aspect", ok: ar >= 0.7 && ar <= 1.6, detail: ar.toFixed(2) + " (" + metrics.width + "×" + metrics.height + ")" + (ar >= 0.7 && ar <= 1.6 ? " · suits square & feed crops" : " · extreme crop; centre the pet") });
    audit.push({ label: "Clipping", ok: metrics.clipDarkShare < 0.25 && metrics.clipBrightShare < 0.15, detail: (metrics.clipDarkShare * 100).toFixed(1) + "% near-black, " + (metrics.clipBrightShare * 100).toFixed(1) + "% near-white pixels" });
  }

  const suggestions = effects.map((e) => {
    const cur = attrs[e.attribute] ?? 0;
    const alt = { ...attrs, [e.attribute]: cur ? 0 : 1 };
    const lift = predictLinear(model, model.features.map((f) => alt[f] ?? 0)) - pred;
    return { ...e, cur, lift };
  }).filter((s) => s.lift > 0.05).sort((a, b) => b.lift - a.lift).slice(0, 4);

  return (
    <section className="card p-5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2"><Camera className="text-terra" /><h3 className="font-display text-xl text-forest">AI Photo Coach</h3></div>
        {unlocked ? <span className="chip bg-forest/10 text-forest"><Unlock size={12} />Unlocked (simulated)</span> : <span className="chip bg-cream-2 text-muted"><Lock size={12} />RM 9 · ~US$2.00</span>}
      </div>
      <p className="text-sm text-muted mt-1">Free preview: real canvas audit of blur, lighting and framing. Full report adds the Pawpularity attribute checklist.</p>
      {!metrics ? <p className="text-sm text-muted mt-4 rounded-xl bg-cream p-4">Choose or upload a photo above to run the audit.</p> : (
        <ul className="mt-3 space-y-1.5 text-sm">
          {audit.map((a) => <li key={a.label} className="flex gap-2"><span>{a.ok ? "✅" : "⚠️"}</span><span><b>{a.label}:</b> {a.detail}</span></li>)}
          {metrics && <li className="text-xs text-muted">dHash {metrics.dhash} · analysed in {metrics.analysisMs.toFixed(1)} ms</li>}
        </ul>
      )}
      <div className="relative mt-4 rounded-xl border border-sand p-4">
        <div className="font-semibold text-forest">Pawpularity attribute checklist</div>
        <p className="text-xs text-muted mt-1">Tick what describes the photo. Predictions come from the ridge model in <code>pawpularity_coach.json</code>.</p>
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5 mt-2 text-sm">
          {model.features.map((f) => (
            <label key={f} className="flex items-center gap-2"><input type="checkbox" checked={!!attrs[f]} onChange={(e) => setAttrs({ ...attrs, [f]: e.target.checked ? 1 : 0 })} />{f}</label>
          ))}
        </div>
        {metrics && <button className="btn btn-ghost text-xs mt-2" onClick={() => setAttrs({ ...attrs, Blur: metrics.sharpness < BLUR_THRESHOLD ? 1 : 0 })}>Set "Blur" from measured sharpness</button>}
        <div className="mt-3 text-sm">Attribute-model score: <b>{pred.toFixed(1)}</b> / 100 <span className="text-muted">(dataset mean ≈ 38.0)</span></div>
        <ul className="text-sm list-disc pl-5 mt-2 space-y-1">
          {suggestions.map((s) => <li key={s.attribute}>{s.cur ? "Currently ticked — unticking" : "Currently unticked — ticking"} "{s.attribute}": {s.coach_tip} <span className="text-muted">(associated change {s.lift > 0 ? "+" : ""}{s.lift.toFixed(2)} pts)</span></li>)}
          {suggestions.length === 0 && <li>No attribute change is associated with a higher score for this combination.</li>}
        </ul>
        <p className="text-xs mt-3 rounded-lg bg-amber-50 border border-amber-200 p-2 text-amber-900"><b>Honest limitation:</b> the 12 Pawpularity metadata attributes explain almost none of the variance in photo popularity (5-fold CV R² = 0.00038 for ridge, versus −0.00018 for predicting the mean). Treat these as gentle, observational suggestions — not causal guarantees.</p>
        {!unlocked && (
          <div className="absolute inset-0 backdrop-blur-[3px] bg-white/40 rounded-xl flex flex-col items-center justify-center gap-2">
            <button className="btn btn-primary" onClick={onUnlock}><Lock size={15} />Unlock full coach report · RM 9 (simulated)</button>
          </div>
        )}
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ checkout
function CheckoutModal({ product, onClose, onDone }: { product: "yearbook" | "coach"; onClose: () => void; onDone: () => void }) {
  const [paying, setPaying] = useState(false);
  const price = product === "yearbook" ? 12 : 9;
  const title = product === "yearbook" ? "Pet Care Yearbook & Milestone Card" : "AI Photo Coach — full report";
  return (
    <div className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4" onClick={onClose}>
      <div className="card max-w-md w-full p-6 relative" onClick={(e) => e.stopPropagation()}>
        <button className="absolute right-3 top-3 text-muted" onClick={onClose} aria-label="Close"><X /></button>
        <span className="chip sim-badge">Simulated Demo Checkout — No Real Charge</span>
        <h3 className="font-display text-2xl text-forest mt-3">{title}</h3>
        <div className="mt-3 rounded-xl bg-cream p-4 text-sm space-y-1">
          <div className="flex justify-between"><span>Price</span><b>{rm(price)} (~US${(price / 4.5).toFixed(2)})</b></div>
          <div className="flex justify-between text-muted"><span>Gateway fee (3% + RM 1, illustrative)</span><span>{rm(0.03 * price + 1)}</span></div>
          <div className="flex justify-between"><span>To Rescue Pool</span><b className="text-forest">{rm(price - 0.03 * price - 1)}</b></div>
        </div>
        <div className="mt-3 space-y-2">
          <input className="input" placeholder="Card number (demo — do not enter a real card)" disabled value="4242 4242 4242 4242" readOnly />
          <div className="grid grid-cols-2 gap-2"><input className="input" disabled value="12 / 30" readOnly /><input className="input" disabled value="•••" readOnly /></div>
        </div>
        <button className="btn btn-primary w-full mt-4" disabled={paying} onClick={() => { setPaying(true); setTimeout(onDone, 700); }}>{paying ? "Processing simulated payment…" : "Complete simulated purchase"}</button>
        <p className="text-xs text-muted mt-3">No payment details are collected or transmitted. Real deployment would use a licensed Malaysian payment gateway with proceeds settled to PetFinder.my. You can also support animals directly: <a className="text-terra underline" href="https://www.petfinder.my/" target="_blank" rel="noopener noreferrer">petfinder.my</a>.</p>
      </div>
    </div>
  );
}
