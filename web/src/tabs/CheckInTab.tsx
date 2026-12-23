import { useEffect, useMemo, useRef, useState } from "react";
import { Camera, CheckCircle2, Download, Flame, ShieldAlert, ShieldCheck, Upload, Bot, RotateCcw, XCircle, Clock } from "lucide-react";
import type { LoadedAssets } from "../ml/assets";
import { fraudThreshold } from "../ml/assets";
import { predictLongWait } from "../ml/lgbmEval";
import { analyzeCanvas, fileToCanvas, hammingHex, makeSampleCanvas, SAMPLE_LABELS, type PhotoMetrics, type SampleId } from "../ml/photo";
import {
  ACCOUNT, DEVICE, buildFraudFeatures, withDemoHistory, computeStreaks, loadLedger, saveLedger, type CheckinEvent, type Ledger, type TaskId,
} from "../ml/checkin";
import { downloadCanvas, drawCover, rm, roundRect } from "../lib/format";
import { notifyLedgerChanged } from "../store";

const TASKS: { id: TaskId; label: string; emoji: string }[] = [
  { id: "feeding", label: "Feeding", emoji: "🥣" },
  { id: "walk", label: "Walk / Play", emoji: "🦮" },
  { id: "vaccination", label: "Vaccination", emoji: "💉" },
  { id: "deworming", label: "Deworming", emoji: "💊" },
  { id: "grooming", label: "Grooming", emoji: "🛁" },
  { id: "vet", label: "Vet Visit", emoji: "🩺" },
];

export const SPONSOR_MATCH_RM = 1.5;
const DUP_NEAR = 6; // dHash Hamming distance <= 6 => near-duplicate

type AttackMode = "none" | "burst" | "recycled" | "regular";

interface PhotoState {
  canvas: HTMLCanvasElement;
  url: string;
  metrics: PhotoMetrics;
  selectedAt: number;
  label: string;
}

interface Verdict {
  event: CheckinEvent;
  features: Record<string, number>;
  vector: number[];
  botProb: number;
  threshold: number;
  decision: "approved" | "review" | "rejected";
  reasons: string[];
  dupMinDist: number;
  inferMs: number;
  photo: PhotoState | null;
  mode: AttackMode;
  streakAfter: number;
  /** Genuine owner submitted very fast (<12 s) and was flagged ONLY because of that speed: soft hold instead of a hard reject. */
  softHold?: { delayS: number; counterfactualProb: number; resolved?: boolean };
}

function uid() { return Math.random().toString(36).slice(2, 10) + Date.now().toString(36); }

function flipHash(hex: string, k: number, seed: number): string {
  const bits = hex.split("").map((h) => parseInt(h, 16).toString(2).padStart(4, "0")).join("").split("");
  let s = seed;
  const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; };
  const idx = new Set<number>();
  while (idx.size < k) idx.add(Math.floor(rnd() * 64));
  idx.forEach((i) => { bits[i] = bits[i] === "1" ? "0" : "1"; });
  let out = "";
  for (let i = 0; i < 64; i += 4) out += parseInt(bits.slice(i, i + 4).join(""), 2).toString(16);
  return out;
}
function randomHash(seed: number): string {
  let s = seed, out = "";
  for (let i = 0; i < 16; i++) { s = (s * 1103515245 + 12345) % 2147483648; out += Math.floor((s / 2147483648) * 16).toString(16); }
  return out;
}

interface BoardRow { name: string; checkins: number; you?: boolean }
const DEMO_PEERS: BoardRow[] = [
  { name: "Aisyah & Mochi", checkins: 26 }, { name: "Wei Han & Kopi", checkins: 22 },
  { name: "Priya & Biscuit", checkins: 19 }, { name: "Daniel & Tiger", checkins: 14 },
  { name: "Siti & Oyen", checkins: 9 },
];

export default function CheckInTab({ assets }: { assets: LoadedAssets }) {
  const [ledger, setLedger] = useState<Ledger>(() => loadLedger());
  const [petName, setPetName] = useState(() => localStorage.getItem("pawhearth.petName") || "Mochi");
  const [task, setTask] = useState<TaskId>("feeding");
  const [caption, setCaption] = useState("");
  const [photo, setPhoto] = useState<PhotoState | null>(null);
  const [mode, setMode] = useState<AttackMode>("none");
  const [verdict, setVerdict] = useState<Verdict | null>(null);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const draftStart = useRef<number>(performance.now());
  const [draftAge, setDraftAge] = useState(0);
  useEffect(() => { const t = setInterval(() => setDraftAge((performance.now() - draftStart.current) / 1000), 500); return () => clearInterval(t); }, []);
  const threshold = fraudThreshold(assets.fraudGuard);

  useEffect(() => { localStorage.setItem("pawhearth.petName", petName); }, [petName]);

  const persist = (l: Ledger) => { setLedger(l); saveLedger(l); notifyLedgerChanged(); };

  const setPhotoFromCanvas = (canvas: HTMLCanvasElement, label: string) => {
    const metrics = analyzeCanvas(canvas);
    setPhoto({ canvas, url: canvas.toDataURL("image/jpeg", 0.9), metrics, selectedAt: performance.now(), label });
    setVerdict(null);
  };

  const onFile = async (f: File | undefined) => {
    if (!f) return;
    try { setPhotoFromCanvas(await fileToCanvas(f), f.name); setError(null); }
    catch { setError("Could not read that image. Please try a JPG, PNG or WebP file."); }
  };

  const streaks = useMemo(() => computeStreaks(ledger.events), [ledger]);
  const approvedReal = ledger.events.filter((e) => e.status === "approved" && !e.simulated);
  const poolRaised = approvedReal.reduce((s, e) => s + e.sponsorRm, 0);

  // duplicate info for the currently selected photo (vs. this account's past photos)
  const liveDup = useMemo(() => {
    if (!photo) return null;
    let min = 64;
    // Ignore the check-in that was just submitted with this very photo (compare against earlier check-ins only).
    const skipId = verdict && verdict.photo === photo ? verdict.event.id : null;
    const past = ledger.events.filter((e) => e.dhash && e.account === ACCOUNT && e.id !== skipId);
    for (const e of past) min = Math.min(min, hammingHex(e.dhash!, photo.metrics.dhash));
    return { min, seen: past.length > 0 };
  }, [photo, ledger, verdict]);

  function evaluate(ev: CheckinEvent, past: CheckinEvent[], created: number) {
    const t0 = performance.now();
    const fr = buildFraudFeatures({ ts: ev.ts, account: ev.account, device: ev.device, task: ev.task, dhash: ev.dhash,
      captionLen: ev.captionLen, photoDelayS: ev.photoDelayS, accountCreated: created }, past);
    const botProb = predictLongWait(assets.fraudGuard, fr.vector).probability;
    const inferMs = performance.now() - t0;
    return { fr, botProb, inferMs };
  }

  function decide(botProb: number, dupMinDist: number, hasPhoto: boolean): { decision: Verdict["decision"]; reasons: string[] } {
    const reasons: string[] = [];
    if (!hasPhoto) reasons.push("No photo attached — a check-in needs a photo to be verified.");
    if (dupMinDist === 0) reasons.push("Exact duplicate: this photo's dHash matches an earlier check-in photo.");
    else if (dupMinDist <= DUP_NEAR) reasons.push("Near-duplicate photo (dHash distance " + dupMinDist + " ≤ " + DUP_NEAR + ").");
    if (botProb >= threshold) reasons.push("Fraud-guard bot probability " + (botProb * 100).toFixed(2) + "% ≥ threshold " + (threshold * 100).toFixed(2) + "%.");
    if (!hasPhoto) return { decision: "rejected", reasons };
    if (botProb >= threshold) return { decision: "rejected", reasons };
    if (dupMinDist <= DUP_NEAR) return { decision: "review", reasons };
    return { decision: "approved", reasons: ["Photo present, not a duplicate, bot probability below threshold."] };
  }

  const SOFT_HOLD_MAX_S = 12;       // fast-submit window eligible for the friendly soft hold
  const HUMAN_PACE_S = 25;          // median genuine photo-to-submit delay in the synthetic training logs
  const [heldOriginal, setHeldOriginal] = useState<Verdict | null>(null);

  function submitReal() {
    setHeldOriginal(null);
    const now = Date.now();
    // photo_submit_delay = seconds spent on this check-in draft (activity, caption, photo) before submitting.
    const delay = Math.max(0.2, (performance.now() - draftStart.current) / 1000);
    const ev: CheckinEvent = {
      id: uid(), ts: now, account: ACCOUNT, device: DEVICE, task, dhash: photo?.metrics.dhash ?? null,
      captionLen: caption.trim().length, photoDelayS: delay, status: "approved", botProb: 0, sponsorRm: 0,
    };
    const { fr, botProb, inferMs } = evaluate(ev, ledger.events, ledger.accountCreated);
    const { decision, reasons } = decide(botProb, fr.dupMinDist, !!photo);
    ev.botProb = botProb; ev.status = decision; ev.sponsorRm = decision === "approved" ? SPONSOR_MATCH_RM : 0;

    // Soft hold: genuine (non-simulated) owner, photo present, NOT a duplicate, rejected, submitted < 12 s,
    // AND the same check-in scored with a human-paced delay would pass -> flagged purely due to speed.
    let softHold: Verdict["softHold"];
    const isDup = fr.dupMinDist <= DUP_NEAR;
    if (mode === "none" && photo && decision === "rejected" && botProb >= threshold && !isDup && delay < SOFT_HOLD_MAX_S) {
      const cf = evaluate({ ...ev, photoDelayS: HUMAN_PACE_S }, ledger.events, ledger.accountCreated);
      if (cf.botProb < threshold) softHold = { delayS: delay, counterfactualProb: cf.botProb };
    }
    // A soft-held check-in stays out of the ledger until the owner confirms (neither a rejection nor a match yet).
    if (softHold) {
      setVerdict({ event: ev, features: fr.map, vector: fr.vector, botProb, threshold, decision, reasons, dupMinDist: fr.dupMinDist,
        inferMs: inferMs + (photo?.metrics.analysisMs ?? 0), photo, mode: "none", streakAfter: streaks.current, softHold });
      return;
    }
    const next = { ...ledger, events: [...ledger.events, ev] };
    persist(next);
    draftStart.current = performance.now();
    setVerdict({ event: ev, features: fr.map, vector: fr.vector, botProb, threshold, decision, reasons, dupMinDist: fr.dupMinDist,
      inferMs: inferMs + (photo?.metrics.analysisMs ?? 0), photo, mode: "none", streakAfter: computeStreaks(next.events).current });
  }

  /** 1-click human confirmation from the soft hold: re-run the real guard on the same check-in at a human pace. */
  function confirmHuman() {
    if (!verdict?.softHold || verdict.softHold.resolved || mode !== "none") return;
    const held = verdict;
    const ev: CheckinEvent = { ...held.event, ts: Date.now(), photoDelayS: Math.max(held.event.photoDelayS, HUMAN_PACE_S) };
    const { fr, botProb, inferMs } = evaluate(ev, ledger.events, ledger.accountCreated);
    const { decision, reasons } = decide(botProb, fr.dupMinDist, !!held.photo);
    ev.botProb = botProb; ev.status = decision; ev.sponsorRm = decision === "approved" ? SPONSOR_MATCH_RM : 0;
    if (decision === "approved") { reasons.length = 0; reasons.push("Human owner confirmed after the soft hold; re-verified by the same fraud guard at a human pace."); }
    const next = { ...ledger, events: [...ledger.events, ev] };
    persist(next);
    draftStart.current = performance.now();
    setHeldOriginal(held);
    setVerdict({ event: ev, features: fr.map, vector: fr.vector, botProb, threshold, decision, reasons, dupMinDist: fr.dupMinDist,
      inferMs: inferMs + (held.photo?.metrics.analysisMs ?? 0), photo: held.photo, mode: "none",
      streakAfter: computeStreaks(next.events).current, softHold: { delayS: held.softHold!.delayS, counterfactualProb: held.softHold!.counterfactualProb, resolved: true } });
  }

  /** Inject a synthetic attack pattern (clearly labelled "simulated") and score every injected event with the real model. */
  function runAttack(kind: Exclude<AttackMode, "none">) {
    const basePhoto = photo ?? (() => { const c = makeSampleCanvas("sunny"); return { canvas: c, url: c.toDataURL(), metrics: analyzeCanvas(c), selectedAt: 0, label: "Sample A" }; })();
    const hash = basePhoto.metrics.dhash;
    const simAccount = "sim_" + kind;
    const now = Date.now();
    let events = ledger.events.filter((e) => !e.simulated);
    const created = kind === "burst" ? now - 2 * 86400000 : now - 30 * 86400000;
    const injected: CheckinEvent[] = [];
    const mk = (ts: number, dhash: string, delay: number, tk: TaskId, cap: number): CheckinEvent =>
      ({ id: uid(), ts, account: simAccount, device: "dev_" + kind, task: tk, dhash, captionLen: cap, photoDelayS: delay,
        status: "approved", botProb: 0, sponsorRm: 0, simulated: true, note: kind });
    if (kind === "burst") {
      for (let i = 0; i < 14; i++) injected.push(mk(now - (14 - i) * 9000, i % 2 ? flipHash(hash, 3, i + 1) : randomHash(i + 3), 1.2, "feeding", 6));
    } else if (kind === "recycled") {
      for (let i = 0; i < 5; i++) injected.push(mk(now - (5 - i) * 86400000 + (i * 37 - 60) * 60000, flipHash(hash, i % 3, i + 11), 12, "walk", 32));
      injected.push(mk(now, flipHash(hash, 1, 99), 10, "walk", 30));
    } else {
      // regular cadence: every 60 min with ~1 min jitter, incl. a 03:00 slot
      const start = new Date(now); start.setHours(3, 0, 0, 0);
      let t = start.getTime() - 8 * 3600000;
      const seq: number[] = [];
      while (t < now - 60000) { seq.push(t); t += 3600000 + ((seq.length * 7919) % 90 - 45) * 1000; }
      seq.forEach((ts, i) => injected.push(mk(ts, randomHash(i + 50), 2.1, "feeding", 9)));
      injected.push(mk(now, randomHash(77), 2.0, "feeding", 9));
    }
    // score sequentially, each against its own past
    const scored: CheckinEvent[] = [];
    let last: { fr: ReturnType<typeof buildFraudFeatures>; botProb: number; inferMs: number } | null = null;
    for (const ev of injected) {
      const r = evaluate(ev, [...events, ...scored], created);
      const d = decide(r.botProb, r.fr.dupMinDist, true);
      scored.push({ ...ev, botProb: r.botProb, status: d.decision });
      last = r;
    }
    events = [...events, ...scored];
    const next = { ...ledger, events };
    persist(next);
    const ev = scored[scored.length - 1];
    const d = decide(last!.botProb, last!.fr.dupMinDist, true);
    setVerdict({ event: ev, features: last!.fr.map, vector: last!.fr.vector, botProb: last!.botProb, threshold, decision: d.decision,
      reasons: d.reasons, dupMinDist: last!.fr.dupMinDist, inferMs: last!.inferMs, photo: basePhoto, mode: kind,
      streakAfter: streaks.current });
    (window as unknown as { __pawhearthLastSim?: unknown }).__pawhearthLastSim = scored.map((e) => ({ ts: e.ts, p: e.botProb, status: e.status }));
  }

  function clearSimulated() {
    persist({ ...ledger, events: ledger.events.filter((e) => !e.simulated) });
    setVerdict(null);
  }
  function loadDemoHistory() {
    // Past days' photos are different pictures: derive distinct 64-bit hashes from the current samples.
    const hashes = (["sunny", "dim", "blurry"] as const).map((v, i) => flipHash(analyzeCanvas(makeSampleCanvas(v)).dhash, 22 + i * 3, 101 + i));
    persist(withDemoHistory(ledger, hashes));
    setVerdict(null);
  }
  function resetAll() {
    if (!confirm("Reset all local check-ins on this device?")) return;
    persist({ version: 1, accountCreated: Date.now() - 14 * 86400000, events: [] });
    setVerdict(null); setPhoto(null); setHeldOriginal(null); draftStart.current = performance.now(); setDraftAge(0);
  }

  const board: BoardRow[] = useMemo(() => {
    const you = { name: "You & " + (petName || "your pet"), checkins: approvedReal.length, you: true };
    return [...DEMO_PEERS, you].sort((a, b) => b.checkins - a.checkins);
  }, [approvedReal.length, petName]);

  function downloadShareCard() {
    if (!verdict || !verdict.photo) return;
    const W = 1080, H = 1350;
    const c = document.createElement("canvas"); c.width = W; c.height = H;
    const ctx = c.getContext("2d")!;
    ctx.fillStyle = "#FAF7F2"; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#1F4E46"; ctx.fillRect(0, 0, W, 190);
    ctx.fillStyle = "#fff"; ctx.font = "700 64px Georgia, serif"; ctx.fillText("PawHearth", 70, 100);
    ctx.font = "400 30px sans-serif"; ctx.fillStyle = "#F3ECE2"; ctx.fillText("Verified Care Check-In · Impact Card", 70, 150);
    ctx.save(); roundRect(ctx, 70, 240, 940, 640, 36); ctx.clip();
    drawCover(ctx, verdict.photo.canvas, 70, 240, 940, 640); ctx.restore();
    ctx.fillStyle = "#C85A32"; roundRect(ctx, 100, 270, 330, 64, 32); ctx.fill();
    ctx.fillStyle = "#fff"; ctx.font = "700 30px sans-serif"; ctx.fillText("✓ VERIFIED", 140, 313);
    const t = TASKS.find((x) => x.id === verdict.event.task)!;
    ctx.fillStyle = "#2B2622"; ctx.font = "700 56px Georgia, serif";
    ctx.fillText(petName + " · " + t.label, 70, 970);
    ctx.font = "400 34px sans-serif"; ctx.fillStyle = "#6F655C";
    ctx.fillText(new Date(verdict.event.ts).toLocaleString("en-MY", { dateStyle: "medium", timeStyle: "short" }), 70, 1020);
    const boxes = [
      ["Streak", verdict.streakAfter + (verdict.streakAfter === 1 ? " day" : " days")],
      ["Sponsor match", "+" + rm(verdict.event.sponsorRm)],
      ["Bot probability", (verdict.botProb * 100).toFixed(2) + "%"],
    ];
    boxes.forEach(([k, v], i) => {
      const x = 70 + i * 320;
      ctx.fillStyle = "#fff"; roundRect(ctx, x, 1060, 300, 150, 24); ctx.fill();
      ctx.strokeStyle = "#E8DCCB"; ctx.lineWidth = 2; ctx.stroke();
      ctx.fillStyle = "#6F655C"; ctx.font = "600 26px sans-serif"; ctx.fillText(k, x + 24, 1110);
      ctx.fillStyle = "#1F4E46"; ctx.font = "700 44px sans-serif"; ctx.fillText(v, x + 24, 1172);
    });
    ctx.fillStyle = "#8a5a00"; ctx.font = "600 26px sans-serif";
    ctx.fillText("Simulated sandbox: sponsor match is a demo amount, no real funds moved.", 70, 1270);
    ctx.fillStyle = "#6F655C"; ctx.font = "400 24px sans-serif";
    ctx.fillText("Verified on-device · dHash " + (verdict.event.dhash ?? "-") + " · PawHearth for PetFinder.my", 70, 1310);
    downloadCanvas(c, "pawhearth-impact-" + petName.toLowerCase().replace(/\W+/g, "-") + ".png");
  }

  const recent = [...ledger.events].sort((a, b) => b.ts - a.ts).slice(0, 8);
  const simCount = ledger.events.filter((e) => e.simulated).length;

  return (
    <div className="space-y-6">
      <section className="grid gap-4 sm:grid-cols-3">
        <Stat icon={<Flame className="text-terra" />} label="Current streak" value={streaks.current + (streaks.current === 1 ? " day" : " days")} sub={"Best " + streaks.best + " · " + streaks.activeDays + " active days"} />
        <Stat icon={<CheckCircle2 className="text-forest" />} label="Verified check-ins" value={String(approvedReal.length)} sub={ledger.events.filter((e) => !e.simulated).length + " submitted"} />
        <Stat icon={<ShieldCheck className="text-forest" />} label="Simulated sponsor match → Rescue Pool" value={rm(poolRaised)} sub={"RM " + SPONSOR_MATCH_RM.toFixed(2) + " per approved check-in · Simulated Sandbox"} />
      </section>

      <div className="grid gap-6 lg:grid-cols-5">
        <section className="card p-5 lg:col-span-3 space-y-5">
          <div>
            <h2 className="font-display text-2xl text-forest">Daily Care Check-In</h2>
            <p className="text-sm text-muted mt-1">Log a care moment with a photo. Verification runs entirely in your browser: canvas photo metrics, a 64-bit dHash duplicate check and the fraud-guard GBDT.</p>
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <div>
              <label className="label">Pet name</label>
              <input className="input" value={petName} onChange={(e) => setPetName(e.target.value)} maxLength={30} />
            </div>
            <div>
              <label className="label">Caption (optional)</label>
              <input className="input" value={caption} onChange={(e) => setCaption(e.target.value)} placeholder="Breakfast done!" maxLength={140} />
            </div>
          </div>
          <div>
            <label className="label">Care activity</label>
            <div className="flex flex-wrap gap-2">
              {TASKS.map((t) => (
                <button key={t.id} onClick={() => setTask(t.id)}
                  className={"btn " + (task === t.id ? "btn-forest" : "btn-ghost")}>
                  <span>{t.emoji}</span>{t.label}
                </button>
              ))}
            </div>
          </div>
          <div>
            <label className="label">Photo proof</label>
            <div className="flex flex-col sm:flex-row gap-4">
              <div className="w-full sm:w-56 aspect-[4/3] rounded-xl border-2 border-dashed border-sand bg-cream flex items-center justify-center overflow-hidden">
                {photo ? <img src={photo.url} alt="Selected check-in" className="w-full h-full object-cover" /> :
                  <div className="text-center text-muted text-sm p-3"><Camera className="mx-auto mb-1" />No photo yet</div>}
              </div>
              <div className="flex-1 space-y-2">
                <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={(e) => onFile(e.target.files?.[0])} />
                <button className="btn btn-ghost w-full" onClick={() => fileRef.current?.click()}><Upload size={16} />Upload a photo</button>
                <div className="text-xs text-muted">Or try a built-in sample in one click:</div>
                <div className="grid gap-2">
                  {(Object.keys(SAMPLE_LABELS) as SampleId[]).map((s) => (
                    <button key={s} className="btn btn-ghost w-full justify-start text-sm" onClick={() => setPhotoFromCanvas(makeSampleCanvas(s), SAMPLE_LABELS[s])}>
                      🖼️ {SAMPLE_LABELS[s]}
                    </button>
                  ))}
                </div>
              </div>
            </div>
            {error && <p className="text-sm text-terra mt-2">{error}</p>}
          </div>

          {photo && (
            <div className="rounded-xl bg-cream p-4 text-sm">
              <div className="font-semibold text-forest mb-2">Live photo analysis (canvas, {photo.metrics.analysisMs.toFixed(1)} ms) · {photo.label}</div>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                <Metric k="Brightness" v={photo.metrics.brightness.toFixed(1) + " / 255"} />
                <Metric k="Contrast" v={photo.metrics.contrast.toFixed(1)} />
                <Metric k="Sharpness (Laplacian var.)" v={photo.metrics.sharpness.toFixed(0)} />
                <Metric k="Aspect ratio" v={photo.metrics.aspectRatio.toFixed(2)} />
                <Metric k="dHash (64-bit)" v={photo.metrics.dhash} mono />
                <Metric k="Nearest past photo" v={!liveDup?.seen ? "no history yet" : liveDup.min === 0 ? "exact duplicate" : "distance " + liveDup.min} />
              </div>
            </div>
          )}

          <p className="text-xs text-muted">Time spent on this check-in: <b>{draftAge.toFixed(0)} s</b>. The fraud guard uses it as the photo-to-submit delay: in the synthetic training logs, scripted bots submit within ~1–3 s, while genuine owners take a median of ~25 s. Demo accounts start 14 days old; “Load 7-day demo history” adds a returning owner’s past week.</p>
          <div className="flex flex-wrap gap-3">
            <button className="btn btn-primary" onClick={submitReal} disabled={mode !== "none"}>Submit check-in</button>
            <button className="btn btn-ghost" onClick={loadDemoHistory}>Load 7-day demo history</button>
            <button className="btn btn-ghost" onClick={resetAll}><RotateCcw size={15} />Reset my data</button>
          </div>
        </section>

        <section className="space-y-6 lg:col-span-2">
          <div className="card p-5">
            <div className="flex items-center gap-2 mb-1"><Bot className="text-terra" /><h3 className="font-display text-xl text-forest">Simulate Bot Attack</h3></div>
            <p className="text-xs text-muted mb-3">Injects a labelled synthetic attack history for a demo account, then scores it with the real <code>fraud_guard_gbdt.json</code>. Simulated events never earn sponsor matches.</p>
            <div className="grid gap-2">
              {([["none", "Off · genuine owner"], ["burst", "Burst script (submits seconds apart)"], ["recycled", "Recycled photo (re-uploads)"], ["regular", "Regular cadence (hourly cron)"]] as [AttackMode, string][]).map(([m, label]) => (
                <button key={m} onClick={() => { setMode(m); if (m !== "none") runAttack(m); else setVerdict(null); }}
                  className={"btn justify-start " + (mode === m ? (m === "none" ? "btn-forest" : "btn-primary") : "btn-ghost")}>{label}</button>
              ))}
            </div>
            {simCount > 0 && <button className="btn btn-ghost mt-3 w-full text-sm" onClick={clearSimulated}>Remove {simCount} simulated events</button>}
          </div>

          <div className="card p-5">
            <h3 className="font-display text-xl text-forest mb-2">Local leaderboard</h3>
            <ol className="space-y-1 text-sm">
              {board.map((r, i) => (
                <li key={r.name} className={"flex justify-between rounded-lg px-3 py-1.5 " + (r.you ? "bg-terra/10 font-semibold text-terra-dark" : "bg-cream")}>
                  <span>{i + 1}. {r.name}</span><span>{r.checkins} ✓</span>
                </li>
              ))}
            </ol>
            <p className="text-[11px] text-muted mt-2">Demo peers are illustrative placeholders; a real launch would use an opt-in community board.</p>
          </div>
        </section>
      </div>

      {verdict && <VerdictPanel verdict={verdict} onShare={downloadShareCard} featureNames={assets.fraudGuard.features}
        onConfirmHuman={confirmHuman} heldOriginal={heldOriginal} />}

      <section className="card p-5">
        <h3 className="font-display text-xl text-forest mb-3">Recent check-ins (stored only on this device)</h3>
        {recent.length === 0 ? <p className="text-sm text-muted">No check-ins yet.</p> : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-xs text-muted"><tr><th className="py-1">Time</th><th>Activity</th><th>dHash</th><th>Bot prob.</th><th>Status</th><th>Match</th></tr></thead>
              <tbody>
                {recent.map((e) => (
                  <tr key={e.id} className="border-t border-sand/60">
                    <td className="py-1.5 whitespace-nowrap">{new Date(e.ts).toLocaleString("en-MY", { dateStyle: "short", timeStyle: "short" })}{e.simulated && <span className="chip sim-badge ml-2">simulated {e.note}</span>}{!e.simulated && e.note === "demo history" && <span className="chip sim-badge ml-2">demo history</span>}</td>
                    <td>{TASKS.find((t) => t.id === e.task)?.label}</td>
                    <td className="font-mono text-xs">{e.dhash ?? "—"}</td>
                    <td>{(e.botProb * 100).toFixed(2)}%</td>
                    <td><StatusChip s={e.status} /></td>
                    <td>{e.sponsorRm ? rm(e.sponsorRm) : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

function Stat({ icon, label, value, sub }: { icon: React.ReactNode; label: string; value: string; sub: string }) {
  return (
    <div className="card p-4 flex gap-3 items-start">
      <div className="mt-1">{icon}</div>
      <div><div className="text-xs text-muted font-semibold">{label}</div><div className="text-2xl font-bold text-ink">{value}</div><div className="text-xs text-muted">{sub}</div></div>
    </div>
  );
}
function Metric({ k, v, mono }: { k: string; v: string; mono?: boolean }) {
  return <div className="rounded-lg bg-white border border-sand px-3 py-2"><div className="text-[11px] text-muted">{k}</div><div className={"font-semibold " + (mono ? "font-mono text-xs" : "")}>{v}</div></div>;
}
export function StatusChip({ s }: { s: "approved" | "review" | "rejected" }) {
  if (s === "approved") return <span className="chip bg-forest/10 text-forest"><CheckCircle2 size={12} />Approved</span>;
  if (s === "review") return <span className="chip bg-amber-100 text-amber-800"><Clock size={12} />Needs review</span>;
  return <span className="chip bg-red-100 text-red-800"><XCircle size={12} />Rejected</span>;
}

const FEATURE_HELP: Record<string, string> = {
  log_gap_prev_min: "log(1 + minutes since previous check-in)",
  gap_regular_score: "1 − CV of recent gaps (machine-regular → 1)",
  dup_hash_min_dist: "min dHash Hamming distance to past photos",
  dup_hash_exact: "1 if an identical dHash was seen before",
  session_burst_10min: "check-ins in the previous 10 minutes",
  checkins_last_1h: "check-ins in the previous hour",
  checkins_last_24h: "check-ins in the previous 24 hours",
};

function VerdictPanel({ verdict, onShare, featureNames, onConfirmHuman, heldOriginal }: { verdict: Verdict; onShare: () => void; featureNames: string[];
  onConfirmHuman?: () => void; heldOriginal?: Verdict | null }) {
  const v = verdict;
  const held = !!v.softHold && !v.softHold.resolved;
  const tone = held ? "border-amber-400" : v.decision === "approved" ? "border-forest" : v.decision === "review" ? "border-amber-400" : "border-red-400";
  return (
    <section className={"card p-5 border-2 " + tone}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          {v.decision === "approved" ? <ShieldCheck className="text-forest" /> : <ShieldAlert className="text-terra" />}
          <h3 className="font-display text-xl text-forest">Verification result</h3>
          {held ? <span className="chip bg-amber-100 text-amber-800"><Clock size={12} />Soft hold</span> : <StatusChip s={v.decision} />}
          {v.mode !== "none" && <span className="chip sim-badge">Simulated attack: {v.mode}</span>}
        </div>
        <div className="text-xs text-muted">Computed in-browser in {v.inferMs.toFixed(1)} ms</div>
      </div>
      <div className="grid gap-4 md:grid-cols-3 mt-4">
        <div className="rounded-xl bg-cream p-4">
          <div className="text-xs text-muted font-semibold">Fraud-guard bot probability</div>
          <div className="text-3xl font-bold">{(v.botProb * 100).toFixed(2)}%</div>
          <div className="mt-2 h-2 rounded-full bg-sand overflow-hidden relative">
            <div className={"h-full " + (v.botProb >= v.threshold ? "bg-red-500" : "bg-forest")} style={{ width: Math.max(1, v.botProb * 100) + "%" }} />
          </div>
          <div className="text-[11px] text-muted mt-1">Operating threshold {(v.threshold * 100).toFixed(2)}% (held-out genuine FPR 0.98%)</div>
        </div>
        <div className="rounded-xl bg-cream p-4">
          <div className="text-xs text-muted font-semibold">Duplicate-photo signal (dHash)</div>
          <div className="text-3xl font-bold">{v.event.dhash ? (v.dupMinDist === 64 && !v.features.dup_hash_exact ? "—" : v.dupMinDist) : "no photo"}</div>
          <div className="text-[11px] text-muted mt-1">Minimum Hamming distance to this account's earlier photos (64 = no history). 0 = exact duplicate.</div>
          {v.photo && <div className="text-xs mt-2 grid grid-cols-3 gap-1">
            <span>☀ {v.photo.metrics.brightness.toFixed(0)}</span><span>◐ {v.photo.metrics.contrast.toFixed(0)}</span><span>◎ {v.photo.metrics.sharpness.toFixed(0)}</span>
          </div>}
        </div>
        <div className="rounded-xl bg-cream p-4">
          <div className="text-xs text-muted font-semibold">Outcome</div>
          {held ? (
            <div data-testid="soft-hold">
              <div className="text-base font-bold text-amber-800">Soft Hold — Quick Human Verification</div>
              <p className="text-xs text-muted mt-1">You submitted in {v.softHold!.delayS.toFixed(1)} s. Submitting in under ~10 s looks like a scripted bot to the GBDT fraud guard, so it scored this check-in at <b>{(v.botProb * 100).toFixed(2)}%</b> bot probability (threshold {(v.threshold * 100).toFixed(2)}%). Your photo is fine and not a duplicate — only the speed raised the score. At a typical human pace (~25 s) the same check-in scores {(v.softHold!.counterfactualProb * 100).toFixed(2)}%.</p>
              <button className="btn btn-forest mt-3 w-full" onClick={onConfirmHuman}><ShieldCheck size={16} />Confirm Human Pet Owner (re-verify)</button>
              <p className="text-[11px] text-muted mt-2">Or simply take ~10–15 s on your next check-in. Simulated bot attacks and duplicate photos are never offered this option.</p>
            </div>
          ) : v.decision === "approved" && v.mode === "none" ? (
            <>
              <div className="text-lg font-bold text-forest">+{rm(SPONSOR_MATCH_RM)} simulated sponsor match</div>
              <div className="text-xs text-muted">Added to the Rescue Pool · streak {v.streakAfter} day{v.streakAfter === 1 ? "" : "s"}</div>
              <span className="chip sim-badge mt-2">Simulated Sandbox</span>
              <button className="btn btn-forest mt-3 w-full" onClick={onShare}><Download size={16} />Download Impact Share Card (PNG)</button>
            </>
          ) : (
            <ul className="text-sm list-disc pl-4 mt-1 space-y-1">{v.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
          )}
          {v.decision === "approved" && v.mode === "none" && <p className="text-xs text-muted mt-2">{v.reasons[0]}</p>}
        </div>
      </div>
      {v.softHold?.resolved && heldOriginal && (
        <p className="text-xs text-muted mt-3" data-testid="soft-hold-resolved">Earlier fast submit ({heldOriginal.softHold!.delayS.toFixed(1)} s) scored <b>{(heldOriginal.botProb * 100).toFixed(2)}%</b> bot probability and was soft-held; after your human confirmation the same guard re-scored it at <b>{(v.botProb * 100).toFixed(2)}%</b>.</p>
      )}
      <details className="mt-4">
        <summary className="cursor-pointer text-sm font-semibold text-forest">Show the 15 fraud-guard features fed to the model</summary>
        <div className="grid sm:grid-cols-3 gap-2 mt-2 text-xs">
          {featureNames.map((f, i) => (
            <div key={f} className="rounded-lg border border-sand px-2 py-1 bg-white" title={FEATURE_HELP[f] || ""}>
              <span className="text-muted">{f}</span>: <b>{Number.isInteger(v.vector[i]) ? v.vector[i] : v.vector[i].toFixed(3)}</b>
            </div>
          ))}
        </div>
      </details>
    </section>
  );
}
