/**
 * Real client-side photo analysis on an HTML5 canvas:
 * brightness, contrast, Laplacian-variance sharpness, aspect ratio, and a 64-bit difference hash (dHash).
 */

export interface PhotoMetrics {
  width: number;
  height: number;
  aspectRatio: number;
  brightness: number;      // mean luma 0..255
  contrast: number;        // std-dev of luma 0..~128
  sharpness: number;       // variance of 3x3 Laplacian on luma
  clipDarkShare: number;   // share of pixels with luma < 16
  clipBrightShare: number; // share of pixels with luma > 240
  dhash: string;           // 16 hex chars (64 bits)
  analysisMs: number;
}

export const ANALYSIS_SIZE = 256; // longest side used for metric computation

function toGray(data: Uint8ClampedArray, n: number): Float64Array {
  const g = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    g[i] = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
  }
  return g;
}

export function dhashFromCanvas(source: CanvasImageSource): string {
  const c = document.createElement("canvas");
  c.width = 9; c.height = 8;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, 9, 8);
  const g = toGray(ctx.getImageData(0, 0, 9, 8).data, 72);
  let bits = "";
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      bits += g[y * 9 + x] > g[y * 9 + x + 1] ? "1" : "0";
    }
  }
  let hex = "";
  for (let i = 0; i < 64; i += 4) hex += parseInt(bits.slice(i, i + 4), 2).toString(16);
  return hex;
}

export function hammingHex(a: string, b: string): number {
  let d = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    let x = parseInt(a[i], 16) ^ parseInt(b[i], 16);
    while (x) { d += x & 1; x >>= 1; }
  }
  return d + Math.abs(a.length - b.length) * 4;
}

export function analyzeCanvas(source: HTMLCanvasElement): PhotoMetrics {
  const t0 = performance.now();
  const width = source.width, height = source.height;
  const scale = Math.min(1, ANALYSIS_SIZE / Math.max(width, height));
  const w = Math.max(3, Math.round(width * scale));
  const h = Math.max(3, Math.round(height * scale));
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(source, 0, 0, w, h);
  const g = toGray(ctx.getImageData(0, 0, w, h).data, w * h);
  let sum = 0, dark = 0, bright = 0;
  for (let i = 0; i < g.length; i++) {
    sum += g[i];
    if (g[i] < 16) dark++;
    if (g[i] > 240) bright++;
  }
  const mean = sum / g.length;
  let varSum = 0;
  for (let i = 0; i < g.length; i++) varSum += (g[i] - mean) ** 2;
  const contrast = Math.sqrt(varSum / g.length);
  // 3x3 Laplacian
  let lSum = 0, lSq = 0, n = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const lap = g[i - w] + g[i + w] + g[i - 1] + g[i + 1] - 4 * g[i];
      lSum += lap; lSq += lap * lap; n++;
    }
  }
  const lMean = n ? lSum / n : 0;
  const sharpness = n ? lSq / n - lMean * lMean : 0;
  const dhash = dhashFromCanvas(source);
  return {
    width, height, aspectRatio: width / height, brightness: mean, contrast, sharpness,
    clipDarkShare: dark / g.length, clipBrightShare: bright / g.length, dhash,
    analysisMs: performance.now() - t0,
  };
}

export async function fileToCanvas(file: Blob, maxSide = 1024): Promise<HTMLCanvasElement> {
  const bmp = await createImageBitmap(file);
  const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(bmp.width * scale));
  c.height = Math.max(1, Math.round(bmp.height * scale));
  c.getContext("2d")!.drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close();
  return c;
}

// ---------------------------------------------------------------- built-in sample photos
// Procedurally drawn "photos" (no third-party imagery), so judges can test in one click.
export type SampleId = "sunny" | "dim" | "blurry";

function drawPetScene(ctx: CanvasRenderingContext2D, W: number, H: number, variant: SampleId, seed: number) {
  const bg = ctx.createLinearGradient(0, 0, 0, H);
  if (variant === "dim") { bg.addColorStop(0, "#2a2622"); bg.addColorStop(1, "#14110f"); }
  else { bg.addColorStop(0, "#f3d9b1"); bg.addColorStop(1, "#c98f5e"); }
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);
  // floor
  ctx.fillStyle = variant === "dim" ? "#1d1916" : "#a9714a";
  ctx.fillRect(0, H * 0.78, W, H * 0.22);
  // texture speckles for realistic high-frequency detail
  let s = seed;
  const rnd = () => { s = (s * 1664525 + 1013904223) % 4294967296; return s / 4294967296; };
  for (let i = 0; i < 2500; i++) {
    ctx.fillStyle = "rgba(" + (rnd() > 0.5 ? "255,255,255," : "0,0,0,") + (0.04 + rnd() * 0.08) + ")";
    ctx.fillRect(rnd() * W, rnd() * H, 1 + rnd() * 2, 1 + rnd() * 2);
  }
  const cx = W * 0.5, cy = H * 0.56, R = Math.min(W, H) * 0.27;
  const fur = variant === "dim" ? "#6b5644" : "#d9914f";
  const furDark = variant === "dim" ? "#4a3b2e" : "#a8652f";
  // body
  ctx.fillStyle = fur;
  ctx.beginPath(); ctx.ellipse(cx, cy + R * 0.95, R * 1.15, R * 0.75, 0, 0, Math.PI * 2); ctx.fill();
  // ears
  ctx.fillStyle = furDark;
  for (const sgn of [-1, 1]) {
    ctx.beginPath();
    ctx.moveTo(cx + sgn * R * 0.85, cy - R * 0.35);
    ctx.lineTo(cx + sgn * R * 0.62, cy - R * 1.35);
    ctx.lineTo(cx + sgn * R * 0.15, cy - R * 0.8);
    ctx.closePath(); ctx.fill();
  }
  // head
  ctx.fillStyle = fur;
  ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.fill();
  // stripes
  ctx.strokeStyle = furDark; ctx.lineWidth = R * 0.08;
  for (let k = -1; k <= 1; k++) {
    ctx.beginPath(); ctx.moveTo(cx + k * R * 0.25, cy - R * 0.95); ctx.lineTo(cx + k * R * 0.18, cy - R * 0.6); ctx.stroke();
  }
  // fur strokes
  ctx.lineWidth = 1.2;
  for (let i = 0; i < 700; i++) {
    const a = rnd() * Math.PI * 2, rr = Math.sqrt(rnd()) * R * 0.95;
    const x = cx + Math.cos(a) * rr, y = cy + Math.sin(a) * rr;
    ctx.strokeStyle = "rgba(60,30,10," + (0.08 + rnd() * 0.2) + ")";
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + (rnd() - 0.5) * 8, y + 3 + rnd() * 6); ctx.stroke();
  }
  // eyes
  for (const sgn of [-1, 1]) {
    ctx.fillStyle = "#f6f1d3";
    ctx.beginPath(); ctx.ellipse(cx + sgn * R * 0.38, cy - R * 0.08, R * 0.2, R * 0.24, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = variant === "dim" ? "#26351f" : "#3d6b35";
    ctx.beginPath(); ctx.arc(cx + sgn * R * 0.38, cy - R * 0.08, R * 0.13, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#0b0b0b";
    ctx.beginPath(); ctx.ellipse(cx + sgn * R * 0.38, cy - R * 0.08, R * 0.05, R * 0.12, 0, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.beginPath(); ctx.arc(cx + sgn * R * 0.38 + R * 0.04, cy - R * 0.13, R * 0.035, 0, Math.PI * 2); ctx.fill();
  }
  // nose + mouth
  ctx.fillStyle = "#b5555a";
  ctx.beginPath(); ctx.moveTo(cx - R * 0.09, cy + R * 0.25); ctx.lineTo(cx + R * 0.09, cy + R * 0.25); ctx.lineTo(cx, cy + R * 0.36); ctx.closePath(); ctx.fill();
  ctx.strokeStyle = "#3a2417"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(cx, cy + R * 0.36); ctx.quadraticCurveTo(cx - R * 0.12, cy + R * 0.5, cx - R * 0.22, cy + R * 0.42); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(cx, cy + R * 0.36); ctx.quadraticCurveTo(cx + R * 0.12, cy + R * 0.5, cx + R * 0.22, cy + R * 0.42); ctx.stroke();
  // whiskers
  ctx.strokeStyle = "rgba(255,255,255,0.75)"; ctx.lineWidth = 1.5;
  for (const sgn of [-1, 1]) for (let k = 0; k < 3; k++) {
    ctx.beginPath(); ctx.moveTo(cx + sgn * R * 0.15, cy + R * 0.32 + k * 5); ctx.lineTo(cx + sgn * R * 0.95, cy + R * 0.2 + k * 12); ctx.stroke();
  }
}

export function makeSampleCanvas(variant: SampleId): HTMLCanvasElement {
  const W = 640, H = 480;
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const ctx = c.getContext("2d")!;
  drawPetScene(ctx, W, H, variant, variant === "dim" ? 7 : 42);
  if (variant === "blurry") {
    const b = document.createElement("canvas");
    b.width = W; b.height = H;
    const bctx = b.getContext("2d")!;
    bctx.filter = "blur(7px)";
    bctx.drawImage(c, 0, 0);
    return b;
  }
  return c;
}

export const SAMPLE_LABELS: Record<SampleId, string> = {
  sunny: "Sample A · bright, sharp",
  dim: "Sample B · dim light",
  blurry: "Sample C · blurry shot",
};
