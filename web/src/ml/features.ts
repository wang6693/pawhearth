/**
 * Faithful TypeScript port of ml/features.py::build_features for the long-wait model.
 *
 * Parity notes (Python semantics reproduced exactly):
 *  - str.len() counts Unicode code points -> cpLen() uses the string iterator.
 *  - str.lower() is Python's full case mapping (e.g. "İ" -> "i\u0307") -> pythonLower().
 *  - re "\d" matches every Unicode decimal digit (\p{Nd}) -> /\p{Nd}/gu.
 *  - re "[a-z]+" is applied to the lower-cased text, ASCII letters only.
 *  - pandas: Name/Description NaN -> null; fillna("") before string ops.
 */

export interface ListingInput {
  Type: number;
  Name: string | null;
  Age: number;
  Breed1: number;
  Breed2: number;
  Gender: number;
  Color1: number;
  Color2: number;
  Color3: number;
  MaturitySize: number;
  FurLength: number;
  Vaccinated: number;
  Dewormed: number;
  Sterilized: number;
  Health: number;
  Quantity: number;
  Fee: number;
  State: number;
  VideoAmt: number;
  PhotoAmt: number;
  Description: string | null;
}

export const POSITIVE_WORDS = [
  "love", "loving", "lovely", "friendly", "playful", "cute", "adorable", "sweet", "healthy",
  "good", "happy", "gentle", "active", "calm", "beautiful", "smart", "clean", "vaccinated",
  "affectionate", "wonderful", "loyal", "energetic", "obedient", "social", "caring", "great",
  "well", "nice", "perfect", "charming", "cuddly", "fun", "kind", "quiet", "intelligent",
];
export const NEGATIVE_WORDS = [
  "sick", "injured", "injury", "hurt", "abandoned", "abuse", "abused", "scared", "fear",
  "afraid", "sad", "poor", "weak", "wound", "wounded", "pain", "suffer", "suffering",
  "alone", "stray", "lost", "problem", "problems", "aggressive", "timid", "shy", "blind",
  "disease", "infection", "infected", "died", "death", "cruel", "neglect", "neglected",
];
export const URGENT_WORDS = ["urgent", "urgently", "asap", "emergency", "euthan", "deadline", "moving", "relocat"];

export const FEATURE_ORDER = [
  "Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
  "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt",
  "Age_log", "is_puppy_kitten", "is_senior", "Fee_log", "is_free", "has_breed2", "n_colors", "pure_breed",
  "has_name", "name_len", "per_pet_photos", "has_video", "health_issue", "fully_cared", "unknown_care",
  "listing_completeness", "desc_missing", "desc_len_chars", "desc_log_len", "desc_word_count",
  "desc_avg_word_len", "desc_pos_count", "desc_neg_count", "desc_urgent_count", "desc_sentiment",
  "desc_exclaim", "desc_question", "desc_digit_count",
];

export function cpLen(s: string): number {
  let n = 0;
  for (const _ of s) n++;
  return n;
}

/** Python str.lower(): JS toLowerCase plus the few unconditional multi-char mappings Python applies. */
export function pythonLower(s: string): string {
  let out = "";
  for (const ch of s) {
    const c = ch.codePointAt(0)!;
    if (c === 0x0130) { out += "i\u0307"; continue; } // LATIN CAPITAL LETTER I WITH DOT ABOVE
    out += ch.toLowerCase();
  }
  // JS lower-cases U+0130 to "i\u0307" already in modern engines; normalise anyway.
  return out;
}

function countMatches(s: string, re: RegExp): number {
  const m = s.match(re);
  return m ? m.length : 0;
}

const POS = new Set(POSITIVE_WORDS);
const NEG = new Set(NEGATIVE_WORDS);

export interface TextStats {
  desc_missing: number; desc_len_chars: number; desc_log_len: number; desc_word_count: number;
  desc_avg_word_len: number; desc_pos_count: number; desc_neg_count: number; desc_urgent_count: number;
  desc_sentiment: number; desc_exclaim: number; desc_question: number; desc_digit_count: number;
  tokens: string[];
}

export function textStats(desc: string | null | undefined): TextStats {
  const missing = desc === null || desc === undefined ? 1 : 0;
  const d = missing ? "" : String(desc);
  const lower = pythonLower(d);
  const toks = lower.match(/[a-z]+/g) ?? [];
  const nTok = toks.length;
  const nPos = toks.filter((w) => POS.has(w)).length;
  const nNeg = toks.filter((w) => NEG.has(w)).length;
  const nUrg = toks.filter((w) => URGENT_WORDS.some((u) => w.startsWith(u))).length;
  const len = cpLen(d);
  return {
    desc_missing: missing,
    desc_len_chars: len,
    desc_log_len: Math.log1p(len),
    desc_word_count: nTok,
    desc_avg_word_len: nTok > 0 ? len / Math.max(nTok, 1) : 0.0,
    desc_pos_count: nPos,
    desc_neg_count: nNeg,
    desc_urgent_count: nUrg,
    desc_sentiment: (nPos - nNeg) / (nTok + 1),
    desc_exclaim: countMatches(d, /!/g),
    desc_question: countMatches(d, /\?/g),
    desc_digit_count: countMatches(d, /\p{Nd}/gu),
    tokens: toks,
  };
}

function num(v: unknown): number {
  if (v === null || v === undefined || v === "") return NaN;
  const n = typeof v === "number" ? v : Number(v);
  return n;
}

export type FeatureMap = Record<string, number>;

export function buildFeatureMap(inp: ListingInput): FeatureMap {
  const f: FeatureMap = {};
  for (const c of ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
    "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"] as const) {
    f[c] = num((inp as unknown as Record<string, unknown>)[c]);
  }
  f.Age_log = Math.log1p(f.Age);
  f.is_puppy_kitten = f.Age <= 4 ? 1 : 0;
  f.is_senior = f.Age >= 84 ? 1 : 0;
  f.Fee_log = Math.log1p(f.Fee);
  f.is_free = f.Fee === 0 ? 1 : 0;
  f.has_breed2 = f.Breed2 > 0 ? 1 : 0;
  f.n_colors = [f.Color1, f.Color2, f.Color3].filter((v) => v > 0).length;
  f.pure_breed = f.Breed2 === 0 ? 1 : 0;
  const nameMissing = inp.Name === null || inp.Name === undefined;
  f.has_name = nameMissing ? 0 : 1;
  f.name_len = nameMissing ? 0 : cpLen(String(inp.Name));
  f.per_pet_photos = f.PhotoAmt / Math.max(f.Quantity, 1);
  f.has_video = f.VideoAmt > 0 ? 1 : 0;
  f.health_issue = f.Health > 1 ? 1 : 0;
  f.fully_cared = f.Vaccinated === 1 && f.Dewormed === 1 && f.Sterilized === 1 ? 1 : 0;
  f.unknown_care = (f.Vaccinated === 3 ? 1 : 0) + (f.Dewormed === 3 ? 1 : 0) + (f.Sterilized === 3 ? 1 : 0);
  const descMissing = inp.Description === null || inp.Description === undefined;
  const descStr = descMissing ? "" : String(inp.Description);
  const comp = [
    !nameMissing,
    !descMissing && cpLen(descStr) > 0,
    f.Breed2 > 0,
    f.Color2 > 0,
    f.Color3 > 0,
    f.PhotoAmt > 0,
    f.VideoAmt > 0,
  ].filter(Boolean).length;
  f.listing_completeness = comp / 7;
  const ts = textStats(inp.Description);
  for (const k of ["desc_missing", "desc_len_chars", "desc_log_len", "desc_word_count", "desc_avg_word_len",
    "desc_pos_count", "desc_neg_count", "desc_urgent_count", "desc_sentiment", "desc_exclaim",
    "desc_question", "desc_digit_count"] as const) {
    f[k] = ts[k];
  }
  return f;
}

export function buildFeatures(inp: ListingInput, order: string[] = FEATURE_ORDER): number[] {
  const f = buildFeatureMap(inp);
  return order.map((k) => f[k]);
}
