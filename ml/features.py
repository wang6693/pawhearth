"""Feature engineering for the long-wait model.

Every feature is computable in the browser from a listing form (species, age, breed,
colours, size, fur, health flags, fee, state, photo/video counts, name, description).
No RescuerID-derived, image-embedding, sentiment-API or Vision-API features are used,
so the exported model can score a brand-new listing on-device.

Description sentiment uses a small embedded English lexicon (below) so the web app can
reproduce it exactly; the same word lists are exported into the model JSON.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

POSITIVE_WORDS = [
    "love", "loving", "lovely", "friendly", "playful", "cute", "adorable", "sweet", "healthy",
    "good", "happy", "gentle", "active", "calm", "beautiful", "smart", "clean", "vaccinated",
    "affectionate", "wonderful", "loyal", "energetic", "obedient", "social", "caring", "great",
    "well", "nice", "perfect", "charming", "cuddly", "fun", "kind", "quiet", "intelligent",
]
NEGATIVE_WORDS = [
    "sick", "injured", "injury", "hurt", "abandoned", "abuse", "abused", "scared", "fear",
    "afraid", "sad", "poor", "weak", "wound", "wounded", "pain", "suffer", "suffering",
    "alone", "stray", "lost", "problem", "problems", "aggressive", "timid", "shy", "blind",
    "disease", "infection", "infected", "died", "death", "cruel", "neglect", "neglected",
]
URGENT_WORDS = ["urgent", "urgently", "asap", "emergency", "euthan", "deadline", "moving", "relocat"]

TOKEN_RE = re.compile(r"[a-z]+")

COMPLETENESS_FIELDS = ["Name", "Description", "Breed2", "Color2", "Color3", "PhotoAmt", "VideoAmt"]


def _text_stats(desc: pd.Series) -> pd.DataFrame:
    d = desc.fillna("").astype(str)
    toks = d.str.lower().map(lambda s: TOKEN_RE.findall(s))
    pos = set(POSITIVE_WORDS)
    neg = set(NEGATIVE_WORDS)
    urg = set(URGENT_WORDS)
    n_tok = toks.map(len)
    n_pos = toks.map(lambda t: sum(w in pos for w in t))
    n_neg = toks.map(lambda t: sum(w in neg for w in t))
    n_urg = toks.map(lambda t: sum(any(w.startswith(u) for u in urg) for w in t))
    out = pd.DataFrame(index=desc.index)
    out["desc_missing"] = desc.isna().astype(int)
    out["desc_len_chars"] = d.str.len()
    out["desc_log_len"] = np.log1p(d.str.len())
    out["desc_word_count"] = n_tok
    out["desc_avg_word_len"] = np.where(n_tok > 0, d.str.len() / n_tok.clip(lower=1), 0.0)
    out["desc_pos_count"] = n_pos
    out["desc_neg_count"] = n_neg
    out["desc_urgent_count"] = n_urg
    out["desc_sentiment"] = (n_pos - n_neg) / (n_tok + 1)
    out["desc_exclaim"] = d.str.count("!")
    out["desc_question"] = d.str.count(r"\?")
    out["desc_digit_count"] = d.str.count(r"\d")
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    for c in ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
              "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
              "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"]:
        f[c] = pd.to_numeric(df[c], errors="coerce")
    f["Age_log"] = np.log1p(f["Age"])
    f["is_puppy_kitten"] = (f["Age"] <= 4).astype(int)
    f["is_senior"] = (f["Age"] >= 84).astype(int)
    f["Fee_log"] = np.log1p(f["Fee"])
    f["is_free"] = (f["Fee"] == 0).astype(int)
    f["has_breed2"] = (f["Breed2"] > 0).astype(int)
    f["n_colors"] = (f[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    f["pure_breed"] = (f["Breed2"] == 0).astype(int)
    f["has_name"] = df["Name"].notna().astype(int)
    f["name_len"] = df["Name"].fillna("").astype(str).str.len()
    f["per_pet_photos"] = f["PhotoAmt"] / f["Quantity"].clip(lower=1)
    f["has_video"] = (f["VideoAmt"] > 0).astype(int)
    f["health_issue"] = (f["Health"] > 1).astype(int)
    f["fully_cared"] = ((f["Vaccinated"] == 1) & (f["Dewormed"] == 1) & (f["Sterilized"] == 1)).astype(int)
    f["unknown_care"] = ((f["Vaccinated"] == 3).astype(int) + (f["Dewormed"] == 3).astype(int)
                         + (f["Sterilized"] == 3).astype(int))
    # listing completeness: share of optional fields that were filled
    comp = pd.DataFrame({
        "Name": df["Name"].notna(),
        "Description": df["Description"].notna() & (df["Description"].fillna("").str.len() > 0),
        "Breed2": f["Breed2"] > 0,
        "Color2": f["Color2"] > 0,
        "Color3": f["Color3"] > 0,
        "PhotoAmt": f["PhotoAmt"] > 0,
        "VideoAmt": f["VideoAmt"] > 0,
    })
    f["listing_completeness"] = comp.mean(axis=1)
    f = pd.concat([f, _text_stats(df["Description"])], axis=1)
    return f.astype(float)


FEATURE_SCHEMA = {
    "raw_inputs": ["Type", "Name", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
                   "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
                   "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt", "Description"],
    "codes": {"Type": {"1": "Dog", "2": "Cat"}, "Gender": {"1": "Male", "2": "Female", "3": "Mixed"},
              "Vaccinated/Dewormed/Sterilized": {"1": "Yes", "2": "No", "3": "Not Sure"},
              "Health": {"1": "Healthy", "2": "Minor Injury", "3": "Serious Injury"}},
    "lexicon": {"positive": POSITIVE_WORDS, "negative": NEGATIVE_WORDS, "urgent_prefixes": URGENT_WORDS,
                "tokenizer": "[a-z]+ on lower-cased text"},
    "implementation": "ml/features.py::build_features (port to JS in Phase 2B; parity vectors in tests/)",
}
