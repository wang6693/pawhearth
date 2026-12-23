"""Rescue-pool allocation backtest on out-of-fold long-wait risks + fundraising unit economics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import SEED, gini

POOL_RM = 50_000.0
RM_PER_USD = 4.5  # assumption, labelled in outputs
RESCUER_CAP = 0.15


def urgency_boost(df):
    """Transparent urgency multiplier from listing facts (not from the label)."""
    b = np.ones(len(df))
    b *= np.where(df["Health"].to_numpy() > 1, 1.15, 1.0)       # injured pets
    b *= np.where(df["Quantity"].to_numpy() >= 3, 1.10, 1.0)    # litters / groups cost more to keep
    b *= np.where(df["Age"].to_numpy() >= 84, 1.10, 1.0)        # seniors
    return b


def _cap_rescuer(weights, rescuers, pool_total, cap_share):
    """Distribute pool_total proportional to weights with each rescuer's sum <= cap_share*pool_total.
    Water-filling: freeze capped rescuers, redistribute the remainder."""
    w = np.asarray(weights, float).clip(min=0)
    rescuers = np.asarray(rescuers)
    alloc = np.zeros(len(w))
    cap = cap_share * pool_total
    active = np.ones(len(w), bool)
    remaining = pool_total
    for _ in range(1000):
        if remaining <= 1e-9 or not active.any():
            break
        wa = w * active
        if wa.sum() == 0:
            wa = active.astype(float)
        prop = remaining * wa / wa.sum()
        new = alloc + prop
        rs = pd.Series(new).groupby(rescuers).transform("sum").to_numpy()
        over = (rs > cap + 1e-9) & active
        if not over.any():
            alloc = new
            remaining = 0
            break
        scale = np.where(over, cap / rs, 1.0)
        alloc = new * scale
        active = active & ~over
        remaining = pool_total - pd.Series(alloc).groupby(rescuers).sum().sum()
    return alloc


def allocate(policy, risk, df, pool=POOL_RM, top_frac=0.2, seed=SEED):
    n = len(df)
    resc = df["RescuerID"].to_numpy()
    k = int(round(top_frac * n))
    if policy == "A_uniform_random":
        rng = np.random.default_rng(seed)
        chosen = np.argsort(-(rng.random(n)))[:k]
        a = np.zeros(n)
        a[chosen] = pool / k
        return a
    if policy == "B_topk_risk_greedy":
        chosen = np.argsort(-risk, kind="stable")[:k]
        a = np.zeros(n)
        a[chosen] = pool / k
        return a
    if policy == "C_fair_capped_risk_weighted":
        chosen = np.argsort(-risk, kind="stable")[:k]
        w = np.zeros(n)
        w[chosen] = risk[chosen] * urgency_boost(df)[chosen]
        return _cap_rescuer(w, resc, pool, RESCUER_CAP)
    raise ValueError(policy)


def evaluate_allocation(a, y, df, pool=POOL_RM):
    resc = df["RescuerID"].to_numpy()
    per_resc = pd.Series(a).groupby(resc).sum()
    funded = a > 1e-9
    return {
        "share_of_pool_to_long_wait_pets": float(a[y == 1].sum() / pool),
        "rm_to_long_wait_pets": float(a[y == 1].sum()),
        "pets_funded": int(funded.sum()),
        "long_wait_rate_among_funded": float(y[funded].mean()) if funded.any() else None,
        "rescuers_funded": int((per_resc > 1e-9).sum()),
        "max_rescuer_share": float(per_resc.max() / pool),
        "rescuer_gini_among_funded": gini(per_resc[per_resc > 1e-9].to_numpy()),
        "rescuer_gini_all_rescuers": gini(per_resc.to_numpy()),
    }


def backtest(risk, y, df, seeds=20):
    out = {}
    for pol in ["A_uniform_random", "B_topk_risk_greedy", "C_fair_capped_risk_weighted"]:
        if pol == "A_uniform_random":
            runs = [evaluate_allocation(allocate(pol, risk, df, seed=SEED + s), y, df) for s in range(seeds)]
            agg = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            agg["share_std_over_seeds"] = float(np.std([r["share_of_pool_to_long_wait_pets"] for r in runs]))
            agg["n_random_seeds"] = seeds
            out[pol] = agg
        else:
            out[pol] = evaluate_allocation(allocate(pol, risk, df), y, df)
    base = out["A_uniform_random"]["share_of_pool_to_long_wait_pets"]
    for pol in out:
        out[pol]["lift_over_random"] = out[pol]["share_of_pool_to_long_wait_pets"] / base
    return out


# ------------------------------------------------------------ unit economics
def unit_economics():
    """Per 1,000 monthly active users. All behavioural inputs are ASSUMPTIONS (labelled)."""
    hosting_cost_usd = 0.0   # GitHub Pages / Cloudflare Pages free tier, static assets
    inference_cost_usd = 0.0  # all models run in the visitor's browser
    scenarios = {
        "Conservative": {"checkin_participants_per_1000": 80, "verified_checkins_per_participant": 8,
                         "sponsor_match_rm_per_verified_checkin": 0.20, "premium_buyers_per_1000": 5,
                         "premium_price_rm": 5.0},
        "Base": {"checkin_participants_per_1000": 150, "verified_checkins_per_participant": 12,
                 "sponsor_match_rm_per_verified_checkin": 0.50, "premium_buyers_per_1000": 15,
                 "premium_price_rm": 8.0},
        "Optimistic": {"checkin_participants_per_1000": 250, "verified_checkins_per_participant": 18,
                       "sponsor_match_rm_per_verified_checkin": 1.00, "premium_buyers_per_1000": 30,
                       "premium_price_rm": 12.0},
    }
    out = {}
    for name, s in scenarios.items():
        verified = s["checkin_participants_per_1000"] * s["verified_checkins_per_participant"]
        sponsor = verified * s["sponsor_match_rm_per_verified_checkin"]
        premium = s["premium_buyers_per_1000"] * s["premium_price_rm"]
        gross = sponsor + premium
        # gateway fee applies only to premium purchases: 3% + RM1 per transaction (Stripe Malaysia list price)
        fees = s["premium_buyers_per_1000"] * (0.03 * s["premium_price_rm"] + 1.0)
        cost_rm = (hosting_cost_usd + inference_cost_usd) * RM_PER_USD
        out[name] = {
            "assumptions": s,
            "verified_checkins_per_1000_mau": verified,
            "sponsor_match_rm": sponsor,
            "premium_rm": premium,
            "gross_funds_rm_per_1000_mau": gross,
            "gross_funds_usd_per_1000_mau": gross / RM_PER_USD,
            "hosting_plus_inference_cost_usd": hosting_cost_usd + inference_cost_usd,
            "net_margin_before_gateway_fees": (gross - cost_rm) / gross if gross else None,
            "gateway_fees_rm_on_premium": fees,
            "net_margin_after_gateway_fees": (gross - cost_rm - fees) / gross if gross else None,
        }
    return {"basis": "per 1,000 monthly active users; ASSUMPTIONS only, no real conversion data",
            "rm_per_usd_assumption": RM_PER_USD, "scenarios": out}
