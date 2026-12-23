# PawHearth

**Verified pet-care check-ins → simulated brand sponsor matching → ML-allocated rescue funding.**
Entry for the Kaggle competition *PetFinder.my – AI Fur Good* (US$50,000 prize pool).

- 🌐 **Live demo:** https://wang6693.github.io/pawhearth/ (static, runs entirely in your browser)
- 💻 **Source:** https://github.com/wang6693/pawhearth
- 📓 **Notebook:** [`notebooks/petfinder_modeling_and_simulation.ipynb`](notebooks/petfinder_modeling_and_simulation.ipynb) (executed end to end)
- 🎬 **Demo video (≤ 3 min):** [`docs/pawhearth_demo_video.mp4`](docs/pawhearth_demo_video.mp4)
- 📝 **Writeup:** [`docs/KAGGLE_WRITEUP.md`](docs/KAGGLE_WRITEUP.md)

![PawHearth cover](docs/pawhearth_cover.png)

## What it does

1. **Daily Care Check-In** — a pet owner logs feeding, walks, vaccination, deworming, grooming or a vet visit with a photo. The browser verifies it on-device: canvas photo metrics (brightness, contrast, Laplacian-variance sharpness), a 64-bit dHash duplicate-photo check and a 91.7 KB gradient-boosted fraud guard. Every approved check-in triggers a **simulated** brand sponsor match (+RM 1.50 in the demo) into a shared Rescue Pool. Streaks, a local leaderboard and a downloadable PNG impact share card drive repeat visits.
   - Busy visitors who submit in under ~12 s can trip the speed signal. If the guard flags a genuine, non-duplicate check-in **purely because of speed**, the app shows a friendly **“Soft Hold — Quick Human Verification”** with a one-click **“Confirm Human Pet Owner (re-verify)”** button. The real model score stays visible. Simulated bot attacks and duplicate photos are never offered this option.
   - **Simulate Bot Attack** injects labelled synthetic burst, recycled-photo and hourly-cron attack histories and scores them with the real `fraud_guard_gbdt.json`.
2. **Rescue Pool & Risk Scorer** — 120 attributed PetFinder starter-dataset profiles, a **Score Any New Pet** form that computes all 47 features and runs the 262-tree calibrated LightGBM model (261 KB) live in the browser, and an **Allocation Policy Comparator** for the monthly pool.
3. **Premium Care Studio** — Pet Care Yearbook and Milestone cards rendered as high-resolution PNGs on the device, plus an honest AI Photo Coach (measured technical quality + observational checklist). Checkout is clearly labelled **“Simulated Demo Checkout — No Real Charge”**, with a link to PetFinder.my.
4. **Sponsor & Unit Economics** — per-1,000-MAU scenario simulator: US$0.00/month hosting and inference, 96.2%–99.2% net margin after gateway fees (assumptions, not measured conversion).
5. **Model Card & Validation** — every metric, leakage audit, calibration curve and figure.

## Architecture

```
Official starter data ──► ml/pipeline.py ──► metrics_summary.json + docs/figures
                              │
                              └──► JSON tree export ──► web/public/models/*.json
                                                            │
   Browser (React + Vite static build, no backend) ◄────────┘
     lgbmEval.ts / features.ts  – LightGBM + Platt inference in TypeScript
     photo.ts                   – Canvas metrics + 64-bit dHash
     checkin.ts                 – causal fraud-guard features from the local ledger
     GitHub Pages hosting: $0/month, inference on the visitor's device
```

| Component | Model | Size |
|---|---|---|
| Long-wait risk (AdoptionSpeed = 4, >100 days) | LightGBM, 262 trees, 47 features, Platt-calibrated | 261.3 KB |
| Fraud guard (deployed) | Small GBDT, 15 causal behavioural features | 91.7 KB |
| Fraud guard (baseline) | Logistic regression | 2.4 KB |
| Photo coach attributes | Ridge regression (reported as a negative result) | 5.5 KB |

## Verified metrics

| Area | Metric | Value |
|---|---|---|
| Long-wait risk | GroupKFold(5) by RescuerID ROC AUC | **0.7462** (95% CI 0.7323–0.7601) |
| Long-wait risk | Naive random K-fold AUC inflation from rescuer leakage (72.5% overlap) | +0.0280 (avoided) |
| Long-wait risk | Platt calibration ECE (10 bins) | 0.0110 → **0.0073** |
| Allocation backtest (RM 50,000 pool) | Share reaching pets that waited >100 days: random vs PawHearth | 27.89% → **58.06%** (**2.08×**) |
| Allocation backtest | Largest single-rescuer share (15% cap) | 2.66% |
| Anti-fraud guard | Bot recall at <1% genuine FPR (held-out accounts/devices) | **99.68%** |
| Anti-fraud guard | Recycled-photo recall (GBDT vs logistic) | 85.54% vs 52.08% |
| Photo coach | Pawpularity metadata ridge R² (5-fold) | 0.00038 (honest negative result) |
| Browser parity | Max feature / calibrated-score diff, JS vs Python, all 14,993 listings | 8.9e-16 / 2.2e-16 |
| Deployment | Hosting + inference cost per 1,000 MAU | **US$0.00 / month** |

All numbers come from [`metrics_summary.json`](metrics_summary.json) produced by `python -m ml.pipeline` (seed 2026).

## Run locally

```bash
# 1) Modelling (optional — exported models and metrics are already included)
python -m pip install -r requirements.txt
# put the official starter data in data/adoption and data/pawpularity (see data/SOURCES.md)
python -m ml.pipeline
python scripts/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/petfinder_modeling_and_simulation.ipynb

# 2) Web app
cd web
npm ci
npm run build          # static site in web/dist
npm run preview        # or: python -m http.server -d dist 8080
node ../tests/test_web_ml_parity.mjs   # JS vs Python parity on 120 catalog + 14,993 listings
```

## Data and privacy

Only the official starter datasets are used (14,993 adoption listings, 9,912 Pawpularity photos); nothing was scraped from PetFinder.my. The raw data is **not** redistributed in this repository (competition Rules §4b). The 120-listing demo catalog is attributed and withholds pet names. Anti-fraud training logs are a seeded **synthetic** simulation and are labelled as such. All money flows are **simulated**; no payment is collected. Check-ins stay in the visitor's browser (localStorage).

## AI assistance disclosure

AI assistants were used for coding, analysis checks, UI drafting, writing and demo-video narration/editing. All reported metrics were produced by executable code and checked by parity tests.

## License

Code: **MIT** (see [LICENSE](LICENSE)). Documentation and writeup: **CC BY 4.0**. Starter datasets remain subject to the competition rules.
