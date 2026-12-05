# NoCap 🧢❌: illiquid bond marks with receipts

> **Yubi Engineering Campus Challenge · Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**
>
> A price for every bond that *doesn't trade*, plus a confidence band that is **checked against the hidden truth** and comes with
> **receipts**: the traded comparables that back up the mark.

```bash
make run          # builds a pinned venv, fits, values, evaluates, benchmarks, writes artifacts/report.html (~1-2 min)
make bench        # same + 3 unseen universes + 1 stress universe (the full out-of-sample table)
make docker-run   # same thing inside the pinned production container
make test         # 67 unit + property-based + invariant + integration tests (~50 s)
```

## TL;DR (sample universe, 1,185 untraded bonds, every number is recomputed by `make run`)

| What | Baseline | **NoCap** |
|---|---|---|
| Spread MAE vs hidden truth | 36.2 bps (matrix pricing) | **24.4 bps (−33%)** |
| 90% band coverage, all bonds | 87.0% (split conformal) | **90.6%** |
| 90% band coverage, BBB+ & below | 74.7% (split conformal) | **89.8%** |
| 90% coverage after a +35% spread shock | 33.8% (static) | **89.9% (adaptive)** |
| 90% coverage on 3 unseen universes + 1 stress universe (`make bench`) | n/a | **90.7% to 94.4%** |
| Batch throughput | n/a | **~2,500 bonds/s** (z-spread solve p50 ≈ 0.1 ms) |

Open `artifacts/report.html` after a run for the full dark-mode report: fan chart, calibration curve, per-rating
coverage, the regime-shift replay, out-of-sample table, latency, and sample marks with receipts.

## The problem in one paragraph

Most Indian corporate bonds trade a few times a year, if at all. A desk still has to mark them every day, and a
point estimate alone isn't enough: risk, collateral haircuts and fair-value hierarchy all need to know *how wrong
the mark might be*. The catch is that the bonds you have to price (small issues, lower ratings, riskier sectors)
don't look like the bonds you learn from (big, liquid, high-grade). A model that ignores this is confidently wrong
on exactly the names that matter.

## Architecture

```mermaid
flowchart LR
  A[bonds.csv / trades.csv / curve.csv] --> B[Validate schema<br/>reject matured / bad rows]
  B --> C[Cash-flow engine<br/>day counts, stubs, accrued]
  C --> D[Prints to z-spreads<br/>Brent solve, exact round trip]
  D --> E[Tape hygiene<br/>band filter, MAD fat-finger, robust model pass]
  E --> F[Stage 1: cross-fitted structure model<br/>out-of-fold residuals]
  F --> G[Issuer signal<br/>empirical-Bayes shrunk residual mean]
  G --> H[Stage 2: monotone GBM + ridge credit curve blend<br/>and quantile GBMs]
  H --> I[Weighted Mondrian CQR<br/>likelihood-ratio weights per rating bucket]
  I --> J[Spread band to price band<br/>exact monotone map]
  J --> K[Grade A-D, OOD flag, receipts]
  K --> L[valuations.csv · REST API · report.html]
  I -. live trades .-> M[Adaptive conformal<br/>online recalibration]
```

| Module | Responsibility |
|---|---|
| `src/nocap/conventions.py` | 30/360 US, ACT/360, ACT/365F, ACT/ACT ICMA; backward schedules with short front stubs and EOM rolls |
| `src/nocap/pricing.py` | Zero curve, cash flows, clean/dirty/accrued, vectorised pricing, z-spread, street-convention YTM, spread DV01 |
| `src/nocap/market.py` | Synthetic INR corporate universe with **hidden truth**, selection bias, issuer clustering, fat-fingers, regime-shift stream |
| `src/nocap/data.py` | Input contract, validation, print-to-spread conversion, tape scrubbing with an audit trail |
| `src/nocap/conformal.py` | Weighted conformal quantile, split conformal, (weighted, Mondrian) CQR, nesting, Adaptive Conformal Inference |
| `src/nocap/engine.py` | Hierarchical spread model, shift weights, OOD detector, confidence grades, receipts |
| `src/nocap/evaluate.py` | Accuracy, calibration, conditional coverage, drift replay, out-of-sample universes, latency |
| `src/nocap/report.py` · `cli.py` · `api.py` | HTML report, rich CLI, FastAPI service |

## Run it

**Local (Python 3.13):** `make run`. It creates `.venv` from `requirements.lock`, then runs the full pipeline.
**Container:** `make docker-run` (or `docker build -t nocap . && docker run --rm -v "$PWD/artifacts:/app/artifacts" nocap`).
**API:** `make serve`, then open `http://localhost:8000/docs`.

```bash
curl -s localhost:8000/value -H 'content-type: application/json' -d '{"bonds":[{
  "bond_id":"INE_NEW_001","issuer_id":"NEWCO","sector":"NBFC","rating":"AA-","coupon":0.0875,
  "issue_date":"2025-06-15","maturity_date":"2030-06-15","frequency":1,"day_count":"ACT/365F",
  "issue_size_cr":150,"secured":true}]}'
```

**Your own data:** drop `bonds.csv`, `trades.csv` and `curve.csv` into a folder and run
`python -m nocap run --data <folder> --valuation-date YYYY-MM-DD`. `truth.csv` (bond_id, true_spread_bps,
true_clean_price) and `stream.csv` are optional and only used for scoring.

| File | Columns |
|---|---|
| `bonds.csv` | bond_id, issuer_id, sector, rating (AAA to B), coupon (decimal), issue_date, maturity_date, frequency (1/2/4/12), day_count, issue_size_cr, secured (0/1) |
| `trades.csv` | bond_id, trade_date, clean_price (per 100), quantity_cr |
| `curve.csv` | tenor_years, zero_rate (continuous, decimal) |

Output `valuations.csv`, one row per untraded bond: `spread_bps`, `spread_lo/hi_{50,80,90,95}`,
`clean_price`, `price_lo/hi_{…}`, `dirty_price`, `accrued`, `ytm`, `spread_dv01`, `ood_score`, `ood_flag`,
`confidence_grade` (A to D), `vibe`, `issuer_comparables`, `receipts`.

## Guarantees (enforced by `tests/`)

- **Exact financial maths**: z-spread → price → z-spread round-trips to 1e-9 per 100. Par bonds yield their coupon on coupon dates. Clean + accrued = dirty. 30/360 and ICMA match textbook values. All of this is property-tested with Hypothesis over random bonds.
- **Price is strictly decreasing in spread**, so the price band is the exact image of the spread band (coverage carries over 1:1).
- **Bands always contain the mark and are nested** (50 ⊂ 80 ⊂ 90 ⊂ 95). The only post-processing is widening, so conformal guarantees survive.
- **Monotone in credit**: for the same bond, a worse rating never gets a tighter spread (constrained GBM plus a sign-checked credit curve).
- **Calibrated on hidden truth**: coverage ≥ nominal minus 3 standard errors, on the sample and on unseen universes.
- **Deterministic and thread-safe**: refitting gives bit-identical output, and 8 concurrent threads match the serial result.
- **Fails loudly**: duplicate IDs, unknown ratings, percent-instead-of-decimal coupons, NaNs, unknown day counts, matured bonds and absurd prices raise typed errors (HTTP 422 in the API). Unseen sectors and issuers are valued, not crashed.
- **Dirty tapes**: fat-finger prints are removed without moving the mark.

## Repository layout

```
yubi-challenge-nocap/
├── README.md            # this file
├── SUBMISSION.md        # technical write-up (template, ≤ 800 words)
├── Dockerfile           # pinned production image
├── requirements.lock    # pip freeze of the env that passed CI
├── pyproject.toml
├── Makefile             # make run | test | serve | docker-run
├── src/nocap/           # engine
├── tests/               # 67 tests: unit, property-based, invariant, adversarial, API
├── data/sample/         # deterministic sample universe (seed 7) + evaluation-only truth
└── artifacts/           # report.html, metrics.json, valuations.csv (generated)
```
