**Submission Header:** Problem 2: Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Sutikshan Pathania
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI11245
**GitHub Repository Link:** https://github.com/sutikshan23bai11245-cell/yubi-challenge-nocap
**Target Commit Hash:** Final commit on main; exact SHA given in the submission email

## 1. Problem Definition
Price bonds that rarely or never trade, and quantify how wrong each price might be. The hard part is **selection bias**: untraded bonds are smaller and riskier than the traded bonds we learn from, so a naive 90% band delivers ~75% on exactly the risky names.

## 2. Solution Approach with use case
1. A valuer uploads bonds, trades and the G-Sec curve (CSV or `POST /value`).
2. NoCap converts prints to z-spreads, scrubs the tape, learns a spread surface.
3. Each untraded bond gets a mark, nested 50/80/90/95% spread **and** price bands, grade A–D, OOD flag and **receipts** (nearest traded comparables).
4. New trades recalibrate bands online, without retraining.

**Trade-offs:** **log-spread** space (positive, multiplicative risk) over price space; **conformal** (distribution-free, finite-sample) over Bayesian posteriors (only as good as the prior); synthetic data with hidden truth, because real untraded marks are unobservable and calibration can't otherwise be verified.

## 3. User Interface Design
Rich CLI, a self-contained dark-mode `report.html` (fan chart, calibration, drift replay, receipts) and a FastAPI service.

## 4. System Architecture & Technical Approach
- **Pricing:** stubs; 30/360, ACT/360, ACT/365F, ACT/ACT-ICMA; z-spread `DF = exp(-(z(t)+s)t)` via Brent. `P(s)` strictly decreases, so `[s_lo, s_hi] → [P(s_hi), P(s_lo)]` preserves coverage exactly.
- **Hierarchical spread model:** a cross-fitted stage-1 GBM gives out-of-fold residuals. The issuer signal is an empirical-Bayes shrunk mean of *other* same-issuer residuals, `Σr/(n+λ)`. Stage 2 blends a rating-**monotone** HistGradientBoosting model with a sign-checked ridge credit curve (**−33% MAE** vs matrix pricing).
- **Uncertainty:** Conformalized Quantile Regression (heteroscedastic bands) plus **likelihood-ratio weights** `w(x)=P(untraded|x)/P(traded|x)` (Tibshirani et al., 2019) plus **Mondrian** calibration per rating bucket, with a pooled fallback when a bucket can't certify a level. Weighted quantiles are vectorised with sort + cumsum + searchsorted: O((n+m) log n).
- **Drift:** Adaptive Conformal (ACI), `α_{t+1} = α_t + γ(α − err_t)`.
- **OOD and receipts:** kNN distance, thresholded at the 99th calibration percentile.

## 5. Invariants, Concurrency & Edge Conditions
67 tests, including Hypothesis property tests: z-spread↔price round trip to 1e-9; par yields coupon; clean + accrued = dirty; price strictly decreasing in spread; lo ≤ mark ≤ hi; nested bands; worse rating never prices tighter; coverage ≥ nominal − 3σ on hidden truth and unseen universes; bit-identical refits; immutable engine, 8 concurrent threads = serial output.
**Adversarial:** fat-finger/negative prints, duplicate IDs, percent-coded coupons, NaNs, matured bonds (422, not 500), unseen sectors/issuers, OOD features (grade ≤ C), 20-day deep-discount zeros, negative rates, a sparse universe with 5% fat-fingers.

## 6. Empirical Benchmarks & Performance Metrics
Seed 7: 2,470 bonds, 3,626 prints, 1,185 untraded bonds scored on hidden truth.

| 90% bands | All | BBB+ & below | Median width |
|---|---|---|---|
| Split conformal | 87.0% | 74.7% | 57 bps |
| CQR | 91.3% | 84.9% | 77 bps |
| **NoCap** | **90.6%** | **89.8%** | 72 bps |

- MAE: 36.2 (matrix pricing) → 31.2 (ridge) → 29.0 (GBM) → **24.4 bps** (NoCap). Price MAE 0.55 per 100.
- Grades track error: MAE 6/12/23/64 bps for A/B/C/D.
- Spread shock ×1.35: static coverage 87.6% → **33.8%**; ACI holds **89.9%**.
- Unseen universes (3 + 1 stress): 90% coverage 90.7–94.4%.
- Latency: pricing p50 ≈ 12 µs, z-spread ≈ 0.1 ms, batch ≈ 2,500 bonds/s, `make run` ≈ 50–120 s.
- Env: 2 vCPU Linux, Python 3.13, pinned lockfile, valuation date 2026-12-04.

## 7. Trade-Off Analysis & Scalability Limits
- 8 quantile models cost fit time (~7 s) but buy heteroscedastic bands.
- Weight clipping [0.1, 10] adds slight bias but prevents effective-sample-size collapse (infinite bands).
- Split calibration spends 35% of labels; CV+ recovers them at K× cost.

**At 10×:** (1) single-bond latency (~65 ms) is per-tree Python overhead (9 × 600 trees) → compile trees (Treelite/ONNX), micro-batch requests. (2) The Python cash-flow loop dominates → columnar precomputed schedules, multiprocess z-spread solves. (3) Refits move to nightly batch; ACI covers intraday drift.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic) for scaffolding, code and docs; all output reviewed, tested and benchmarked.

**Flaws caught:**
1. Discount terms were cached on `id(curve)`; Python reuses ids after garbage collection, so a new curve could get stale prices. Cache removed.
2. YTM used ACT/365F exponents, so a par bond yielded 7.974%, not 8%. Fixed with street convention (`k + w` periods).
3. Hypothesis broke the YTM bracket on a 20-day deep-discount zero. The AI's first fix (`-0.99f`) overflowed (`0.01^-156 → inf`, `0·inf → NaN`). Final: base-0.5 bound, bracket expansion, typed `PricingError`.
4. A matured bond via the API reached the ridge as NaN → 500 instead of 422. Guard added.
5. Weighted Mondrian CQR produced **infinite** 95% bands for 128 bonds (small buckets × heavy weights). Fixed with pooled fallback and tighter clipping.
