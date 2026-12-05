"""End-to-end pipeline + evaluation harness (accuracy, calibration, drift, latency)."""
from __future__ import annotations

import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .conformal import CQR, AdaptiveConformal
from .data import load_inputs, prepare_market, validate_bonds
from .engine import LEVELS, EngineConfig, ValuationEngine, rating_bucket
from .market import DEFAULT_VALUATION_DATE, MarketConfig, generate_market
from .pricing import Bond, PricingError, ZeroCurve

BUCKET_NAMES = ["AAA to AA-", "A+ to A-", "BBB+ & below"]


def _covered(y, lo, hi) -> np.ndarray:
    return (y >= lo) & (y <= hi)


def fit_and_value(bonds, trades, curve, vd, cfg: EngineConfig = EngineConfig()):
    t0 = time.perf_counter()
    pm = prepare_market(bonds, trades, curve, vd)
    t1 = time.perf_counter()
    eng = ValuationEngine(cfg).fit(pm, curve, vd)
    t2 = time.perf_counter()
    targets = pm.bonds[~pm.bonds["bond_id"].isin(pm.observed["bond_id"])].reset_index(drop=True)
    vals = eng.value(targets)
    t3 = time.perf_counter()
    timings = {"prepare_s": t1 - t0, "fit_s": t2 - t1, "value_s": t3 - t2, "n_targets": len(targets)}
    return pm, eng, targets, vals, timings


def score_against_truth(eng: ValuationEngine, targets: pd.DataFrame, vals: pd.DataFrame,
                        truth: pd.DataFrame) -> dict:
    t = truth.set_index("bond_id").loc[targets["bond_id"]]
    ys, yp = t["true_spread_bps"].to_numpy(), t["true_clean_price"].to_numpy()
    ly = np.log(ys)
    out: dict = {"n_eval_bonds": int(len(ys))}

    # point accuracy
    acc = {}
    for name, p in eng.baseline_predictions(targets).items():
        err = np.exp(p) - ys
        acc[name] = {"mae_bps": float(np.mean(np.abs(err))), "rmse_bps": float(np.sqrt(np.mean(err**2))),
                     "median_ape_pct": float(np.median(np.abs(err) / ys) * 100)}
    acc["nocap_blend"]["price_mae"] = float(np.mean(np.abs(vals["clean_price"].to_numpy() - yp)))
    out["accuracy"] = acc

    # calibration of three interval methods at every level
    X = eng.features_for(targets)
    pt = eng.predict_log_spread(X)
    groups = rating_bucket(X["rating_notch"])
    cal = []
    for lv in LEVELS:
        tag = int(lv * 100)
        lo_n, hi_n = eng.split_[lv].interval(pt)
        qlo, qhi = eng.quant_[lv]
        c = eng.cqr_[lv]
        lo_c, hi_c = CQR(c.alpha, c.scores_, None).interval(qlo.predict(X), qhi.predict(X))
        lo_w, hi_w = vals[f"spread_lo_{tag}"].to_numpy(), vals[f"spread_hi_{tag}"].to_numpy()
        for method, cov, width in [
            ("split_conformal", _covered(ly, lo_n, hi_n), np.exp(hi_n) - np.exp(lo_n)),
            ("cqr", _covered(ly, lo_c, hi_c), np.exp(hi_c) - np.exp(lo_c)),
            ("nocap_weighted_mondrian_cqr", _covered(ys, lo_w, hi_w), hi_w - lo_w),
        ]:
            row = {"level": lv, "method": method, "coverage": float(cov.mean()),
                   "median_width_bps": float(np.median(width))}
            for g, gname in enumerate(BUCKET_NAMES):
                row[f"coverage[{gname}]"] = float(cov[groups == g].mean()) if (groups == g).any() else None
            cal.append(row)
    out["calibration"] = cal
    pc = _covered(yp, vals["price_lo_90"].to_numpy(), vals["price_hi_90"].to_numpy())
    out["price_coverage_90"] = float(pc.mean())
    out["bucket_counts"] = {n: int((groups == g).sum()) for g, n in enumerate(BUCKET_NAMES)}
    # interval score (Gneiting & Raftery) at 90%, lower is better
    lo, hi = vals["spread_lo_90"].to_numpy(), vals["spread_hi_90"].to_numpy()
    a = 0.1
    out["interval_score_90_bps"] = float(np.mean((hi - lo) + 2 / a * (lo - ys) * (ys < lo)
                                                 + 2 / a * (ys - hi) * (ys > hi)))
    out["grade_mix"] = vals["confidence_grade"].value_counts().sort_index().to_dict()
    gcov = {}
    for g in sorted(vals["confidence_grade"].unique()):
        m = (vals["confidence_grade"] == g).to_numpy()
        gcov[g] = {"n": int(m.sum()), "mae_bps": float(np.mean(np.abs(vals["spread_bps"].to_numpy()[m] - ys[m]))),
                   "coverage_90": float(_covered(ys[m], lo[m], hi[m]).mean())}
    out["by_grade"] = gcov
    out["_plot"] = {"ys": ys, "vals": vals, "groups": groups}
    return out


def drift_stream(eng: ValuationEngine, stream: pd.DataFrame, bonds: pd.DataFrame, curve: ZeroCurve,
                 level: float = 0.9, gamma: float = 0.015, window: int = 300) -> dict:
    """Replay a post-valuation trade stream with a regime shift: static CQR vs ACI."""
    s = stream[stream["bond_id"].isin(eng.market.cashflows)].reset_index(drop=True)
    y = np.empty(len(s))
    for i, (bid, px) in enumerate(zip(s["bond_id"], s["clean_price"])):
        try:
            y[i] = np.log(max(eng.market.cashflows[bid].z_spread(curve, float(px)) * 1e4, 1.0))
        except PricingError:
            y[i] = np.nan
    s, y = s[np.isfinite(y)].reset_index(drop=True), y[np.isfinite(y)]
    b = bonds.set_index("bond_id", drop=False).loc[s["bond_id"]].reset_index(drop=True)
    X = eng.features_for(b)
    qlo, qhi = eng.quant_[level]
    lo, hi = qlo.predict(X), qhi.predict(X)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    static_q = float(eng.cqr_[level].threshold(np.ones(1))[0])
    aci = AdaptiveConformal(1 - level, gamma, scores=eng.cal_scores_90_.copy()[-window:])
    cov_static, cov_aci, widths = [], [], []
    for i in range(len(y)):
        q = aci.threshold()
        cov_aci.append(bool(lo[i] - q <= y[i] <= hi[i] + q))
        cov_static.append(bool(lo[i] - static_q <= y[i] <= hi[i] + static_q))
        widths.append(float(np.exp(hi[i] + min(q, 3)) - np.exp(lo[i] - min(q, 3))))
        aci.update(cov_aci[-1], new_score=float(max(lo[i] - y[i], y[i] - hi[i])))
    cs, ca = np.array(cov_static), np.array(cov_aci)
    # the regime label is evaluation-only metadata; ACI never sees it
    stressed = (s["regime"] == "stress").to_numpy()
    shock = int(np.argmax(stressed)) if stressed.any() else len(s)
    roll = lambda v: pd.Series(v.astype(float)).rolling(200, min_periods=50).mean().to_numpy()  # noqa: E731
    return {
        "n_stream_trades": int(len(y)), "shock_index": shock, "target": level,
        "static_pre": float(cs[:shock].mean()), "static_post": float(cs[shock:].mean()),
        "aci_pre": float(ca[:shock].mean()), "aci_post": float(ca[shock:].mean()),
        "aci_post_last_half": float(ca[shock + (len(ca) - shock) // 2:].mean()),
        "_plot": {"static": roll(cs), "aci": roll(ca), "shock": shock, "day": s["day"].to_numpy()},
    }


def robustness(seeds: list[int], cfg: EngineConfig = EngineConfig(), **market_kw) -> list[dict]:
    """Fresh, unseen universes (different seeds / stress settings) -> coverage + error."""
    rows = []
    for seed in seeds:
        m = generate_market(MarketConfig(seed=seed, **market_kw))
        curve = ZeroCurve(m["curve"]["tenor_years"].to_numpy(), m["curve"]["zero_rate"].to_numpy())
        _, eng, targets, vals, _ = fit_and_value(validate_bonds(m["bonds"]), m["trades"], curve,
                                                 DEFAULT_VALUATION_DATE, cfg)
        t = m["truth"].set_index("bond_id").loc[targets["bond_id"]]
        ys = t["true_spread_bps"].to_numpy()
        row = {"seed": seed, **{k: v for k, v in market_kw.items()}, "n_eval": int(len(ys)),
               "mae_bps": float(np.mean(np.abs(vals["spread_bps"] - ys)))}
        for lv in LEVELS:
            tag = int(lv * 100)
            row[f"cov_{tag}"] = float(_covered(ys, vals[f"spread_lo_{tag}"], vals[f"spread_hi_{tag}"]).mean())
        rows.append(row)
    return rows


def latency_bench(eng: ValuationEngine, targets: pd.DataFrame, curve: ZeroCurve, vd: date,
                  n: int = 300) -> dict:
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(targets), n)
    b = targets.iloc[idx]
    t_cf, t_px, t_zs = [], [], []
    for r in b.itertuples(index=False):
        bond = Bond(r.bond_id, r.coupon, r.issue_date, r.maturity_date, r.frequency, r.day_count)
        t0 = time.perf_counter_ns(); cf = bond.cashflows(vd); t1 = time.perf_counter_ns()
        px = cf.clean(curve, 0.015); t2 = time.perf_counter_ns()
        cf.z_spread(curve, px); t3 = time.perf_counter_ns()
        t_cf.append(t1 - t0); t_px.append(t2 - t1); t_zs.append(t3 - t2)
    single = []
    for i in range(40):
        row = targets.iloc[[int(idx[i])]]
        t0 = time.perf_counter_ns(); eng.value(row, with_receipts=False); single.append(time.perf_counter_ns() - t0)
    t0 = time.perf_counter(); eng.value(targets, with_receipts=False); batch = time.perf_counter() - t0
    pct = lambda v, q: float(np.percentile(np.array(v) / 1e3, q))  # noqa: E731  (microseconds)
    return {
        "cashflow_build_us": {"p50": pct(t_cf, 50), "p99": pct(t_cf, 99)},
        "price_us": {"p50": pct(t_px, 50), "p99": pct(t_px, 99)},
        "z_spread_solve_us": {"p50": pct(t_zs, 50), "p99": pct(t_zs, 99)},
        "single_bond_valuation_ms": {"p50": pct(single, 50) / 1e3, "p99": pct(single, 99) / 1e3},
        "batch_valuation_bonds_per_s": float(len(targets) / batch),
        "batch_size": int(len(targets)),
    }


def run_pipeline(data_dir: Path, valuation_date: date = DEFAULT_VALUATION_DATE,
                 robustness_seeds: tuple[int, ...] = (101, 202, 303),
                 cfg: EngineConfig = EngineConfig(), log=print) -> dict:
    data_dir = Path(data_dir)
    bonds, trades, curve = load_inputs(data_dir)
    pm, eng, targets, vals, timings = fit_and_value(bonds, trades, curve, valuation_date, cfg)
    log(f"valued {len(vals)} untraded bonds  (fit {timings['fit_s']:.1f}s)")
    result = {"timings": timings, "trade_audit": {**pm.trade_audit, "dropped_robust_model_pass": eng.robust_dropped_},
              "rejected_bonds": len(pm.rejected_bonds), "valuations": vals, "engine": eng}
    if (data_dir / "truth.csv").exists():
        result["eval"] = score_against_truth(eng, targets, vals, pd.read_csv(data_dir / "truth.csv"))
        log("scored against hidden truth")
    if (data_dir / "stream.csv").exists():
        result["drift"] = drift_stream(eng, pd.read_csv(data_dir / "stream.csv", dtype={"bond_id": str}),
                                       pm.bonds, curve)
        log("replayed regime-shift stream (static vs adaptive conformal)")
    if robustness_seeds:
        result["robustness"] = robustness(list(robustness_seeds), cfg)
        result["stress"] = robustness([404], cfg, n_issuers=180, fat_finger_rate=0.05)
        log("out-of-sample universes + sparse/dirty stress universe done")
    result["latency"] = latency_bench(eng, targets, curve, valuation_date)
    log("latency benchmark done")
    return result
