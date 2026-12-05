"""Synthetic Indian corporate-bond market with a *hidden* ground truth.

Why synthetic? Real OTC marks for untraded bonds are unobservable by definition, so
the only way to *prove* an interval is calibrated is a world where we know the truth.
The generator is deliberately nasty in the ways the real market is:

* Selection bias: illiquid bonds are smaller, lower-rated and from riskier sectors,
  so the bonds we must price look different from the bonds we learn from
  (covariate shift).
* Heteroscedastic noise: spread uncertainty scales with credit risk.
* Issuer clustering: bonds of one issuer share a latent credit shock.
* Microstructure noise and fat-finger prints in the trade tape.
* A later trade stream with a regime shift (spread blow-out) for online recalibration.

The pricing pipeline only ever reads ``bonds.csv``, ``trades.csv``, ``curve.csv`` and
``stream.csv``. ``truth.csv`` is read exclusively by the evaluator.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .pricing import Bond, ZeroCurve

RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "B"]
RATING_TO_NOTCH = {r: i for i, r in enumerate(RATINGS)}
SECTORS = {  # sector -> (spread premium bps, liquidity bonus)
    "PSU": (-15.0, 0.6),
    "Banking": (0.0, 0.5),
    "NBFC": (35.0, 0.0),
    "Housing Finance": (30.0, -0.1),
    "Infrastructure": (25.0, -0.1),
    "Manufacturing": (10.0, 0.0),
    "Real Estate": (70.0, -0.4),
    "Microfinance": (60.0, -0.5),
}
DEFAULT_VALUATION_DATE = date(2026, 12, 4)


@dataclass(frozen=True)
class MarketConfig:
    seed: int = 7
    n_issuers: int = 450
    valuation_date: date = DEFAULT_VALUATION_DATE
    stream_days: int = 60
    stream_trades_per_day: int = 40
    shock_day: int = 30           # regime shift starts on this stream day
    shock_multiplier: float = 1.35
    fat_finger_rate: float = 0.01


def gsec_curve(shift_bps: float = 0.0) -> ZeroCurve:
    """Nelson-Siegel shaped G-Sec zero curve sampled on standard tenors."""
    tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30], dtype=float)
    b0, b1, b2, tau = 0.0715, -0.0105, 0.004, 2.2
    x = tenors / tau
    ns = b0 + b1 * (1 - np.exp(-x)) / x + b2 * ((1 - np.exp(-x)) / x - np.exp(-x))
    return ZeroCurve(tenors, ns + shift_bps / 1e4)


def true_log_spread(df: pd.DataFrame, issuer_effect: np.ndarray, idio: np.ndarray) -> np.ndarray:
    """Structural spread model (log bps). Hidden from the learner."""
    k = df["rating"].map(RATING_TO_NOTCH).to_numpy(float)
    sector_prem = df["sector"].map(lambda s: SECTORS[s][0]).to_numpy(float)
    mat = df["residual_maturity"].to_numpy(float)
    size = df["issue_size_cr"].to_numpy(float)
    base = 38.0 * np.exp(0.27 * k)
    term = (6.0 + 2.5 * k) * np.log1p(mat) - 0.9 * k * np.maximum(mat - 7, 0) ** 0.5
    secured = np.where(df["secured"].to_numpy() == 1, -0.12 * base, 0.0)
    size_prem = 22.0 * np.clip(np.log(2000.0 / size), 0, None) / np.log(2000.0 / 25.0)
    level = np.maximum(base + sector_prem + term + secured + size_prem, 5.0)
    return np.log(level) + issuer_effect + idio


def generate_market(cfg: MarketConfig = MarketConfig()) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    vd = cfg.valuation_date
    curve = gsec_curve()

    # ---- issuers -------------------------------------------------------------
    sectors = list(SECTORS)
    iss = pd.DataFrame({
        "issuer_id": [f"ISS{i:04d}" for i in range(cfg.n_issuers)],
        "sector": rng.choice(sectors, cfg.n_issuers, p=[.12, .14, .2, .1, .12, .14, .09, .09]),
    })
    # rating skews by sector (PSU/Banking higher quality)
    skew = iss["sector"].map({"PSU": -3, "Banking": -2, "Real Estate": 2, "Microfinance": 2}).fillna(0)
    notch = np.clip(np.round(rng.gamma(2.2, 1.6, cfg.n_issuers) + skew.to_numpy() - 0.5), 0, 12)
    iss["rating"] = [RATINGS[int(n)] for n in notch]
    # latent issuer credit shock, larger for riskier names
    iss["issuer_effect"] = rng.normal(0, 0.10 + 0.012 * notch)
    iss["liq_issuer"] = rng.normal(0, 0.5, cfg.n_issuers)

    # ---- bonds ---------------------------------------------------------------
    rows = []
    for _, r in iss.iterrows():
        for _ in range(1 + rng.poisson(4.5)):
            tenor_years = int(rng.choice([2, 3, 5, 7, 10, 15], p=[.15, .25, .3, .15, .1, .05]))
            age_days = int(rng.integers(30, 365 * tenor_years))
            issue = vd - timedelta(days=age_days)
            mat = date(issue.year + tenor_years, issue.month, min(issue.day, 28))
            if mat <= vd + timedelta(days=20):
                continue
            rows.append({
                "issuer_id": r.issuer_id, "sector": r.sector, "rating": r.rating,
                "issue_date": issue, "maturity_date": mat,
                "frequency": int(rng.choice([1, 2], p=[.75, .25])),
                "day_count": str(rng.choice(["ACT/365F", "ACT/ACT", "30/360"], p=[.6, .3, .1])),
                "issue_size_cr": float(np.round(np.exp(rng.normal(np.log(300), 1.0)).clip(25, 5000), 0)),
                "secured": int(rng.random() < 0.45),
            })
    bonds = pd.DataFrame(rows)
    bonds.insert(0, "bond_id", [f"INE{cfg.seed:03d}{i:06d}" for i in range(len(bonds))])
    bonds["residual_maturity"] = (pd.to_datetime(bonds["maturity_date"]) - pd.Timestamp(vd)).dt.days / 365.0
    eff = bonds["issuer_id"].map(iss.set_index("issuer_id")["issuer_effect"]).to_numpy()
    k = bonds["rating"].map(RATING_TO_NOTCH).to_numpy(float)
    idio = rng.normal(0, 0.06 + 0.006 * k)
    log_s = true_log_spread(bonds, eff, idio)
    true_spread_bps = np.exp(log_s)

    # coupon ~ par yield at issue (G-sec at original tenor + spread + noise)
    orig_tenor = (pd.to_datetime(bonds["maturity_date"]) - pd.to_datetime(bonds["issue_date"])).dt.days / 365
    coupon = curve.zero(orig_tenor.to_numpy()) + true_spread_bps / 1e4 + rng.normal(0, 0.004, len(bonds))
    bonds["coupon"] = np.round(np.clip(coupon, 0.055, 0.16) * 400) / 400  # 25bp grid

    # true clean prices
    true_clean = np.empty(len(bonds))
    cfs = []
    for i, b in enumerate(bonds.itertuples()):
        cf = Bond(b.bond_id, b.coupon, b.issue_date, b.maturity_date, b.frequency, b.day_count).cashflows(vd)
        cfs.append(cf)
        true_clean[i] = cf.clean(curve, true_spread_bps[i] / 1e4)

    # ---- liquidity & trade tape ----------------------------------------------
    liq = (
        0.55 + 0.85 * np.log(bonds["issue_size_cr"] / 300)
        - 0.22 * k
        + bonds["sector"].map(lambda s: SECTORS[s][1]).to_numpy()
        + bonds["issuer_id"].map(iss.set_index("issuer_id")["liq_issuer"]).to_numpy()
        - 0.15 * (pd.to_datetime(vd) - pd.to_datetime(bonds["issue_date"])).dt.days.to_numpy() / 365
    )
    n_trades = rng.poisson(np.exp(liq))
    trades = []
    for i, n in enumerate(n_trades):
        for _ in range(min(int(n), 25)):
            qty = float(np.round(np.exp(rng.normal(np.log(10), 0.8)).clip(1, 200), 1))
            noise_bps = rng.normal(0, (4.0 + 0.6 * k[i]) / np.sqrt(qty / 10))
            s = true_spread_bps[i] + noise_bps
            px = float(cfs[i].clean(curve, s / 1e4))
            if rng.random() < cfg.fat_finger_rate:
                px = px * float(rng.choice([0.9, 1.1, 0.1]))  # fat-finger print
            trades.append({
                "bond_id": bonds.bond_id.iat[i],
                "trade_date": vd - timedelta(days=int(rng.integers(0, 30))),
                "clean_price": round(px, 4), "quantity_cr": qty,
            })
    trades = pd.DataFrame(trades).sort_values(["trade_date", "bond_id"], kind="stable").reset_index(drop=True)

    traded = set(trades["bond_id"])
    truth = pd.DataFrame({
        "bond_id": bonds["bond_id"], "true_spread_bps": true_spread_bps,
        "true_clean_price": true_clean, "is_traded": bonds["bond_id"].isin(traded).astype(int),
    })

    # ---- post-valuation stream with a regime shift (for online recalibration) -
    liquid_idx = np.flatnonzero(bonds["bond_id"].isin(traded).to_numpy())
    stream = []
    for d in range(cfg.stream_days):
        mult = cfg.shock_multiplier if d >= cfg.shock_day else 1.0
        for i in rng.choice(liquid_idx, cfg.stream_trades_per_day):
            qty = float(np.round(np.exp(rng.normal(np.log(10), 0.8)).clip(1, 200), 1))
            s = true_spread_bps[i] * mult + rng.normal(0, (4.0 + 0.6 * k[i]) / np.sqrt(qty / 10))
            stream.append({"day": d, "regime": "stress" if d >= cfg.shock_day else "calm",
                           "bond_id": bonds.bond_id.iat[i],
                           "clean_price": round(float(cfs[i].clean(curve, s / 1e4)), 4),
                           "quantity_cr": qty})
    stream = pd.DataFrame(stream)

    curve_df = pd.DataFrame({"tenor_years": curve.tenors, "zero_rate": curve.rates})
    out_cols = ["bond_id", "issuer_id", "sector", "rating", "coupon", "issue_date", "maturity_date",
                "frequency", "day_count", "issue_size_cr", "secured"]
    return {"bonds": bonds[out_cols], "trades": trades, "curve": curve_df,
            "stream": stream, "truth": truth}


def write_market(market: dict[str, pd.DataFrame], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, df in market.items():
        df.to_csv(directory / f"{name}.csv", index=False, float_format="%.10g")
