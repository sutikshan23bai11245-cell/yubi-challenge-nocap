"""Input loading, schema validation and trade-tape cleaning.

Input contract (CSV, see README):
  bonds.csv   bond_id, issuer_id, sector, rating, coupon, issue_date, maturity_date,
              frequency, day_count, issue_size_cr, secured
  trades.csv  bond_id, trade_date, clean_price, quantity_cr
  curve.csv   tenor_years, zero_rate
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .conventions import DayCount
from .market import RATING_TO_NOTCH
from .pricing import Bond, CashflowSet, PricingError, ZeroCurve

BOND_COLS = ["bond_id", "issuer_id", "sector", "rating", "coupon", "issue_date", "maturity_date",
             "frequency", "day_count", "issue_size_cr", "secured"]
TRADE_COLS = ["bond_id", "trade_date", "clean_price", "quantity_cr"]

SPREAD_FLOOR_BPS = 1.0       # spreads are modelled in log space
SPREAD_CAP_BPS = 5000.0      # beyond this a print is treated as erroneous
FAT_FINGER_MADS = 5.0


class DataValidationError(ValueError):
    pass


def _require(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise DataValidationError(f"{name}: missing columns {missing}")


def validate_bonds(bonds: pd.DataFrame) -> pd.DataFrame:
    _require(bonds, BOND_COLS, "bonds")
    b = bonds[BOND_COLS].copy()
    if b["bond_id"].isna().any() or b["bond_id"].duplicated().any():
        dup = b.loc[b["bond_id"].duplicated(), "bond_id"].tolist()[:5]
        raise DataValidationError(f"bonds: bond_id must be unique and non-null (dupes: {dup})")
    bad_rating = ~b["rating"].isin(list(RATING_TO_NOTCH))
    if bad_rating.any():
        raise DataValidationError(f"bonds: unknown ratings {sorted(b.loc[bad_rating, 'rating'].unique())}")
    for c in ["coupon", "issue_size_cr", "frequency", "secured"]:
        b[c] = pd.to_numeric(b[c], errors="coerce")
        if b[c].isna().any() or not np.isfinite(b[c]).all():
            raise DataValidationError(f"bonds: non-numeric / missing values in '{c}'")
    if ((b["coupon"] < 0) | (b["coupon"] > 1)).any():
        raise DataValidationError("bonds: coupon must be a decimal rate in [0, 1]")
    if (b["issue_size_cr"] <= 0).any():
        raise DataValidationError("bonds: issue_size_cr must be positive")
    bad_dc = ~b["day_count"].isin([d.value for d in DayCount])
    if bad_dc.any():
        raise DataValidationError(f"bonds: unknown day counts {sorted(b.loc[bad_dc, 'day_count'].unique())}")
    for c in ["issue_date", "maturity_date"]:
        b[c] = pd.to_datetime(b[c], errors="coerce").dt.date
        if b[c].isna().any():
            raise DataValidationError(f"bonds: unparseable dates in '{c}'")
    b["frequency"] = b["frequency"].astype(int)
    b["secured"] = b["secured"].astype(int)
    b["sector"] = b["sector"].fillna("UNKNOWN").astype(str)
    b["issuer_id"] = b["issuer_id"].fillna("UNKNOWN").astype(str)
    return b.reset_index(drop=True)


def load_inputs(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame, ZeroCurve]:
    directory = Path(directory)
    bonds = validate_bonds(pd.read_csv(directory / "bonds.csv", dtype={"bond_id": str, "issuer_id": str}))
    trades = pd.read_csv(directory / "trades.csv", dtype={"bond_id": str})
    _require(trades, TRADE_COLS, "trades")
    curve_df = pd.read_csv(directory / "curve.csv")
    _require(curve_df, ["tenor_years", "zero_rate"], "curve")
    curve_df = curve_df.sort_values("tenor_years")
    curve = ZeroCurve(curve_df["tenor_years"].to_numpy(), curve_df["zero_rate"].to_numpy())
    return bonds, trades, curve


@dataclass(frozen=True)
class PreparedMarket:
    bonds: pd.DataFrame            # validated, priceable bonds (+ cashflow objects)
    observed: pd.DataFrame         # one row per traded bond: obs_spread_bps, n_trades, qty
    rejected_bonds: pd.DataFrame   # bonds we refuse to value, with a reason
    trade_audit: dict              # counts of dropped prints by reason
    cashflows: dict                # bond_id -> CashflowSet


def prepare_market(bonds: pd.DataFrame, trades: pd.DataFrame, curve: ZeroCurve,
                   valuation_date: date) -> PreparedMarket:
    """Build cash flows, convert prints to z-spreads, and scrub the tape."""
    cashflows: dict[str, CashflowSet] = {}
    rejected = []
    for b in bonds.itertuples(index=False):
        try:
            cashflows[b.bond_id] = Bond(b.bond_id, float(b.coupon), b.issue_date, b.maturity_date,
                                        int(b.frequency), b.day_count).cashflows(valuation_date)
        except PricingError as e:
            rejected.append({"bond_id": b.bond_id, "reason": str(e)})
    ok = bonds[bonds["bond_id"].isin(cashflows)].reset_index(drop=True)

    t = trades[TRADE_COLS].copy()
    t["clean_price"] = pd.to_numeric(t["clean_price"], errors="coerce")
    t["quantity_cr"] = pd.to_numeric(t["quantity_cr"], errors="coerce")
    audit = {"input_prints": int(len(t))}
    mask = t["bond_id"].isin(cashflows) & t["clean_price"].gt(0) & t["quantity_cr"].gt(0)
    audit["dropped_invalid_or_unknown_bond"] = int((~mask).sum())
    t = t[mask].reset_index(drop=True)

    spreads = np.full(len(t), np.nan)
    for i, (bid, px) in enumerate(zip(t["bond_id"], t["clean_price"])):
        try:
            spreads[i] = cashflows[bid].z_spread(curve, float(px)) * 1e4
        except PricingError:
            pass
    t["spread_bps"] = spreads
    band = t["spread_bps"].between(-200.0, SPREAD_CAP_BPS)
    audit["dropped_out_of_band_spread"] = int((~band).sum())
    t = t[band].reset_index(drop=True)

    # robust per-bond fat-finger filter (needs >= 3 prints to have an opinion)
    med = t.groupby("bond_id")["spread_bps"].transform("median")
    mad = t.groupby("bond_id")["spread_bps"].transform(lambda s: (s - s.median()).abs().median())
    cnt = t.groupby("bond_id")["spread_bps"].transform("size")
    z = (t["spread_bps"] - med).abs() / (1.4826 * mad + 2.0)
    outlier = (cnt >= 3) & (z > FAT_FINGER_MADS)
    audit["dropped_fat_finger_mad"] = int(outlier.sum())
    t = t[~outlier]

    t = t.assign(wq=t["spread_bps"] * t["quantity_cr"])
    g = t.groupby("bond_id")
    observed = pd.DataFrame({
        "obs_spread_bps": g["wq"].sum() / g["quantity_cr"].sum(),
        "n_trades": g.size(),
        "traded_qty_cr": g["quantity_cr"].sum(),
    }).reset_index()
    observed["obs_spread_bps"] = observed["obs_spread_bps"].clip(lower=SPREAD_FLOOR_BPS)
    audit["clean_prints"] = int(len(t))
    audit["observed_bonds"] = int(len(observed))
    return PreparedMarket(ok, observed, pd.DataFrame(rejected, columns=["bond_id", "reason"]),
                          audit, cashflows)
