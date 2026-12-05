"""Deterministic bond pricing: zero curve, cash flows, clean/dirty price, z-spread, yield.

Conventions
-----------
* Curve: continuously-compounded zero rates, linear interpolation, flat extrapolation.
* Discount time: ACT/365F from settlement to each cash-flow date.
* Price is per 100 face. ``clean = dirty - accrued``.
* A coupon falling exactly on the settlement date is treated as already paid
  (excluded from cash flows, accrued = 0).
* Spread ``s`` is a z-spread (decimal, continuous): DF(t) = exp(-(z(t) + s) t).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import brentq

from .conventions import DayCount, add_months, coupon_schedule, is_eom, year_fraction


class PricingError(ValueError):
    """Raised for inputs that cannot be priced (matured bond, bad price...)."""


@dataclass(frozen=True)
class ZeroCurve:
    tenors: np.ndarray  # years, strictly increasing
    rates: np.ndarray   # continuous zero rates (decimal)

    def __post_init__(self) -> None:
        t = np.asarray(self.tenors, dtype=float)
        r = np.asarray(self.rates, dtype=float)
        if t.ndim != 1 or t.shape != r.shape or len(t) < 2:
            raise ValueError("curve needs >= 2 matching tenor/rate points")
        if np.any(np.diff(t) <= 0) or not np.all(np.isfinite(r)):
            raise ValueError("tenors must be strictly increasing and rates finite")
        object.__setattr__(self, "tenors", t)
        object.__setattr__(self, "rates", r)

    def zero(self, t: np.ndarray | float) -> np.ndarray:
        return np.interp(np.asarray(t, dtype=float), self.tenors, self.rates)

    def df(self, t: np.ndarray | float, spread: float = 0.0) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(-(self.zero(t) + spread) * t)


@dataclass(frozen=True)
class Bond:
    bond_id: str
    coupon: float            # annual coupon rate, decimal (0.0 = zero-coupon)
    issue_date: date
    maturity_date: date
    frequency: int = 1
    day_count: str = DayCount.ACT_365F.value

    def __post_init__(self) -> None:
        if not np.isfinite(self.coupon) or self.coupon < 0 or self.coupon > 1:
            raise PricingError(f"{self.bond_id}: coupon must be in [0, 1], got {self.coupon}")
        if self.maturity_date <= self.issue_date:
            raise PricingError(f"{self.bond_id}: maturity must be after issue")
        DayCount(self.day_count)  # validates
        if self.frequency not in (1, 2, 4, 12):
            raise PricingError(f"{self.bond_id}: unsupported frequency {self.frequency}")

    def cashflows(self, settle: date) -> "CashflowSet":
        if settle >= self.maturity_date:
            raise PricingError(f"{self.bond_id}: matured on/before settlement")
        if settle < self.issue_date:
            raise PricingError(f"{self.bond_id}: settlement before issue")
        sched = coupon_schedule(self.issue_date, self.maturity_date, self.frequency)
        step = 12 // self.frequency
        conv = DayCount(self.day_count)
        times, amounts, accrued, w = [], [], 0.0, 1.0
        eom = is_eom(self.maturity_date)
        n_periods = len(sched) - 1
        for i, (start, end) in enumerate(zip(sched[:-1], sched[1:])):
            # Notional regular start of this period (same backward roll as the schedule).
            ref_start = add_months(self.maturity_date, -step * (n_periods - i), eom=eom)
            regular = i > 0 or start == ref_start
            # Regular periods pay exactly c/f; a short front stub pays pro-rata.
            frac = (1.0 / self.frequency) if regular else year_fraction(
                start, end, conv, ref_start, end, self.frequency
            )
            cpn = 100.0 * self.coupon * frac
            if start <= settle < end:
                accrued = 100.0 * self.coupon * year_fraction(
                    start, settle, conv, ref_start, end, self.frequency
                )
                w = (end - settle).days / (end - ref_start).days
            if end > settle:
                times.append((end - settle).days / 365.0)
                amounts.append(cpn + (100.0 if end == self.maturity_date else 0.0))
        return CashflowSet(np.array(times), np.array(amounts), float(accrued), float(w))


@dataclass(frozen=True)
class CashflowSet:
    times: np.ndarray
    amounts: np.ndarray
    accrued: float
    w: float = 1.0  # fraction of the current coupon period still to run (street convention)

    def dirty(self, curve: ZeroCurve, spread: float | np.ndarray = 0.0) -> np.ndarray | float:
        """Dirty price; vectorised over ``spread``."""
        zt = curve.zero(self.times) * self.times
        s = np.asarray(spread, dtype=float)
        out = np.exp(-(zt[None, :] + s.reshape(-1, 1) * self.times[None, :])) @ self.amounts
        return float(out[0]) if s.ndim == 0 else out

    def clean(self, curve: ZeroCurve, spread: float | np.ndarray = 0.0):
        return self.dirty(curve, spread) - self.accrued

    def z_spread(self, curve: ZeroCurve, clean_price: float) -> float:
        if not np.isfinite(clean_price) or clean_price <= 0:
            raise PricingError(f"invalid clean price {clean_price}")
        target = clean_price + self.accrued
        f = lambda s: self.dirty(curve, s) - target  # noqa: E731 (strictly decreasing)
        lo, hi = -0.20, 2.00
        if f(lo) < 0 or f(hi) > 0:
            raise PricingError(f"price {clean_price:.4f} implies a spread outside [-20%, 200%]")
        return float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))

    def ytm(self, clean_price: float, frequency: int) -> float:
        """Street-convention yield to maturity, compounded ``frequency`` times a year.

        Cash flow k is discounted over ``k + w`` periods, where ``w`` is the fraction
        of the current coupon period remaining.
        """
        target = clean_price + self.accrued
        n = np.arange(len(self.amounts)) + self.w
        f = lambda y: float(self.amounts @ (1 + y / frequency) ** (-n)) - target  # noqa: E731
        lo, hi = -0.5 * frequency, 1.0  # base 0.5: no overflow even for 360 periods
        while f(hi) > 0:  # short, deep-discount bonds can yield > 100%: grow the bracket
            hi *= 4.0
            if hi > 1e4:
                raise PricingError(f"no yield found for price {clean_price}")
        if f(lo) < 0:
            raise PricingError(f"no yield found for price {clean_price}")
        return float(brentq(f, lo, hi, xtol=1e-14, maxiter=500))

    def spread_dv01(self, curve: ZeroCurve, spread: float) -> float:
        """Price change (per 100) for a 1bp widening of the spread (positive number)."""
        up, dn = self.dirty(curve, np.array([spread + 1e-4, spread - 1e-4]))
        return float((dn - up) / 2.0)
