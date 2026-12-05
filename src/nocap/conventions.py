"""Day-count conventions and coupon schedule generation.

Everything here is pure and deterministic: same inputs -> bit-identical outputs.
"""
from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    THIRTY_360 = "30/360"        # 30/360 US (Bond Basis)
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ICMA = "ACT/ACT"     # ICMA: needs the coupon period


def is_eom(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift a date by whole months, clamping to month end (and pinning to EOM if asked)."""
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    last = calendar.monthrange(y, m)[1]
    day = last if eom else min(d.day, last)
    return date(y, m, day)


def year_fraction(
    start: date,
    end: date,
    convention: DayCount | str,
    period_start: date | None = None,
    period_end: date | None = None,
    frequency: int = 1,
) -> float:
    """Year fraction between ``start`` and ``end`` under ``convention``.

    For ACT/ACT ICMA the reference coupon period (``period_start``, ``period_end``)
    and the coupon ``frequency`` are required.
    """
    conv = DayCount(convention)
    if end < start:
        return -year_fraction(end, start, conv, period_start, period_end, frequency)
    if conv is DayCount.ACT_360:
        return (end - start).days / 360.0
    if conv is DayCount.ACT_365F:
        return (end - start).days / 365.0
    if conv is DayCount.THIRTY_360:
        d1, d2 = start.day, end.day
        # 30/360 US bond basis (ISDA 2006 4.16(f))
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        return (
            360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
        ) / 360.0
    # ACT/ACT ICMA
    if period_start is None or period_end is None:
        raise ValueError("ACT/ACT ICMA needs the reference coupon period")
    period_days = (period_end - period_start).days
    if period_days <= 0:
        raise ValueError("invalid reference period")
    return (end - start).days / (period_days * frequency)


def coupon_schedule(issue: date, maturity: date, frequency: int) -> list[date]:
    """Coupon dates generated backward from maturity (short front stub).

    Returns the list of period boundaries *including* the issue date as the first
    accrual start, i.e. ``[issue_or_stub_start, c1, c2, ..., maturity]``.
    """
    if frequency not in (1, 2, 4, 12):
        raise ValueError(f"unsupported frequency {frequency}")
    if maturity <= issue:
        raise ValueError("maturity must be after issue")
    step = 12 // frequency
    eom = is_eom(maturity)
    dates = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -step * k, eom=eom)
        if d <= issue:
            break
        dates.append(d)
        k += 1
    dates.append(issue)
    dates.reverse()
    return dates
