"""Day counts and schedules: textbook values + structural invariants."""
from datetime import date, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nocap.conventions import DayCount, add_months, coupon_schedule, year_fraction


@pytest.mark.parametrize("start,end,expected", [
    (date(2026, 1, 31), date(2026, 2, 28), 28 / 360),   # d1=31 -> 30; Feb end not adjusted
    (date(2026, 1, 30), date(2026, 3, 31), 60 / 360),   # d2=31 and d1>=30 -> 30
    (date(2026, 1, 15), date(2026, 7, 15), 0.5),
    (date(2025, 1, 1), date(2026, 1, 1), 1.0),
])
def test_thirty_360_us(start, end, expected):
    assert year_fraction(start, end, DayCount.THIRTY_360) == pytest.approx(expected, abs=1e-15)


def test_actual_conventions():
    a, b = date(2024, 1, 1), date(2025, 1, 1)   # 366 days (leap year)
    assert year_fraction(a, b, "ACT/365F") == pytest.approx(366 / 365)
    assert year_fraction(a, b, "ACT/360") == pytest.approx(366 / 360)
    # ACT/ACT ICMA: a full regular period is exactly 1/frequency
    assert year_fraction(date(2026, 1, 15), date(2026, 7, 15), "ACT/ACT",
                         date(2026, 1, 15), date(2026, 7, 15), 2) == pytest.approx(0.5)


def test_icma_needs_reference_period():
    with pytest.raises(ValueError):
        year_fraction(date(2026, 1, 1), date(2026, 2, 1), "ACT/ACT")


def test_add_months_clamps_and_pins_eom():
    assert add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2026, 2, 28), 1, eom=True) == date(2026, 3, 31)
    assert add_months(date(2026, 3, 15), -15) == date(2024, 12, 15)


dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2060, 12, 31))


@given(dates, st.integers(1, 365 * 30), st.sampled_from([1, 2, 4, 12]))
def test_schedule_invariants(issue, days, freq):
    maturity = issue + timedelta(days=days)
    s = coupon_schedule(issue, maturity, freq)
    assert s[0] == issue and s[-1] == maturity
    assert all(a < b for a, b in zip(s, s[1:])), "dates strictly increasing"
    # every period except a possible front stub is one regular period long (<= 12/f months)
    assert all((b - a).days <= 31 * 12 // freq + 1 for a, b in zip(s, s[1:]))


@given(dates, dates, dates, st.sampled_from(["ACT/365F", "ACT/360", "30/360"]))
def test_year_fraction_additive_and_antisymmetric(a, b, c, conv):
    a, b, c = sorted([a, b, c])
    if conv != "30/360":  # 30/360 is not additive across month-end adjustments by design
        assert year_fraction(a, c, conv) == pytest.approx(year_fraction(a, b, conv) + year_fraction(b, c, conv))
    assert year_fraction(c, a, conv) == pytest.approx(-year_fraction(a, c, conv))
