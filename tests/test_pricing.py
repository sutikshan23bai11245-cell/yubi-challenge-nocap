"""Pricing invariants: exact numerical parity, monotonicity, round-trips, edge cases."""
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nocap.pricing import Bond, PricingError, ZeroCurve

SETTLE = date(2026, 12, 4)


def test_par_bond_yields_its_coupon_on_coupon_date():
    for freq, dc in [(1, "ACT/365F"), (2, "30/360"), (2, "ACT/ACT"), (4, "ACT/360")]:
        b = Bond("par", 0.0825, date(2024, 12, 4), date(2031, 12, 4), freq, dc)
        assert b.cashflows(SETTLE).ytm(100.0, freq) == pytest.approx(0.0825, abs=1e-12)


def test_zero_coupon_is_pure_discount(flat_curve):
    b = Bond("zcb", 0.0, date(2025, 1, 1), date(2031, 12, 4))
    cf = b.cashflows(SETTLE)
    t = (date(2031, 12, 4) - SETTLE).days / 365
    assert cf.accrued == 0.0 and cf.amounts.sum() == 100.0
    assert cf.clean(flat_curve, 0.0) == pytest.approx(100 * np.exp(-0.07 * t), rel=1e-14)


def test_coupon_on_settlement_date_is_paid():
    b = Bond("x", 0.08, date(2024, 12, 4), date(2028, 12, 4), 1, "ACT/365F")
    cf = b.cashflows(SETTLE)
    assert cf.accrued == 0.0 and len(cf.times) == 2 and cf.times[0] > 0


def test_bond_maturing_tomorrow(flat_curve):
    b = Bond("x", 0.09, date(2025, 12, 5), SETTLE + timedelta(days=1), 1, "ACT/365F")
    cf = b.cashflows(SETTLE)
    assert cf.dirty(flat_curve, 0.0) == pytest.approx(109 * np.exp(-0.07 / 365), rel=1e-12)


def test_accrued_known_value_30_360():
    b = Bond("x", 0.08, date(2024, 1, 15), date(2029, 1, 15), 2, "30/360")
    assert b.cashflows(date(2026, 4, 15)).accrued == pytest.approx(2.0, abs=1e-12)   # 3 of 6 months


def test_front_stub_coupon_is_pro_rata():
    b = Bond("x", 0.08, date(2024, 1, 20), date(2029, 1, 15), 2, "ACT/ACT")
    cf = b.cashflows(date(2024, 3, 1))
    assert cf.amounts[0] == pytest.approx(4.0 * 177 / 182)      # 177-day stub in a 182-day period
    assert cf.amounts[1] == pytest.approx(4.0)


@pytest.mark.parametrize("bad", [
    dict(coupon=float("nan")), dict(coupon=-0.01), dict(coupon=1.5),
    dict(maturity_date=date(2020, 1, 1)), dict(frequency=3), dict(day_count="BUS/252"),
])
def test_invalid_bonds_rejected(bad):
    kw = dict(bond_id="x", coupon=0.08, issue_date=date(2024, 1, 1), maturity_date=date(2030, 1, 1),
              frequency=1, day_count="ACT/365F")
    kw.update(bad)
    with pytest.raises((PricingError, ValueError)):
        Bond(**kw)


def test_matured_bond_and_bad_price_rejected(flat_curve):
    with pytest.raises(PricingError):
        Bond("x", 0.08, date(2020, 1, 1), SETTLE).cashflows(SETTLE)
    cf = Bond("x", 0.08, date(2024, 1, 1), date(2030, 1, 1)).cashflows(SETTLE)
    for px in [0.0, -5.0, float("nan"), 1e6]:
        with pytest.raises(PricingError):
            cf.z_spread(flat_curve, px)


def test_negative_rates_supported():
    curve = ZeroCurve(np.array([0.5, 10.0]), np.array([-0.005, 0.002]))
    cf = Bond("x", 0.0, date(2025, 1, 1), date(2028, 1, 1)).cashflows(SETTLE)
    assert cf.clean(curve, 0.0) > 99.0
    assert cf.z_spread(curve, cf.clean(curve, -0.001)) == pytest.approx(-0.001, abs=1e-12)


bond_strategy = st.builds(
    lambda c, yrs, freq, dc, age: Bond("h", c, SETTLE - timedelta(days=age),
                                       SETTLE - timedelta(days=age) + timedelta(days=int(yrs * 365) + age + 1),
                                       freq, dc),
    st.floats(0.0, 0.2), st.floats(0.05, 30), st.sampled_from([1, 2, 4, 12]),
    st.sampled_from(["ACT/365F", "ACT/ACT", "30/360", "ACT/360"]), st.integers(0, 3000),
)


@settings(max_examples=150, deadline=None)
@given(bond_strategy, st.floats(-0.01, 0.15), st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_in_spread(bond, s, ds):
    cf = bond.cashflows(SETTLE)
    curve = ZeroCurve(np.array([0.25, 30.0]), np.array([0.06, 0.072]))
    p0, p1 = cf.dirty(curve, np.array([s, s + ds]))
    assert p1 < p0
    assert cf.clean(curve, s) + cf.accrued == pytest.approx(cf.dirty(curve, s), abs=1e-12)


@settings(max_examples=150, deadline=None)
@given(bond_strategy, st.floats(-0.005, 0.12))
def test_z_spread_round_trip_is_exact(bond, s):
    cf = bond.cashflows(SETTLE)
    curve = ZeroCurve(np.array([0.25, 30.0]), np.array([0.06, 0.072]))
    px = cf.clean(curve, s)
    s_back = cf.z_spread(curve, px)
    assert cf.clean(curve, s_back) == pytest.approx(px, abs=1e-9)   # price parity to 1e-9 per 100


@settings(max_examples=100, deadline=None)
@given(bond_strategy, st.floats(70, 130))
def test_ytm_round_trip(bond, px):
    cf = bond.cashflows(SETTLE)
    try:
        y = cf.ytm(px, bond.frequency)
    except PricingError:
        # only allowed when the price implies a yield below -50%/period-rate (e.g. a
        # 20-day zero bought at 104): a clean, typed refusal instead of a crash
        n = np.arange(len(cf.amounts)) + cf.w
        assert float(cf.amounts @ 0.5 ** (-n)) <= px + cf.accrued
        return
    n = np.arange(len(cf.amounts)) + cf.w
    assert float(cf.amounts @ (1 + y / bond.frequency) ** (-n)) == pytest.approx(px + cf.accrued, rel=1e-10)


def test_vectorised_price_matches_scalar(flat_curve):
    cf = Bond("x", 0.075, date(2024, 3, 1), date(2034, 3, 1), 2, "ACT/ACT").cashflows(SETTLE)
    spreads = np.linspace(-0.005, 0.05, 101)
    vec = cf.clean(flat_curve, spreads)
    np.testing.assert_allclose(vec, [cf.clean(flat_curve, float(s)) for s in spreads], rtol=1e-13)
