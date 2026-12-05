"""System invariants of the full valuation engine (the guarantees we defend live)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from nocap.data import DataValidationError, prepare_market, validate_bonds
from nocap.engine import LEVELS, ValuationEngine
from nocap.market import RATINGS, MarketConfig, generate_market

from .conftest import VD, curve_from


def test_outputs_are_finite_positive_and_ordered(fitted):
    v = fitted["vals"]
    num = v.select_dtypes("number")
    assert np.isfinite(num.to_numpy()).all()
    assert (v["clean_price"] > 0).all() and (v["spread_bps"] > 0).all()
    for lv in LEVELS:
        t = int(lv * 100)
        assert (v[f"spread_lo_{t}"] <= v["spread_bps"]).all() and (v["spread_bps"] <= v[f"spread_hi_{t}"]).all()
        assert (v[f"price_lo_{t}"] <= v["clean_price"] + 1e-9).all()
        assert (v["clean_price"] <= v[f"price_hi_{t}"] + 1e-9).all()


def test_intervals_nested_across_levels(fitted):
    v = fitted["vals"]
    for a, b in zip(LEVELS, LEVELS[1:]):
        ta, tb = int(a * 100), int(b * 100)
        assert (v[f"spread_lo_{tb}"] <= v[f"spread_lo_{ta}"]).all()
        assert (v[f"spread_hi_{tb}"] >= v[f"spread_hi_{ta}"]).all()


def test_price_band_is_exact_image_of_spread_band(fitted):
    """Spread coverage == price coverage, because P(s) is strictly decreasing."""
    v, curve, pm = fitted["vals"], fitted["curve"], fitted["pm"]
    for r in v.sample(40, random_state=0).itertuples():
        cf = pm.cashflows[r.bond_id]
        assert cf.clean(curve, r.spread_hi_90 / 1e4) == pytest.approx(r.price_lo_90, abs=1e-10)
        assert cf.clean(curve, r.spread_lo_90 / 1e4) == pytest.approx(r.price_hi_90, abs=1e-10)
        assert r.dirty_price == pytest.approx(r.clean_price + r.accrued, abs=1e-12)


def test_coverage_on_hidden_truth(fitted):
    v, t = fitted["vals"], fitted["truth"]["true_spread_bps"].to_numpy()
    for lv in LEVELS:
        tag = int(lv * 100)
        cov = np.mean((t >= v[f"spread_lo_{tag}"]) & (t <= v[f"spread_hi_{tag}"]))
        n = len(t)
        se = np.sqrt(lv * (1 - lv) / n)
        assert cov >= lv - 3 * se, f"{tag}% band under-covers: {cov:.3f}"


def test_beats_matrix_pricing(fitted):
    t = np.log(fitted["truth"]["true_spread_bps"].to_numpy())
    p = fitted["eng"].baseline_predictions(fitted["targets"])
    mae = {k: np.mean(np.abs(np.exp(v) - np.exp(t))) for k, v in p.items()}
    assert mae["nocap_blend"] < 0.85 * mae["matrix_pricing"]
    assert mae["nocap_blend"] < min(mae["ridge_credit_curve"], mae["gbm_only"])


def test_monotone_in_rating(fitted):
    """Same bond, worse rating -> never a tighter spread mark (absolute invariant)."""
    eng = fitted["eng"]
    base = fitted["targets"].sample(60, random_state=1).reset_index(drop=True)
    marks = []
    for r in RATINGS:
        b = base.assign(rating=r)
        marks.append(eng.predict_log_spread(eng.features_for(b)))
    assert np.all(np.diff(np.array(marks), axis=0) >= -1e-12)


def test_deterministic_bit_for_bit(market, fitted):
    curve = curve_from(market)
    pm = prepare_market(validate_bonds(market["bonds"]), market["trades"], curve, VD)
    v2 = ValuationEngine().fit(pm, curve, VD).value(fitted["targets"])
    pd.testing.assert_frame_equal(fitted["vals"], v2, check_exact=True)


def test_thread_safe_concurrent_valuation(fitted):
    eng, tg = fitted["eng"], fitted["targets"]
    chunks = [tg.iloc[i::8] for i in range(8)]
    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(lambda c: eng.value(c, with_receipts=False), chunks))
    got = pd.concat(parts).set_index("bond_id").sort_index()
    ref = fitted["vals"].drop(columns="receipts").set_index("bond_id").sort_index()
    pd.testing.assert_frame_equal(got[ref.columns], ref)


def test_unseen_sector_and_issuer_are_valued_not_crashed(fitted):
    b = fitted["targets"].head(5).assign(sector="Crypto Mining", issuer_id="NEW_ISSUER")
    v = fitted["eng"].value(b)
    assert len(v) == 5 and (v["issuer_comparables"] == 0).all()
    assert np.isfinite(v["clean_price"]).all()


def test_out_of_distribution_is_flagged_and_downgraded(fitted):
    b = fitted["targets"].head(3).copy()
    b["issue_size_cr"] = 1e7            # absurd issue size, far from anything traded
    b["coupon"] = 0.0
    v = fitted["eng"].value(b)
    assert v["ood_flag"].all()
    assert set(v["confidence_grade"]) <= {"C", "D"}


def test_confidence_grade_tracks_error(fitted):
    v, t = fitted["vals"], fitted["truth"]["true_spread_bps"].to_numpy()
    err = pd.Series(np.abs(v["spread_bps"].to_numpy() - t)).groupby(v["confidence_grade"].to_numpy()).mean()
    assert err.is_monotonic_increasing


def test_fat_finger_prints_are_scrubbed(market):
    curve = curve_from(market)
    bonds = validate_bonds(market["bonds"])
    trades = market["trades"].copy()
    clean = prepare_market(bonds, trades, curve, VD).observed.set_index("bond_id")
    busy = clean[clean["n_trades"] >= 4].index[0]
    bad = trades[trades["bond_id"] == busy].head(1).assign(clean_price=lambda d: d["clean_price"] * 0.85,
                                                           quantity_cr=500.0)
    dirty = prepare_market(bonds, pd.concat([trades, bad]), curve, VD).observed.set_index("bond_id")
    assert dirty.loc[busy, "obs_spread_bps"] == pytest.approx(clean.loc[busy, "obs_spread_bps"], abs=1e-9)
    garbage = pd.DataFrame({"bond_id": [busy, "NOT_A_BOND", busy], "trade_date": [VD] * 3,
                            "clean_price": [-1.0, 100.0, 0.5], "quantity_cr": [1.0, 1.0, 1.0]})
    pm = prepare_market(bonds, pd.concat([trades, garbage]), curve, VD)
    assert pm.observed.set_index("bond_id").loc[busy, "obs_spread_bps"] == pytest.approx(
        clean.loc[busy, "obs_spread_bps"], abs=1e-9)


@pytest.mark.parametrize("mutate,msg", [
    (lambda b: pd.concat([b, b.head(1)]), "unique"),
    (lambda b: b.assign(rating=["ZZZ"] + list(b["rating"][1:])), "ratings"),
    (lambda b: b.assign(coupon=[np.nan] + list(b["coupon"][1:])), "coupon"),
    (lambda b: b.assign(coupon=[8.25] + list(b["coupon"][1:])), "decimal"),
    (lambda b: b.drop(columns="maturity_date"), "missing"),
    (lambda b: b.assign(day_count=["BUS/252"] + list(b["day_count"][1:])), "day counts"),
])
def test_bad_inputs_fail_loudly(market, mutate, msg):
    with pytest.raises(DataValidationError, match=msg):
        validate_bonds(mutate(market["bonds"].copy()))


def test_matured_bonds_are_rejected_not_priced(market):
    curve = curve_from(market)
    b = market["bonds"].copy()
    b.loc[0, "maturity_date"] = VD
    pm = prepare_market(validate_bonds(b), market["trades"], curve, VD)
    assert b.loc[0, "bond_id"] in set(pm.rejected_bonds["bond_id"])


@pytest.mark.parametrize("seed", [1001, 2002])
def test_generalises_to_unseen_universes(seed):
    m = generate_market(MarketConfig(seed=seed, n_issuers=300))
    curve = curve_from(m)
    pm = prepare_market(validate_bonds(m["bonds"]), m["trades"], curve, VD)
    eng = ValuationEngine().fit(pm, curve, VD)
    tg = pm.bonds[~pm.bonds["bond_id"].isin(pm.observed["bond_id"])]
    v = eng.value(tg, with_receipts=False)
    t = m["truth"].set_index("bond_id").loc[tg["bond_id"], "true_spread_bps"].to_numpy()
    cov = np.mean((t >= v["spread_lo_90"]) & (t <= v["spread_hi_90"]))
    assert cov >= 0.85
