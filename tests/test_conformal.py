"""Conformal machinery: exact quantile arithmetic, finite-sample coverage, nesting, ACI."""
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from nocap.conformal import CQR, AdaptiveConformal, SplitConformal, enforce_nesting, weighted_conformal_threshold


@given(st.lists(st.floats(0, 100), min_size=1, max_size=300), st.floats(0.01, 0.99))
def test_unit_weights_match_textbook_rank(scores, alpha):
    s = np.array(scores)
    n = len(s)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    expected = np.inf if k > n else np.sort(s)[k - 1]
    assert weighted_conformal_threshold(s, None, 1.0, alpha)[0] == expected


def test_weights_are_scale_invariant():
    rng = np.random.default_rng(0)
    s, w, wt = rng.exponential(size=200), rng.uniform(0.1, 5, 200), rng.uniform(0.1, 5, 30)
    a = weighted_conformal_threshold(s, w, wt, 0.1)
    b = weighted_conformal_threshold(s, 7.3 * w, 7.3 * wt, 0.1)
    assert np.array_equal(a, b)


def test_heavier_test_weight_never_shrinks_threshold():
    rng = np.random.default_rng(1)
    s, w = rng.exponential(size=100), rng.uniform(0.5, 2, 100)
    q = weighted_conformal_threshold(s, w, np.linspace(0.1, 50, 200), 0.1)
    assert np.all(q[1:] >= q[:-1])
    assert np.isinf(q[-1])   # one point with huge weight cannot be certified -> honest +inf


def test_invalid_inputs():
    with pytest.raises(ValueError):
        weighted_conformal_threshold(np.ones(5), None, 1.0, 0.0)
    with pytest.raises(ValueError):
        weighted_conformal_threshold(np.ones(5), -np.ones(5), 1.0, 0.1)


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_split_conformal_finite_sample_coverage(alpha):
    """Marginal coverage >= 1 - alpha over many repetitions, even with a bad model."""
    rng = np.random.default_rng(42)
    hits = []
    for _ in range(400):
        x = rng.uniform(-2, 2, 150)
        y = np.sin(x) + rng.standard_t(3, 150) * (0.2 + 0.3 * np.abs(x))   # heavy tails + heteroscedastic
        pred = 0.5 * x   # deliberately misspecified model
        sc = SplitConformal(alpha).fit(y[:100], pred[:100])
        lo, hi = sc.interval(pred[100:])
        hits.append(np.mean((y[100:] >= lo) & (y[100:] <= hi)))
    cov = np.mean(hits)
    assert cov >= 1 - alpha - 0.01
    assert cov <= 1 - alpha + 1 / 101 + 0.015   # and not wastefully conservative


def test_weighted_cqr_fixes_covariate_shift():
    """Calibration on x~U(0,1), test on x~U(0.6,1.6) with noise growing in x."""
    rng = np.random.default_rng(3)
    unweighted, weighted = [], []
    for _ in range(150):
        xc = rng.uniform(0, 1, 400)
        xt = rng.uniform(0.6, 1.6, 200)
        yc = xc + rng.normal(0, 0.1 + 0.5 * xc)
        yt = xt + rng.normal(0, 0.1 + 0.5 * xt)
        lo_c = hi_c = xc  # point-only "quantile" model: CQR degenerates to abs residual
        dens_ratio = lambda x: np.where((x >= 0.6) & (x <= 1.0), 2.5, 0.0) + 1e-3  # noqa: E731
        u = CQR(0.1).fit(yc, lo_c, hi_c)
        w = CQR(0.1).fit(yc, lo_c, hi_c, cal_weights=dens_ratio(xc))
        for model, sink, wt in [(u, unweighted, None), (w, weighted, dens_ratio(xt))]:
            lo, hi = model.interval(xt, xt, wt)
            m = xt <= 1.0   # region where the ratio is defined (support overlap)
            sink.append(np.mean((yt[m] >= lo[m]) & (yt[m] <= hi[m])))
    assert np.mean(unweighted) < 0.87      # plain conformal under-covers the shifted region
    assert np.mean(weighted) >= 0.885      # weighting restores the guarantee


def test_mondrian_gives_per_group_coverage():
    rng = np.random.default_rng(5)
    per_group = {0: [], 1: []}
    for _ in range(200):
        g = rng.integers(0, 2, 600)
        y = rng.normal(0, np.where(g == 1, 3.0, 0.5))
        c = CQR(0.1).fit(y[:400], np.zeros(400), np.zeros(400), groups=g[:400])
        lo, hi = c.interval(np.zeros(200), np.zeros(200), groups=g[400:])
        for k in (0, 1):
            m = g[400:] == k
            per_group[k].append(np.mean((y[400:][m] >= lo[m]) & (y[400:][m] <= hi[m])))
    assert np.mean(per_group[0]) >= 0.885 and np.mean(per_group[1]) >= 0.885


def test_nesting_only_widens_and_contains_point():
    rng = np.random.default_rng(7)
    pt = rng.normal(size=50)
    levels = [0.5, 0.8, 0.9, 0.95]
    los = {lv: pt + rng.normal(0, 1, 50) for lv in levels}     # deliberately crossing garbage
    his = {lv: pt + rng.normal(0, 1, 50) for lv in levels}
    lo, hi = enforce_nesting(levels, los, his, pt)
    for a, b in zip(levels, levels[1:]):
        assert np.all(lo[b] <= lo[a]) and np.all(hi[b] >= hi[a])
    for lv in levels:
        assert np.all(lo[lv] <= pt) and np.all(pt <= hi[lv])
        assert np.all(lo[lv] <= los[lv]) and np.all(hi[lv] >= his[lv])   # never narrower


def test_aci_recovers_after_shift():
    rng = np.random.default_rng(11)
    aci = AdaptiveConformal(0.1, gamma=0.02, scores=np.abs(rng.normal(size=300)))
    hits = []
    for t in range(4000):
        y = rng.normal(0, 1.0 if t < 1000 else 2.5)        # volatility regime shift
        q = aci.threshold()
        covered = abs(y) <= q
        hits.append(covered)
        aci.update(covered, new_score=abs(y))
    assert np.mean(hits[2000:]) == pytest.approx(0.9, abs=0.02)
