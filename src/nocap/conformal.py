"""Distribution-free uncertainty: split conformal, (weighted) CQR and adaptive conformal.

References
----------
* Romano, Patterson & Candès (2019) - Conformalized Quantile Regression.
* Tibshirani, Barber, Candès & Ramdas (2019) - Conformal prediction under covariate shift.
* Gibbs & Candès (2021) - Adaptive Conformal Inference under distribution shift.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def weighted_conformal_threshold(scores: np.ndarray, cal_weights: np.ndarray | None,
                                 test_weights: np.ndarray | float, alpha: float) -> np.ndarray:
    """Per-test-point conformal threshold.

    Returns the (1 - alpha) quantile of the distribution placing mass ``w_i`` on each
    calibration score and mass ``w_test`` on +inf. With unit weights this reduces to the
    textbook ``ceil((1-alpha)(n+1))``-th smallest score. Vectorised: O((n + m) log n).
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    w = np.ones(n) if cal_weights is None else np.asarray(cal_weights, dtype=float)
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative")
    order = np.argsort(scores, kind="stable")
    s_sorted, cw = scores[order], np.cumsum(w[order])
    wt = np.atleast_1d(np.asarray(test_weights, dtype=float))
    target = (1.0 - alpha) * (cw[-1] + wt)
    # tiny relative tolerance so that exact-integer targets are not lost to fp rounding
    idx = np.searchsorted(cw, target * (1 - 1e-12), side="left")
    out = np.full(len(wt), np.inf)
    ok = idx < n
    out[ok] = s_sorted[idx[ok]]
    return out


@dataclass
class SplitConformal:
    """Absolute-residual split conformal (constant width). Baseline."""
    alpha: float
    scores_: np.ndarray | None = None

    def fit(self, y_cal: np.ndarray, pred_cal: np.ndarray) -> "SplitConformal":
        self.scores_ = np.abs(np.asarray(y_cal) - np.asarray(pred_cal))
        return self

    def interval(self, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = weighted_conformal_threshold(self.scores_, None, np.ones(len(pred)), self.alpha)
        return pred - q, pred + q


@dataclass
class CQR:
    """Conformalized quantile regression with optional covariate-shift weights and
    optional Mondrian (group-conditional) calibration.

    With ``groups`` the threshold is computed per group (e.g. rating bucket), giving
    coverage *within* each group rather than only on average - groups with fewer than
    ``min_group`` calibration points (or that cannot certify the level for a given test
    weight) fall back to the pooled threshold.
    """
    alpha: float
    scores_: np.ndarray | None = None
    cal_weights_: np.ndarray | None = None
    cal_groups_: np.ndarray | None = None
    min_group: int = 40

    @staticmethod
    def score(y, lo, hi) -> np.ndarray:
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return np.maximum(lo - y, y - hi)

    def fit(self, y_cal, lo_cal, hi_cal, cal_weights=None, groups=None) -> "CQR":
        self.scores_ = self.score(np.asarray(y_cal), np.asarray(lo_cal), np.asarray(hi_cal))
        self.cal_weights_ = None if cal_weights is None else np.asarray(cal_weights, dtype=float)
        self.cal_groups_ = None if groups is None else np.asarray(groups)
        return self

    def threshold(self, test_weights, groups=None) -> np.ndarray:
        wt = np.asarray(test_weights, dtype=float)
        q = weighted_conformal_threshold(self.scores_, self.cal_weights_, wt, self.alpha)
        if self.cal_groups_ is None or groups is None:
            return q
        groups = np.asarray(groups)
        for g in np.unique(groups):
            in_cal = self.cal_groups_ == g
            if in_cal.sum() < self.min_group:
                continue
            m = groups == g
            cw = None if self.cal_weights_ is None else self.cal_weights_[in_cal]
            qg = weighted_conformal_threshold(self.scores_[in_cal], cw, wt[m], self.alpha)
            # Hierarchical fallback: if the group is too small to certify this level for a
            # heavily-weighted point (threshold = +inf), use the pooled threshold instead.
            q[m] = np.where(np.isfinite(qg), qg, q[m])
        return q

    def interval(self, lo, hi, test_weights=None, groups=None) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        wt = np.ones(len(lo)) if test_weights is None else test_weights
        q = self.threshold(wt, groups)
        return lo - q, hi + q


def enforce_nesting(levels: list[float], los: dict, his: dict, point: np.ndarray) -> tuple[dict, dict]:
    """Make intervals contain the point and be nested across coverage levels.

    Only ever *widens* intervals, so every marginal coverage guarantee survives.
    """
    lo_out, hi_out = {}, {}
    prev_lo, prev_hi = point.copy(), point.copy()
    for lv in sorted(levels):
        lo = np.minimum(np.minimum(los[lv], prev_lo), point)
        hi = np.maximum(np.maximum(his[lv], prev_hi), point)
        lo_out[lv], hi_out[lv] = lo, hi
        prev_lo, prev_hi = lo, hi
    return lo_out, hi_out


@dataclass
class AdaptiveConformal:
    """Online ACI: alpha_{t+1} = alpha_t + gamma * (alpha - err_t).

    Keeps long-run miscoverage at ``alpha`` even when the data distribution drifts,
    by widening the conformal quantile after misses and tightening after hits.
    """
    alpha: float
    gamma: float = 0.02
    scores: np.ndarray | None = None
    alpha_t: float | None = None

    def __post_init__(self) -> None:
        self.alpha_t = self.alpha

    def threshold(self) -> float:
        if self.alpha_t <= 0:
            return np.inf
        if self.alpha_t >= 1:
            return 0.0
        return float(weighted_conformal_threshold(self.scores, None, 1.0, self.alpha_t)[0])

    def update(self, covered: bool, new_score: float | None = None) -> None:
        err = 0.0 if covered else 1.0
        self.alpha_t = self.alpha_t + self.gamma * (self.alpha - err)
        if new_score is not None:  # sliding window of recent scores
            self.scores = np.append(self.scores[1:], new_score)
