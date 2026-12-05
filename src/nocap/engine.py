"""NoCap valuation engine: hierarchical spread model + covariate-shift-aware CQR.

Pipeline
--------
1. Stage-1 "market structure" model  f1(rating, sector, tenor, size, ...) -> log spread,
   cross-fitted (K-fold) so every observed bond gets an out-of-fold residual.
2. Issuer signal: empirical-Bayes shrunk mean of the *other* observed bonds' residuals
   for the same issuer  ->  u_issuer = sum(r) / (n + lambda).
3. Stage-2 point model and quantile models on base features + issuer signal, with a
   monotone-increasing constraint in rating notch (worse rating never prices tighter).
4. Weighted CQR: a liquidity propensity model P(untraded | x) gives likelihood-ratio
   weights so calibration bonds that *look like* illiquid bonds count more.
5. Map spread intervals to price intervals through the exact (strictly decreasing)
   pricing function, so spread coverage == price coverage, by construction.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .conformal import CQR, SplitConformal, enforce_nesting
from .data import SPREAD_CAP_BPS, SPREAD_FLOOR_BPS, PreparedMarket
from .market import RATING_TO_NOTCH, SECTORS
from .pricing import Bond, CashflowSet, PricingError, ZeroCurve

LEVELS = (0.5, 0.8, 0.9, 0.95)
SECTOR_CODES = {s: i for i, s in enumerate(SECTORS)}
BASE_FEATURES = ["rating_notch", "residual_maturity", "log_size", "coupon", "secured",
                 "frequency", "age_years", "sector_code"]
ISSUER_FEATURES = ["issuer_signal", "issuer_n_obs"]
GRADES = {  # 90% spread-interval width (bps) -> grade
    "A": (40.0, "locked in"),
    "B": (90.0, "solid"),
    "C": (200.0, "kinda sus"),
    "D": (np.inf, "no cap, we don't know"),
}


@dataclass(frozen=True)
class EngineConfig:
    seed: int = 42
    cal_fraction: float = 0.35
    n_folds: int = 5
    shrinkage: float = 1.0
    weight_clip: tuple[float, float] = (0.1, 10.0)
    use_shift_weights: bool = True
    use_mondrian: bool = True
    blend_weight: float = 0.5     # point = w * GBM + (1 - w) * ridge credit curve
    max_iter: int = 600
    learning_rate: float = 0.03
    max_leaf_nodes: int = 8
    min_samples_leaf: int = 10
    l2: float = 1.0


def rating_bucket(notch: np.ndarray) -> np.ndarray:
    """Mondrian groups: 0 = AAA..AA-, 1 = A+..A-, 2 = BBB+ and below."""
    return np.digitize(np.asarray(notch, dtype=float), [3.5, 6.5])


def base_features(bonds: pd.DataFrame, valuation_date: date) -> pd.DataFrame:
    vd = pd.Timestamp(valuation_date)
    out = pd.DataFrame(index=bonds.index)
    out["rating_notch"] = bonds["rating"].map(RATING_TO_NOTCH).astype(float)
    out["residual_maturity"] = (pd.to_datetime(bonds["maturity_date"]) - vd).dt.days / 365.0
    out["log_size"] = np.log(bonds["issue_size_cr"].astype(float))
    out["coupon"] = bonds["coupon"].astype(float)
    out["secured"] = bonds["secured"].astype(float)
    out["frequency"] = bonds["frequency"].astype(float)
    out["age_years"] = (vd - pd.to_datetime(bonds["issue_date"])).dt.days / 365.0
    # unseen sectors -> NaN, which the GBM routes natively (no crash, no silent remap)
    out["sector_code"] = bonds["sector"].map(SECTOR_CODES).astype(float)
    return out


class _ArrayGBM:
    """HistGradientBoosting wrapper that feeds a fixed-order float array.

    Passing a DataFrame makes sklearn rebuild a ColumnTransformer on every predict
    (~5 ms per call); a float array with a categorical mask skips that, cutting
    single-bond latency ~4x. Column order is pinned so it can never drift.
    """

    def __init__(self, model: HistGradientBoostingRegressor, features: list[str]):
        self.model, self.features = model, list(features)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_ArrayGBM":
        self.model.fit(X[self.features].to_numpy(dtype=float), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.features].to_numpy(dtype=float))


class ValuationEngine:
    """Fit once, then value any number of bonds. Immutable (thread-safe) after ``fit``."""

    def __init__(self, config: EngineConfig = EngineConfig()):
        self.cfg = config
        self._fitted = False

    # ------------------------------------------------------------------ helpers
    def _gbm(self, loss: str = "squared_error", quantile: float | None = None, with_issuer=True):
        feats = BASE_FEATURES + (ISSUER_FEATURES if with_issuer else [])
        mono = [1 if f == "rating_notch" else (-1 if f == "secured" else 0) for f in feats]
        cat = [f == "sector_code" for f in feats]
        kw = dict(loss=loss, max_iter=self.cfg.max_iter, learning_rate=self.cfg.learning_rate,
                  max_leaf_nodes=self.cfg.max_leaf_nodes, min_samples_leaf=self.cfg.min_samples_leaf,
                  l2_regularization=self.cfg.l2, monotonic_cst=mono, categorical_features=cat,
                  early_stopping=False, random_state=self.cfg.seed)
        if quantile is not None:
            kw["quantile"] = quantile
        return _ArrayGBM(HistGradientBoostingRegressor(**kw), feats)

    def _issuer_signal(self, issuers: pd.Series, own_resid: np.ndarray, is_self: np.ndarray) -> pd.DataFrame:
        """Empirical-Bayes shrunk mean of stage-1 residuals of the *other* observed bonds
        of the same issuer:  u = sum_{j != i} r_j / (n_{-i} + lambda)."""
        s = self._issuer_sum.reindex(issuers.values).fillna(0.0).to_numpy()
        n = self._issuer_cnt.reindex(issuers.values).fillna(0.0).to_numpy()
        s = s - np.where(is_self, own_resid, 0.0)
        n = n - is_self.astype(float)
        return pd.DataFrame({"issuer_signal": s / (n + self.cfg.shrinkage),
                             "issuer_n_obs": n}, index=issuers.index)

    # ---------------------------------------------------------------------- fit
    def fit(self, market: PreparedMarket, curve: ZeroCurve, valuation_date: date) -> "ValuationEngine":
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        self.curve, self.valuation_date, self.market = curve, valuation_date, market
        bonds = market.bonds.set_index("bond_id", drop=False)
        X_all = base_features(bonds, valuation_date)
        obs = market.observed.set_index("bond_id").reindex(bonds.index)
        is_obs = obs["obs_spread_bps"].notna().to_numpy()
        if is_obs.sum() < 50:
            raise ValueError("need at least 50 traded bonds to learn from")
        y_obs = np.log(obs.loc[is_obs, "obs_spread_bps"].to_numpy())
        Xo = X_all[is_obs]

        # Stage 1: cross-fitted structural model -> out-of-fold residuals
        oof = np.empty(len(Xo))
        for tr, te in KFold(cfg.n_folds, shuffle=True, random_state=cfg.seed).split(Xo):
            m = self._gbm(with_issuer=False).fit(Xo.iloc[tr], y_obs[tr])
            oof[te] = m.predict(Xo.iloc[te])
        # robust pass: drop prints the structure model finds absurd (single-print fat fingers)
        resid = y_obs - oof
        scale = 1.4826 * np.median(np.abs(resid - np.median(resid)))
        keep = np.abs(resid - np.median(resid)) <= 6 * scale
        self.robust_dropped_ = int((~keep).sum())
        obs_ids = Xo.index[keep]
        Xo, y_obs, resid = Xo[keep], y_obs[keep], resid[keep]
        issuers_obs = bonds.loc[obs_ids, "issuer_id"]
        rs = pd.Series(resid, index=issuers_obs.values)
        self._issuer_sum = rs.groupby(level=0).sum()
        self._issuer_cnt = rs.groupby(level=0).size().astype(float)
        self._own_resid_map = dict(zip(obs_ids, resid))
        Xo = pd.concat([Xo, self._issuer_signal(issuers_obs, resid, np.ones(len(resid), bool))], axis=1)

        # train / calibration split
        perm = rng.permutation(len(Xo))
        n_cal = int(round(cfg.cal_fraction * len(Xo)))
        cal, tr = perm[:n_cal], perm[n_cal:]
        self.gbm_ = self._gbm().fit(Xo.iloc[tr], y_obs[tr])
        self.ridge_scaler_ = StandardScaler().fit(self._ridge_matrix(Xo.iloc[tr]))
        self.ridge_ = Ridge(alpha=1.0).fit(self.ridge_scaler_.transform(self._ridge_matrix(Xo.iloc[tr])), y_obs[tr])
        if self.ridge_.coef_[0] < 0:  # rating slope must be non-negative (monotone invariant)
            raise ValueError("credit curve has a negative rating slope; refusing to fit")
        self.quant_ = {}
        for lv in LEVELS:
            a = 1 - lv
            self.quant_[lv] = (self._gbm("quantile", a / 2).fit(Xo.iloc[tr], y_obs[tr]),
                               self._gbm("quantile", 1 - a / 2).fit(Xo.iloc[tr], y_obs[tr]))

        # covariate-shift weights: P(untraded | x) / P(traded | x)
        self.shift_scaler_ = StandardScaler().fit(self._shift_matrix(X_all))
        Z = self.shift_scaler_.transform(self._shift_matrix(X_all))
        self.shift_clf_ = LogisticRegression(C=0.5, max_iter=2000).fit(Z, (~is_obs).astype(int))
        self.prior_ratio_ = is_obs.sum() / max((~is_obs).sum(), 1)

        Xc, yc = Xo.iloc[cal], y_obs[cal]
        wc = self.shift_weights(Xc[BASE_FEATURES]) if cfg.use_shift_weights else None
        pc = self.predict_log_spread(Xc)
        gc = rating_bucket(Xc["rating_notch"]) if cfg.use_mondrian else None
        self.cqr_ = {}
        self.split_ = {}
        for lv in LEVELS:
            qlo, qhi = self.quant_[lv]
            self.cqr_[lv] = CQR(1 - lv).fit(yc, qlo.predict(Xc), qhi.predict(Xc), wc, gc)
            self.split_[lv] = SplitConformal(1 - lv).fit(yc, pc)
        self.cal_scores_90_ = self.cqr_[0.9].scores_.copy()

        # OOD detector + "receipts" (nearest traded comparables)
        self.nn_scaler_ = StandardScaler().fit(self._nn_matrix(Xo.iloc[tr]))
        self.nn_ = NearestNeighbors(n_neighbors=5).fit(self.nn_scaler_.transform(self._nn_matrix(Xo.iloc[tr])))
        d_cal, _ = self.nn_.kneighbors(self.nn_scaler_.transform(self._nn_matrix(Xc)))
        self.ood_threshold_ = float(np.quantile(d_cal.mean(1), 0.99))
        self.receipt_pool_ = pd.DataFrame({
            "bond_id": obs_ids, "issuer_id": issuers_obs.values,
            "rating": bonds.loc[obs_ids, "rating"].values,
            "obs_spread_bps": np.exp(y_obs)}).reset_index(drop=True)
        self.receipt_nn_ = NearestNeighbors(n_neighbors=4).fit(self.nn_scaler_.transform(self._nn_matrix(Xo)))

        # baselines for the benchmark table
        self._fit_baselines(Xo.iloc[tr], y_obs[tr], bonds.loc[obs_ids[tr]])
        self.train_ids_, self.cal_ids_ = obs_ids[tr], obs_ids[cal]
        self.observed_ids_ = set(obs_ids)
        self._fitted = True
        return self

    @staticmethod
    def _shift_matrix(X: pd.DataFrame) -> np.ndarray:
        num = X[["rating_notch", "residual_maturity", "log_size", "coupon", "secured", "age_years"]].to_numpy()
        sec = np.stack([(X["sector_code"] == c).to_numpy(float) for c in SECTOR_CODES.values()], 1)
        return np.hstack([num, num[:, :3] ** 2, sec])

    @staticmethod
    def _nn_matrix(X: pd.DataFrame) -> np.ndarray:
        return X[["rating_notch", "residual_maturity", "log_size", "coupon", "secured", "age_years"]].to_numpy()

    def shift_weights(self, Xb: pd.DataFrame) -> np.ndarray:
        p = self.shift_clf_.predict_proba(self.shift_scaler_.transform(self._shift_matrix(Xb)))[:, 1]
        w = p / np.clip(1 - p, 1e-9, None) * self.prior_ratio_
        return np.clip(w, *self.cfg.weight_clip)

    def _fit_baselines(self, X, y, bonds_tr) -> None:
        # (a) matrix pricing: median log spread by rating x sector bucket, fallback rating
        df = pd.DataFrame({"r": bonds_tr["rating"].values, "s": bonds_tr["sector"].values, "y": y})
        self.mx_rs_ = df.groupby(["r", "s"])["y"].median()
        self.mx_r_ = df.groupby("r")["y"].median()
        self.mx_all_ = float(np.median(y))

    @staticmethod
    def _ridge_matrix(X: pd.DataFrame) -> np.ndarray:
        num = X[["rating_notch", "residual_maturity", "log_size", "coupon", "secured", "age_years"]].to_numpy()
        sec = np.stack([(X["sector_code"] == c).to_numpy(float) for c in SECTOR_CODES.values()], 1)
        extra = np.column_stack([np.log1p(X["residual_maturity"]), X["issuer_signal"].fillna(0),
                                 X["issuer_n_obs"]])
        return np.hstack([num, sec, extra])

    def predict_log_spread(self, X: pd.DataFrame) -> np.ndarray:
        ridge = self.ridge_.predict(self.ridge_scaler_.transform(self._ridge_matrix(X)))
        w = self.cfg.blend_weight
        return w * self.gbm_.predict(X) + (1 - w) * ridge

    # -------------------------------------------------------------------- value
    def features_for(self, bonds: pd.DataFrame) -> pd.DataFrame:
        X = base_features(bonds, self.valuation_date)
        is_self = bonds["bond_id"].isin(self.observed_ids_).to_numpy()
        own = bonds["bond_id"].map(self._own_resid_map).fillna(0.0).to_numpy()
        return pd.concat([X, self._issuer_signal(bonds["issuer_id"], own, is_self)], axis=1)

    def _cashflows(self, b) -> CashflowSet:
        cf = self.market.cashflows.get(b.bond_id)
        if cf is None:  # a bond the engine has never seen (e.g. via the API)
            cf = Bond(b.bond_id, float(b.coupon), b.issue_date, b.maturity_date,
                      int(b.frequency), b.day_count).cashflows(self.valuation_date)
        return cf

    def value(self, bonds: pd.DataFrame, with_receipts: bool = True) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("call fit() first")
        bonds = bonds.reset_index(drop=True)
        dead = bonds.loc[pd.to_datetime(bonds["maturity_date"]) <= pd.Timestamp(self.valuation_date), "bond_id"]
        if len(dead):
            raise PricingError(f"matured on/before valuation date: {dead.tolist()[:5]}")
        X = self.features_for(bonds)
        point = self.predict_log_spread(X)
        w = self.shift_weights(X[BASE_FEATURES]) if self.cfg.use_shift_weights else None
        groups = rating_bucket(X["rating_notch"]) if self.cfg.use_mondrian else None
        los, his = {}, {}
        for lv in LEVELS:
            qlo, qhi = self.quant_[lv]
            los[lv], his[lv] = self.cqr_[lv].interval(qlo.predict(X), qhi.predict(X), w, groups)
        los, his = enforce_nesting(list(LEVELS), los, his, point)

        lf, lc = np.log(SPREAD_FLOOR_BPS), np.log(SPREAD_CAP_BPS)
        out = pd.DataFrame({"bond_id": bonds["bond_id"], "issuer_id": bonds["issuer_id"],
                            "rating": bonds["rating"], "sector": bonds["sector"]})
        out["spread_bps"] = np.exp(np.clip(point, lf, lc))
        for lv in LEVELS:
            tag = int(lv * 100)
            out[f"spread_lo_{tag}"] = np.exp(np.clip(los[lv], lf, lc))
            out[f"spread_hi_{tag}"] = np.exp(np.clip(his[lv], lf, lc))
            out[f"unbounded_{tag}"] = ~np.isfinite(his[lv])

        cfs = [self._cashflows(b) for b in bonds.itertuples(index=False)]
        cols = {k: [] for k in ["clean_price", "accrued", "dirty_price", "ytm", "spread_dv01"]}
        for lv in LEVELS:
            cols[f"price_lo_{int(lv*100)}"], cols[f"price_hi_{int(lv*100)}"] = [], []
        freq = bonds["frequency"].to_numpy()
        for i, cf in enumerate(cfs):
            s = out["spread_bps"].iat[i] / 1e4
            his_ = [out[f"spread_hi_{int(lv*100)}"].iat[i] / 1e4 for lv in LEVELS]
            los_ = [out[f"spread_lo_{int(lv*100)}"].iat[i] / 1e4 for lv in LEVELS]
            px = cf.clean(self.curve, np.array([s] + his_ + los_))
            cols["clean_price"].append(px[0])
            cols["accrued"].append(cf.accrued)
            cols["dirty_price"].append(px[0] + cf.accrued)
            cols["ytm"].append(cf.ytm(px[0], int(freq[i])))
            cols["spread_dv01"].append(cf.spread_dv01(self.curve, s))
            for j, lv in enumerate(LEVELS):
                # price is strictly decreasing in spread: upper spread -> lower price
                cols[f"price_lo_{int(lv*100)}"].append(px[1 + j])
                cols[f"price_hi_{int(lv*100)}"].append(px[1 + len(LEVELS) + j])
        for k, v in cols.items():
            out[k] = np.asarray(v, dtype=float)

        nn_d, _ = self.nn_.kneighbors(self.nn_scaler_.transform(self._nn_matrix(X)))
        out["ood_score"] = nn_d.mean(1) / self.ood_threshold_
        out["ood_flag"] = out["ood_score"] > 1.0
        out["issuer_comparables"] = X["issuer_n_obs"].to_numpy().astype(int)
        width = out["spread_hi_90"] - out["spread_lo_90"]
        grade = np.select([width <= GRADES["A"][0], width <= GRADES["B"][0], width <= GRADES["C"][0]],
                          ["A", "B", "C"], "D")
        grade = np.where(out["ood_flag"] & np.isin(grade, ["A", "B"]), "C", grade)
        grade = np.where(out["unbounded_90"], "D", grade)
        out["confidence_grade"] = grade
        out["vibe"] = [GRADES[g][1] for g in grade]
        if with_receipts:
            _, idx = self.receipt_nn_.kneighbors(self.nn_scaler_.transform(self._nn_matrix(X)))
            pool = self.receipt_pool_
            rec = []
            for i, row in enumerate(idx):
                items = [pool.iloc[j] for j in row if pool["bond_id"].iat[j] != bonds["bond_id"].iat[i]][:3]
                rec.append("; ".join(f"{r.bond_id} {r.rating} @ {r.obs_spread_bps:.0f}bp" for r in items))
            out["receipts"] = rec
        return out

    def baseline_predictions(self, bonds: pd.DataFrame) -> dict[str, np.ndarray]:
        """Point log-spread predictions of the baselines, for benchmarking."""
        X = self.features_for(bonds.reset_index(drop=True))
        b = bonds.reset_index(drop=True)
        mx = np.array([self.mx_rs_.get((r, s), self.mx_r_.get(r, self.mx_all_))
                       for r, s in zip(b["rating"], b["sector"])])
        ridge = self.ridge_.predict(self.ridge_scaler_.transform(self._ridge_matrix(X)))
        return {"matrix_pricing": mx, "ridge_credit_curve": ridge, "gbm_only": self.gbm_.predict(X),
                "nocap_blend": self.predict_log_spread(X)}

    def naive_split_interval(self, bonds: pd.DataFrame, level: float = 0.9):
        X = self.features_for(bonds.reset_index(drop=True))
        return self.split_[level].interval(self.predict_log_spread(X))

    def unweighted_cqr_interval(self, bonds: pd.DataFrame, level: float = 0.9):
        X = self.features_for(bonds.reset_index(drop=True))
        qlo, qhi = self.quant_[level]
        c = self.cqr_[level]
        return CQR(c.alpha, c.scores_, None).interval(qlo.predict(X), qhi.predict(X))
