from __future__ import annotations

import numpy as np
import pytest

from nocap.data import prepare_market, validate_bonds
from nocap.engine import ValuationEngine
from nocap.market import DEFAULT_VALUATION_DATE, MarketConfig, generate_market
from nocap.pricing import ZeroCurve

VD = DEFAULT_VALUATION_DATE


def curve_from(m) -> ZeroCurve:
    return ZeroCurve(m["curve"]["tenor_years"].to_numpy(), m["curve"]["zero_rate"].to_numpy())


@pytest.fixture(scope="session")
def market():
    return generate_market(MarketConfig(seed=7))


@pytest.fixture(scope="session")
def fitted(market):
    """Engine fitted on the sample universe + valuations of every untraded bond."""
    curve = curve_from(market)
    pm = prepare_market(validate_bonds(market["bonds"]), market["trades"], curve, VD)
    eng = ValuationEngine().fit(pm, curve, VD)
    targets = pm.bonds[~pm.bonds["bond_id"].isin(pm.observed["bond_id"])].reset_index(drop=True)
    vals = eng.value(targets)
    truth = market["truth"].set_index("bond_id").loc[targets["bond_id"]]
    return {"pm": pm, "eng": eng, "targets": targets, "vals": vals, "truth": truth, "curve": curve}


@pytest.fixture
def flat_curve():
    return ZeroCurve(np.array([0.0, 50.0]), np.array([0.07, 0.07]))
