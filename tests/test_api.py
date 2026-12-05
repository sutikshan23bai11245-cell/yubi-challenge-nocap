import pytest
from fastapi.testclient import TestClient

from nocap.api import create_app
from nocap.market import MarketConfig, generate_market, write_market


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("mkt")
    write_market(generate_market(MarketConfig(seed=9, n_issuers=200)), d)
    return TestClient(create_app(d))


BOND = {"bond_id": "INE_NEW_001", "issuer_id": "NEWCO", "sector": "NBFC", "rating": "AA-",
        "coupon": 0.0875, "issue_date": "2025-06-15", "maturity_date": "2030-06-15",
        "frequency": 1, "day_count": "ACT/365F", "issue_size_cr": 150, "secured": True}


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_value_new_bond(client):
    r = client.post("/value", json={"bonds": [BOND]})
    assert r.status_code == 200
    res = r.json()["results"][0]
    assert res["price_lo_90"] <= res["clean_price"] <= res["price_hi_90"]
    assert res["confidence_grade"] in "ABCD" and res["receipts"]


@pytest.mark.parametrize("patch", [
    {"rating": "AAAA"}, {"coupon": 8.75}, {"maturity_date": "2024-01-01"},
    {"issue_size_cr": -5}, {"frequency": 3},
])
def test_rejects_bad_payloads(client, patch):
    assert client.post("/value", json={"bonds": [{**BOND, **patch}]}).status_code == 422


def test_matured_bond_is_422_not_500(client):
    b = {**BOND, "issue_date": "2015-01-01", "maturity_date": "2020-01-01"}
    assert client.post("/value", json={"bonds": [b]}).status_code == 422
