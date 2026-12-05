"""REST API. The engine is fitted once at startup and is read-only afterwards, so
concurrent requests never share mutable state."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .data import DataValidationError, load_inputs, prepare_market, validate_bonds
from .engine import LEVELS, ValuationEngine
from .market import DEFAULT_VALUATION_DATE, RATINGS, MarketConfig, generate_market, write_market
from .pricing import PricingError


class BondIn(BaseModel):
    bond_id: str = Field(min_length=1, max_length=64)
    issuer_id: str = "UNKNOWN"
    sector: str = "UNKNOWN"
    rating: Literal[tuple(RATINGS)]  # type: ignore[valid-type]
    coupon: float = Field(ge=0, le=1, description="annual coupon, decimal (0.0825 = 8.25%)")
    issue_date: date
    maturity_date: date
    frequency: Literal[1, 2, 4, 12] = 1
    day_count: Literal["ACT/365F", "ACT/ACT", "30/360", "ACT/360"] = "ACT/365F"
    issue_size_cr: float = Field(gt=0)
    secured: bool = False

    @field_validator("maturity_date")
    @classmethod
    def _after_issue(cls, v, info):
        if "issue_date" in info.data and v <= info.data["issue_date"]:
            raise ValueError("maturity_date must be after issue_date")
        return v


class ValueRequest(BaseModel):
    bonds: list[BondIn] = Field(min_length=1, max_length=5000)


def create_app(data_dir: Path = Path("data/sample"), valuation_date: date = DEFAULT_VALUATION_DATE) -> FastAPI:
    data_dir = Path(data_dir)
    if not (data_dir / "bonds.csv").exists():
        write_market(generate_market(MarketConfig()), data_dir)
    bonds, trades, curve = load_inputs(data_dir)
    engine = ValuationEngine().fit(prepare_market(bonds, trades, curve, valuation_date), curve, valuation_date)
    app = FastAPI(title="NoCap", version="1.0.0",
                  description="Illiquid bond valuation with calibrated, receipts-backed confidence bands")

    @app.get("/health")
    def health():
        return {"status": "ok", "valuation_date": valuation_date.isoformat()}

    @app.get("/model")
    def model():
        return {"levels": list(LEVELS), "observed_bonds": len(engine.observed_ids_),
                "calibration_bonds": len(engine.cal_ids_), "train_bonds": len(engine.train_ids_)}

    @app.post("/value")
    def value(req: ValueRequest):
        df = pd.DataFrame([b.model_dump() for b in req.bonds])
        df["secured"] = df["secured"].astype(int)
        try:
            out = engine.value(validate_bonds(df))
        except (DataValidationError, PricingError) as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        return {"valuation_date": valuation_date.isoformat(), "results": out.to_dict(orient="records")}

    return app
