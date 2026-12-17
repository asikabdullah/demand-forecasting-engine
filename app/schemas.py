"""Pydantic schemas for the Demand Forecasting & Dynamic Pricing API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DailyOverride(BaseModel):
    """Optional day-specific override within the forecast horizon."""

    day_offset: int = Field(..., ge=1, le=60, description="1-indexed day offset from forecast start.")
    price: float | None = Field(default=None, gt=0)
    discount_pct: float | None = Field(default=None, ge=0.0, le=0.6)
    is_promo: bool | None = None
    is_holiday: bool | None = None
    temperature_c: float | None = Field(default=None, ge=-30.0, le=55.0)
    precipitation_mm: float | None = Field(default=None, ge=0.0, le=200.0)


class ForecastRequest(BaseModel):
    """Request payload for short-term demand forecasting."""

    sku_id: str = Field(default="SKU-BEV-001")
    horizon_days: int = Field(default=14, ge=1, le=45)
    model_name: Literal["ensemble", "lightgbm", "prophet", "timegpt"] = "ensemble"
    price: float | None = Field(default=None, gt=0)
    discount_pct: float = Field(default=0.0, ge=0.0, le=0.6)
    is_promo: bool = False
    temperature_c: float | None = Field(default=None, ge=-30.0, le=55.0)
    precipitation_mm: float = Field(default=0.0, ge=0.0, le=200.0)
    force_holiday: bool = False
    daily_overrides: list[DailyOverride] | None = None


class PriceOptimizeRequest(BaseModel):
    """Request payload for dynamic price optimization."""

    sku_id: str = Field(default="SKU-BEV-001")
    objective: Literal["profit", "revenue"] = "profit"
    model_name: Literal["ensemble", "lightgbm", "prophet"] = "ensemble"
    horizon_days: int = Field(default=7, ge=1, le=30)
    temperature_c: float | None = Field(default=None, ge=-30.0, le=55.0)
    precipitation_mm: float = Field(default=0.0, ge=0.0, le=200.0)
    is_promo: bool = False
    is_holiday: bool = False


class DriftCheckRequest(BaseModel):
    """Request payload for covariate and forecast drift diagnostics."""

    sku_id: str = Field(default="SKU-BEV-001")
    window_days: int = Field(default=30, ge=7, le=90)
    simulate_price_shift_pct: float = Field(default=0.0, ge=-50.0, le=80.0)
    simulate_temp_shift_c: float = Field(default=0.0, ge=-25.0, le=25.0)
    simulate_demand_shock_pct: float = Field(default=0.0, ge=-60.0, le=100.0)


class RetrainRequest(BaseModel):
    """Request payload to trigger model retraining."""

    force_regenerate: bool = False
    source: Literal["uci_real", "synthetic"] = "uci_real"


class DatasetSwitchRequest(BaseModel):
    """Request payload to switch between built-in datasets."""

    source: Literal["uci_real", "synthetic"] = "uci_real"
