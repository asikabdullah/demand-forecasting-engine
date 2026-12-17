"""FastAPI service exposing demand forecasts, dynamic pricing, drift monitoring, and CSV ingestion."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from threading import Lock
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.schemas import (
    DatasetSwitchRequest,
    DriftCheckRequest,
    ForecastRequest,
    PriceOptimizeRequest,
    RetrainRequest,
)
from src.pipeline import DemandForecastingEngine

_engine = DemandForecastingEngine()
_engine_lock = Lock()


def get_engine() -> DemandForecastingEngine:
    """Ensure engine is loaded (thread-safe lazy initialization for tests & runtime)."""
    if not _engine.sku_artifacts:
        with _engine_lock:
            if not _engine.sku_artifacts:
                _engine.load_or_train()
    return _engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_engine()
    yield


app = FastAPI(
    title="Dynamic Pricing & Demand Forecasting Engine",
    description=(
        "Short-term demand forecasting with external regressors (holidays, weather, promotions) "
        "using LightGBM & Prophet (plus optional TimeGPT), dynamic price optimization, and drift tracking."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


def _validate_sku(sku_id: str) -> None:
    engine = get_engine()
    if sku_id not in engine.sku_artifacts:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown sku_id '{sku_id}'. Valid: {list(engine.sku_artifacts.keys())}",
        )


@app.get("/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "dataset_label": engine.dataset_label,
        "skus_loaded": len(engine.sku_artifacts),
        "timegpt_configured": engine.timegpt.is_configured,
    }


@app.get("/skus")
def list_skus() -> list[dict[str, Any]]:
    return get_engine().list_skus()


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    return get_engine().metrics_summary


@app.get("/metrics/{sku_id}/backtest")
def get_backtest(sku_id: str) -> dict[str, Any]:
    _validate_sku(sku_id)
    engine = get_engine()
    return {
        "sku_id": sku_id,
        "holdout": engine.sku_artifacts[sku_id]["holdout_forecasts"],
        "metrics": engine.metrics_summary[sku_id]["metrics"],
    }


@app.post("/forecast")
def forecast_demand(req: ForecastRequest) -> dict[str, Any]:
    _validate_sku(req.sku_id)
    engine = get_engine()
    overrides = [ov.model_dump(exclude_none=True) for ov in req.daily_overrides] if req.daily_overrides else None
    try:
        return engine.forecast(
            sku_id=req.sku_id,
            horizon_days=req.horizon_days,
            model_name=req.model_name,
            price=req.price,
            discount_pct=req.discount_pct,
            is_promo=req.is_promo,
            temperature_c=req.temperature_c,
            precipitation_mm=req.precipitation_mm,
            force_holiday=req.force_holiday,
            daily_overrides=overrides,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/optimize-price")
def optimize_price(req: PriceOptimizeRequest) -> dict[str, Any]:
    _validate_sku(req.sku_id)
    return get_engine().recommend_price(
        sku_id=req.sku_id,
        temperature_c=req.temperature_c,
        precipitation_mm=req.precipitation_mm,
        is_promo=req.is_promo,
        is_holiday=req.is_holiday,
        objective=req.objective,
        model_name=req.model_name,
        horizon_days=req.horizon_days,
    )


@app.post("/drift/check")
def check_drift(req: DriftCheckRequest) -> dict[str, Any]:
    _validate_sku(req.sku_id)
    return get_engine().check_drift(
        sku_id=req.sku_id,
        window_days=req.window_days,
        simulate_price_shift_pct=req.simulate_price_shift_pct,
        simulate_temp_shift_c=req.simulate_temp_shift_c,
        simulate_demand_shock_pct=req.simulate_demand_shock_pct,
    )


@app.get("/drift/report")
def get_default_drift(sku_id: str | None = None) -> dict[str, Any]:
    engine = get_engine()
    target_sku = sku_id or next(iter(engine.sku_artifacts))
    _validate_sku(target_sku)
    return engine.check_drift(sku_id=target_sku)


@app.post("/dataset/switch")
def switch_dataset(req: DatasetSwitchRequest) -> dict[str, Any]:
    with _engine_lock:
        _engine.train_all(source=req.source)
    return {
        "status": "switched",
        "dataset_label": _engine.dataset_label,
        "skus": list(_engine.sku_artifacts.keys()),
    }


@app.post("/dataset/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    country: str = Form("GB"),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
        with _engine_lock:
            _engine.train_all(
                custom_df=df,
                custom_label=f"custom_csv:{file.filename}",
                country=country,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to ingest CSV: {exc}") from exc
    return {
        "status": "uploaded_and_trained",
        "dataset_label": _engine.dataset_label,
        "skus": list(_engine.sku_artifacts.keys()),
        "metrics_summary": _engine.metrics_summary,
    }


@app.post("/retrain")
def retrain_models(req: RetrainRequest) -> dict[str, Any]:
    with _engine_lock:
        _engine.train_all(source=req.source, force_regenerate=req.force_regenerate)
    return {
        "status": "retrained",
        "dataset_label": _engine.dataset_label,
        "metrics_summary": _engine.metrics_summary,
    }
