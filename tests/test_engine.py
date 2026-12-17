"""End-to-end tests for real/synthetic datasets, Kaggle CSV normalization, pricing, drift, and FastAPI."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.config import SKU_CATALOG
from src.data_generator import generate_retail_dataset
from src.dataset_loader import load_dataset, normalize_retail_csv
from src.drift import build_drift_report, compute_psi
from src.features import FEATURE_COLS, build_training_features
from src.pricing import optimize_dynamic_price


def test_real_dataset_and_kaggle_csv_adapter() -> None:
    real_df, label = load_dataset("uci_real")
    assert label == "uci_real"
    assert {"85123A", "85099B", "20725"}.issubset(set(real_df["sku_id"].unique()))
    assert len(real_df) >= 2000

    # Verify Rossmann / Kaggle-style CSV normalization
    dates = pd.date_range("2024-01-01", periods=90, freq="D")
    kaggle_like = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Store": "STORE-101",
            "Sales": np.linspace(120, 180, 90).astype(int),
            "Price": 14.5,
            "Promo": [1 if i % 7 == 0 else 0 for i in range(90)],
            "StateHoliday": ["0" if i != 10 else "a" for i in range(90)],
        }
    )
    norm = normalize_retail_csv(kaggle_like, country="US")
    assert len(norm) == 90
    assert norm["sku_id"].iloc[0] == "STORE-101"
    assert norm["is_holiday"].iloc[10] == 1
    assert norm["is_promo"].sum() > 0


def test_data_generator_and_leak_free_features() -> None:
    df = generate_retail_dataset(n_days=120, seed=7, save_csv=False)
    assert set(df["sku_id"].unique()) == set(SKU_CATALOG.keys())
    sku_cfg = SKU_CATALOG["SKU-BEV-001"]
    sku_df = df[df["sku_id"] == sku_cfg.sku_id].copy()

    feat_df, origin = build_training_features(sku_df, base_price=sku_cfg.base_price)
    assert origin is not None
    assert all(col in feat_df.columns for col in FEATURE_COLS)
    merged = sku_df.sort_values("date").reset_index(drop=True)
    idx_match = merged[merged["date"] == feat_df["date"].iloc[1]].index[0]
    assert feat_df["lag_1"].iloc[1] == merged["demand"].iloc[idx_match - 1]


def test_dynamic_pricing_optimizer() -> None:
    res = optimize_dynamic_price(
        reference_demand=180.0,
        reference_price=18.0,
        unit_cost=8.5,
        min_price=12.0,
        max_price=26.0,
        elasticity=-1.65,
        objective="profit",
    )
    assert 12.0 <= res["recommended_price"] <= 26.0
    assert res["expected_profit_at_optimal"] >= res["baseline_profit"]
    assert len(res["price_curve"]) == 45


def test_drift_detection_detects_injected_shift() -> None:
    rng = np.random.default_rng(123)
    ref = pd.DataFrame(
        {
            "price": rng.normal(18.0, 1.0, 200),
            "discount_pct": rng.choice([0.0, 0.15], 200, p=[0.85, 0.15]),
            "is_promo": rng.choice([0, 1], 200, p=[0.85, 0.15]),
            "temperature_c": rng.normal(18.0, 3.0, 200),
            "precipitation_mm": rng.exponential(2.0, 200),
        }
    )
    shifted = ref.iloc[:40].copy()
    shifted["price"] = shifted["price"] + 6.0

    assert compute_psi(ref["price"].to_numpy(), shifted["price"].to_numpy()) > 0.25

    base_y = np.full(30, 180.0)
    base_p = np.full(30, 178.0)
    rec_y = np.full(30, 240.0)
    rec_p = np.full(30, 180.0)

    report = build_drift_report("85123A", ref, shifted, base_y, base_p, rec_y, rec_p)
    assert report["overall_status"] == "CRITICAL"
    assert report["retrain_recommended"] is True


def test_fastapi_endpoints_end_to_end() -> None:
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["skus_loaded"] >= 3

        skus = client.get("/skus")
        assert skus.status_code == 200
        first_sku = skus.json()[0]["sku_id"]

        fcst = client.post(
            "/forecast",
            json={
                "sku_id": first_sku,
                "horizon_days": 10,
                "model_name": "ensemble",
                "is_promo": True,
                "discount_pct": 0.15,
                "temperature_c": 18.0,
                "precipitation_mm": 0.0,
            },
        )
        assert fcst.status_code == 200
        fcst_body = fcst.json()
        assert len(fcst_body["predictions"]) == 10
        for row in fcst_body["predictions"]:
            assert row["p10"] <= row["p50"] <= row["p90"]

        opt = client.post(
            "/optimize-price",
            json={"sku_id": first_sku, "objective": "profit", "temperature_c": 18.0},
        )
        assert opt.status_code == 200
        assert opt.json()["recommended_price"] > 0

        drift_ok = client.post("/drift/check", json={"sku_id": first_sku})
        assert drift_ok.status_code == 200
        assert drift_ok.json()["overall_status"] in {"OK", "WARNING", "CRITICAL"}

        drift_crit = client.post(
            "/drift/check",
            json={
                "sku_id": first_sku,
                "simulate_price_shift_pct": 35.0,
                "simulate_demand_shock_pct": 35.0,
            },
        )
        assert drift_crit.status_code == 200
        assert drift_crit.json()["overall_status"] == "CRITICAL"
