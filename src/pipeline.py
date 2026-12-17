"""End-to-end training, persistence, inference, pricing, and drift orchestration."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, timedelta
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, SKUConfig, TEST_HOLD_OUT_DAYS
from src.data_generator import build_holiday_lookup
from src.dataset_loader import build_sku_catalog_from_df, load_dataset, normalize_retail_csv
from src.drift import build_drift_report
from src.features import build_training_features
from src.forecasters import (
    LightGBMQuantileForecaster,
    ProphetDemandForecaster,
    TimeGPTAdapter,
    blend_forecasts,
    compute_metrics,
)
from src.pricing import estimate_price_elasticity, optimize_dynamic_price

BUNDLE_PATH = ARTIFACTS_DIR / "engine_bundle.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics_summary.json"


class DemandForecastingEngine:
    """Central service managing models, forecasts, dynamic pricing, and drift checks."""

    def __init__(self) -> None:
        self.df: pd.DataFrame = pd.DataFrame()
        self.dataset_label: str = "uci_real"
        self.sku_catalog: dict[str, SKUConfig] = {}
        self.sku_artifacts: dict[str, dict[str, Any]] = {}
        self.metrics_summary: dict[str, Any] = {}
        self.holiday_map: dict[date, str] = {}
        self.timegpt = TimeGPTAdapter()

    def load_or_train(self, force_retrain: bool = False, source: str = "uci_real") -> "DemandForecastingEngine":
        """Load saved model artifacts if present and matching, else train from scratch."""
        if not force_retrain and BUNDLE_PATH.exists():
            payload = joblib.load(BUNDLE_PATH)
            if "sku_catalog" in payload and payload.get("dataset_label"):
                self.df = payload["df"]
                self.dataset_label = payload["dataset_label"]
                self.sku_catalog = payload["sku_catalog"]
                self.sku_artifacts = payload["sku_artifacts"]
                self.metrics_summary = payload["metrics_summary"]
                self.holiday_map = payload["holiday_map"]
                return self
        return self.train_all(source=source)

    def train_all(
        self,
        source: str = "uci_real",
        custom_df: pd.DataFrame | None = None,
        custom_label: str | None = None,
        country: str = "GB",
        force_regenerate: bool = False,
    ) -> "DemandForecastingEngine":
        """Train LightGBM & Prophet per SKU, run holdout backtest, and persist bundle."""
        if custom_df is not None:
            self.df = normalize_retail_csv(custom_df, country=country)
            self.dataset_label = custom_label or "custom_csv"
        else:
            effective_source = "synthetic" if force_regenerate else source
            self.df, self.dataset_label = load_dataset(source=effective_source)
            country = "US" if self.dataset_label == "synthetic" else "GB"

        self.sku_catalog = build_sku_catalog_from_df(self.df)
        dates = pd.to_datetime(self.df["date"])
        years = sorted({d.year for d in dates} | {dates.max().year + 1, dates.max().year + 2})
        self.holiday_map = build_holiday_lookup(years, country=country)
        holiday_dates = set(self.holiday_map.keys())

        self.sku_artifacts = {}
        self.metrics_summary = {}

        for sku_id, sku_cfg in self.sku_catalog.items():
            sku_df = self.df[self.df["sku_id"] == sku_id].sort_values("date").reset_index(drop=True)
            feat_df, origin_date = build_training_features(
                sku_df,
                base_price=sku_cfg.base_price,
                holiday_dates=holiday_dates,
            )
            if len(feat_df) < 20:
                continue

            holdout_days = min(TEST_HOLD_OUT_DAYS, max(7, len(feat_df) // 5))
            split_idx = len(feat_df) - holdout_days
            train_feat = feat_df.iloc[:split_idx].reset_index(drop=True)
            test_feat = feat_df.iloc[split_idx:].reset_index(drop=True)

            lgb_eval = LightGBMQuantileForecaster().fit(train_feat, train_feat["demand"])
            lgb_hist = train_feat["demand"].astype(float).tolist()
            lgb_test_fcst = lgb_eval.predict_horizon(
                future_exog=test_feat,
                demand_history=lgb_hist,
                base_price=sku_cfg.base_price,
                origin_date=origin_date,
                holiday_dates=holiday_dates,
            )

            split_date = test_feat["date"].iloc[0]
            raw_train = sku_df[sku_df["date"] < split_date].reset_index(drop=True)
            raw_test = sku_df[sku_df["date"] >= split_date].reset_index(drop=True)
            prophet_eval = ProphetDemandForecaster().fit(raw_train)
            prophet_test_fcst = prophet_eval.predict(raw_test)

            ensemble_test_fcst = blend_forecasts(lgb_test_fcst, prophet_test_fcst)

            y_test = test_feat["demand"].to_numpy(dtype=float)
            metrics = {
                "lightgbm": compute_metrics(y_test, lgb_test_fcst["p50"].to_numpy()),
                "prophet": compute_metrics(y_test, prophet_test_fcst["p50"].to_numpy()),
                "ensemble": compute_metrics(y_test, ensemble_test_fcst["p50"].to_numpy()),
                "prophet_backend": prophet_eval.backend,
                "holdout_days": holdout_days,
            }

            lgb_prod = LightGBMQuantileForecaster().fit(feat_df, feat_df["demand"])
            prophet_prod = ProphetDemandForecaster().fit(sku_df)
            est_elasticity = estimate_price_elasticity(sku_df, fallback_elasticity=sku_cfg.price_elasticity)

            holdout_frame = test_feat[
                ["date", "price", "discount_pct", "is_promo", "temperature_c", "precipitation_mm"]
            ].copy()
            holdout_frame["actual_demand"] = y_test
            holdout_frame["pred_demand"] = ensemble_test_fcst["p50"].to_numpy()

            self.sku_artifacts[sku_id] = {
                "lgb_model": lgb_prod,
                "prophet_model": prophet_prod,
                "origin_date": origin_date,
                "estimated_elasticity": est_elasticity,
                "feature_importances": lgb_prod.feature_importances(top_n=12),
                "holdout_backtest": holdout_frame,
                "holdout_forecasts": {
                    "dates": test_feat["date"].tolist(),
                    "actual": y_test.tolist(),
                    "lightgbm": lgb_test_fcst["p50"].tolist(),
                    "prophet": prophet_test_fcst["p50"].tolist(),
                    "ensemble": ensemble_test_fcst["p50"].tolist(),
                },
            }
            self.metrics_summary[sku_id] = {
                "sku_name": sku_cfg.name,
                "dataset_label": self.dataset_label,
                "estimated_elasticity": est_elasticity,
                "metrics": metrics,
                "feature_importances": self.sku_artifacts[sku_id]["feature_importances"],
            }

        if not self.sku_artifacts:
            raise ValueError("Dataset did not contain enough history (>= 50 days) for any SKU.")

        joblib.dump(
            {
                "df": self.df,
                "dataset_label": self.dataset_label,
                "sku_catalog": self.sku_catalog,
                "sku_artifacts": self.sku_artifacts,
                "metrics_summary": self.metrics_summary,
                "holiday_map": self.holiday_map,
            },
            BUNDLE_PATH,
        )
        METRICS_PATH.write_text(json.dumps(self.metrics_summary, indent=2), encoding="utf-8")
        return self

    def list_skus(self) -> list[dict[str, Any]]:
        """Return SKU metadata and recent 30-day summary statistics."""
        out = []
        for sku_id, art in self.sku_artifacts.items():
            cfg = self.sku_catalog[sku_id]
            sku_df = self.df[self.df["sku_id"] == sku_id].sort_values("date")
            recent = sku_df.tail(30)
            out.append(
                {
                    **asdict(cfg),
                    "dataset_label": self.dataset_label,
                    "estimated_elasticity": art["estimated_elasticity"],
                    "latest_date": str(sku_df["date"].iloc[-1]),
                    "recent_avg_demand": round(float(recent["demand"].mean()), 2),
                    "recent_avg_price": round(float(recent["price"].mean()), 2),
                    "total_history_days": int(len(sku_df)),
                }
            )
        return out

    def build_future_exogenous(
        self,
        sku_id: str,
        horizon_days: int = 14,
        price: float | None = None,
        discount_pct: float = 0.0,
        is_promo: bool = False,
        temperature_c: float | None = None,
        precipitation_mm: float = 0.0,
        force_holiday: bool = False,
        daily_overrides: list[dict[str, Any]] | None = None,
    ) -> pd.DataFrame:
        """Construct future regressor frame starting 1 day after historical end."""
        cfg = self.sku_catalog[sku_id]
        sku_df = self.df[self.df["sku_id"] == sku_id].sort_values("date")
        last_date = pd.to_datetime(sku_df["date"].iloc[-1]).date()

        default_temp = float(sku_df["temperature_c"].tail(7).mean()) if temperature_c is None else float(temperature_c)
        effective_price = float(price) if price is not None else round(cfg.base_price * (1.0 - discount_pct), 2)
        effective_price = float(np.clip(effective_price, cfg.min_price, cfg.max_price))

        override_by_day: dict[int, dict[str, Any]] = {}
        if daily_overrides:
            for item in daily_overrides:
                override_by_day[int(item["day_offset"])] = item

        rows = []
        for offset in range(1, horizon_days + 1):
            d = last_date + timedelta(days=offset)
            ov = override_by_day.get(offset, {})
            h_name = self.holiday_map.get(d, "")
            day_holiday = bool(ov.get("is_holiday", force_holiday or bool(h_name)))
            day_promo = bool(ov.get("is_promo", is_promo))
            day_disc = float(ov.get("discount_pct", discount_pct))
            day_price = float(ov.get("price", effective_price))
            day_temp = float(ov.get("temperature_c", default_temp))
            day_precip = float(ov.get("precipitation_mm", precipitation_mm))

            rows.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "price": round(float(np.clip(day_price, cfg.min_price, cfg.max_price)), 2),
                    "discount_pct": round(float(np.clip(day_disc, 0.0, 0.6)), 2),
                    "is_promo": int(day_promo),
                    "is_holiday": int(day_holiday),
                    "holiday_name": h_name or ("Custom Holiday" if day_holiday else ""),
                    "temperature_c": round(day_temp, 1),
                    "precipitation_mm": round(max(day_precip, 0.0), 1),
                }
            )
        return pd.DataFrame(rows)

    def forecast(
        self,
        sku_id: str,
        horizon_days: int = 14,
        model_name: str = "ensemble",
        price: float | None = None,
        discount_pct: float = 0.0,
        is_promo: bool = False,
        temperature_c: float | None = None,
        precipitation_mm: float = 0.0,
        force_holiday: bool = False,
        daily_overrides: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Generate short-term demand forecast with uncertainty bands and driver context."""
        if sku_id not in self.sku_artifacts:
            raise KeyError(f"Unknown SKU: {sku_id}")

        cfg = self.sku_catalog[sku_id]
        art = self.sku_artifacts[sku_id]
        sku_df = self.df[self.df["sku_id"] == sku_id].sort_values("date").reset_index(drop=True)
        holiday_dates = set(self.holiday_map.keys())

        future_exog = self.build_future_exogenous(
            sku_id=sku_id,
            horizon_days=horizon_days,
            price=price,
            discount_pct=discount_pct,
            is_promo=is_promo,
            temperature_c=temperature_c,
            precipitation_mm=precipitation_mm,
            force_holiday=force_holiday,
            daily_overrides=daily_overrides,
        )

        hist_demand = sku_df["demand"].astype(float).tolist()
        lgb_fcst = art["lgb_model"].predict_horizon(
            future_exog=future_exog,
            demand_history=hist_demand,
            base_price=cfg.base_price,
            origin_date=art["origin_date"],
            holiday_dates=holiday_dates,
        )
        prophet_fcst = art["prophet_model"].predict(future_exog)
        ensemble_fcst = blend_forecasts(lgb_fcst, prophet_fcst)

        model_key = model_name.lower()
        if model_key == "lightgbm":
            selected = lgb_fcst
        elif model_key == "prophet":
            selected = prophet_fcst
        elif model_key == "timegpt":
            selected = self.timegpt.predict(sku_df, future_exog)
        else:
            model_key = "ensemble"
            selected = ensemble_fcst

        merged = future_exog.merge(selected, on="date")
        merged["lgb_p50"] = lgb_fcst["p50"]
        merged["prophet_p50"] = prophet_fcst["p50"]
        merged["expected_revenue"] = np.round(merged["p50"] * merged["price"], 2)
        merged["expected_profit"] = np.round(merged["p50"] * (merged["price"] - cfg.unit_cost), 2)

        recent_hist = sku_df.tail(35)[
            ["date", "demand", "price", "is_promo", "is_holiday", "temperature_c", "precipitation_mm"]
        ]

        return {
            "sku_id": sku_id,
            "sku_name": cfg.name,
            "dataset_label": self.dataset_label,
            "model_used": model_key,
            "horizon_days": horizon_days,
            "total_predicted_demand": round(float(merged["p50"].sum()), 1),
            "avg_daily_demand": round(float(merged["p50"].mean()), 2),
            "total_expected_revenue": round(float(merged["expected_revenue"].sum()), 2),
            "total_expected_profit": round(float(merged["expected_profit"].sum()), 2),
            "predictions": merged.to_dict(orient="records"),
            "recent_history": recent_hist.to_dict(orient="records"),
        }

    def recommend_price(
        self,
        sku_id: str,
        temperature_c: float | None = None,
        precipitation_mm: float = 0.0,
        is_promo: bool = False,
        is_holiday: bool = False,
        objective: str = "profit",
        model_name: str = "ensemble",
        horizon_days: int = 7,
    ) -> dict[str, Any]:
        """Compute demand-aware dynamic price recommendation for an upcoming window."""
        if sku_id not in self.sku_artifacts:
            raise KeyError(f"Unknown SKU: {sku_id}")

        cfg = self.sku_catalog[sku_id]
        art = self.sku_artifacts[sku_id]

        fcst = self.forecast(
            sku_id=sku_id,
            horizon_days=horizon_days,
            model_name=model_name,
            price=cfg.base_price,
            discount_pct=0.0,
            is_promo=is_promo,
            temperature_c=temperature_c,
            precipitation_mm=precipitation_mm,
            force_holiday=is_holiday,
        )
        baseline_daily_demand = float(fcst["avg_daily_demand"])
        opt = optimize_dynamic_price(
            reference_demand=baseline_daily_demand,
            reference_price=cfg.base_price,
            unit_cost=cfg.unit_cost,
            min_price=cfg.min_price,
            max_price=cfg.max_price,
            elasticity=art["estimated_elasticity"],
            objective=objective,
        )
        opt["sku_id"] = sku_id
        opt["sku_name"] = cfg.name
        opt["unit_cost"] = cfg.unit_cost
        opt["scenario"] = {
            "horizon_days": horizon_days,
            "temperature_c": fcst["predictions"][0]["temperature_c"],
            "precipitation_mm": precipitation_mm,
            "is_promo": is_promo,
            "is_holiday": is_holiday,
        }
        return opt

    def check_drift(
        self,
        sku_id: str,
        window_days: int = 30,
        simulate_price_shift_pct: float = 0.0,
        simulate_temp_shift_c: float = 0.0,
        simulate_demand_shock_pct: float = 0.0,
    ) -> dict[str, Any]:
        """Evaluate covariate and performance drift between reference window and recent window."""
        if sku_id not in self.sku_artifacts:
            raise KeyError(f"Unknown SKU: {sku_id}")

        sku_df = self.df[self.df["sku_id"] == sku_id].sort_values("date").reset_index(drop=True)
        art = self.sku_artifacts[sku_id]
        holdout = art["holdout_backtest"].copy()

        split_date = str(holdout["date"].iloc[0])
        reference_df = sku_df[sku_df["date"] < split_date].copy()

        eff_window = min(window_days, len(holdout))
        recent_df = sku_df.tail(eff_window).copy()
        recent_actual = holdout["actual_demand"].tail(eff_window).to_numpy(dtype=float).copy()
        recent_pred = holdout["pred_demand"].tail(eff_window).to_numpy(dtype=float).copy()

        half = max(len(holdout) // 2, 3)
        baseline_actual = holdout["actual_demand"].iloc[:half].to_numpy(dtype=float)
        baseline_pred = holdout["pred_demand"].iloc[:half].to_numpy(dtype=float)

        if simulate_price_shift_pct != 0.0:
            recent_df["price"] = np.round(recent_df["price"] * (1.0 + simulate_price_shift_pct / 100.0), 2)
        if simulate_temp_shift_c != 0.0:
            recent_df["temperature_c"] = np.round(recent_df["temperature_c"] + simulate_temp_shift_c, 1)
        if simulate_demand_shock_pct != 0.0:
            recent_actual = np.round(recent_actual * (1.0 + simulate_demand_shock_pct / 100.0), 1)

        report = build_drift_report(
            sku_id=sku_id,
            reference_df=reference_df,
            current_df=recent_df,
            baseline_actual=baseline_actual,
            baseline_pred=baseline_pred,
            recent_actual=recent_actual,
            recent_pred=recent_pred,
        )
        report["simulation_applied"] = {
            "price_shift_pct": simulate_price_shift_pct,
            "temp_shift_c": simulate_temp_shift_c,
            "demand_shock_pct": simulate_demand_shock_pct,
        }
        return report
