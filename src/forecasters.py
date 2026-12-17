"""Forecasting models: LightGBM (multi-quantile), Prophet, Ensemble, and optional TimeGPT."""

from __future__ import annotations

import logging
import os
from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.features import EXOGENOUS_COLS, FEATURE_COLS, build_single_step_features

logger = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and WAPE (%) for a forecast array."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(yt - yp)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    nonzero_mask = np.abs(yt) > 0
    mape = float(np.mean(abs_err[nonzero_mask] / np.abs(yt[nonzero_mask])) * 100.0) if np.any(nonzero_mask) else 0.0
    denom = float(np.sum(np.abs(yt)))
    wape = float((np.sum(abs_err) / denom) * 100.0) if denom > 1e-6 else 0.0
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "wape_pct": round(wape, 2),
    }


class LightGBMQuantileForecaster:
    """Multi-quantile LightGBM demand forecaster with recursive horizon inference."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.models: dict[str, lgb.LGBMRegressor] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMQuantileForecaster":
        """Fit P50 point model and P10 / P90 quantile interval models."""
        base_params = {
            "n_estimators": 260,
            "learning_rate": 0.045,
            "num_leaves": 23,
            "subsample_for_bin": 500,
            "min_child_samples": 12,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "random_state": self.random_state,
            "verbose": -1,
            "n_jobs": 1,
        }
        self.models["p50"] = lgb.LGBMRegressor(objective="regression", **base_params)
        self.models["p10"] = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **base_params)
        self.models["p90"] = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **base_params)

        for model in self.models.values():
            model.fit(X[FEATURE_COLS], y)
        return self

    def predict_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict P10, P50, P90 on an already-engineered feature matrix."""
        p50 = np.maximum(self.models["p50"].predict(X[FEATURE_COLS]), 0.0)
        p10 = np.maximum(self.models["p10"].predict(X[FEATURE_COLS]), 0.0)
        p90 = np.maximum(self.models["p90"].predict(X[FEATURE_COLS]), 0.0)
        p10 = np.minimum(p10, p50)
        p90 = np.maximum(p90, p50)
        return pd.DataFrame({"p10": p10, "p50": p50, "p90": p90})

    def predict_horizon(
        self,
        future_exog: pd.DataFrame,
        demand_history: list[float],
        base_price: float,
        origin_date: pd.Timestamp,
        holiday_dates: set[date],
    ) -> pd.DataFrame:
        """Recursively predict multi-step demand using prior predicted P50 values as lags."""
        hist = list(map(float, demand_history))
        rows = []
        for _, exog_row in future_exog.iterrows():
            X_step = build_single_step_features(
                future_row=exog_row.to_dict(),
                demand_history=hist,
                base_price=base_price,
                origin_date=origin_date,
                holiday_dates=holiday_dates,
            )
            preds = self.predict_frame(X_step).iloc[0]
            p10, p50, p90 = float(preds["p10"]), float(preds["p50"]), float(preds["p90"])
            hist.append(p50)
            rows.append(
                {
                    "date": exog_row["date"],
                    "p10": round(p10, 2),
                    "p50": round(p50, 2),
                    "p90": round(p90, 2),
                }
            )
        return pd.DataFrame(rows)

    def feature_importances(self, top_n: int = 12) -> list[dict[str, float | str]]:
        """Return normalized feature importances from the P50 model."""
        raw = np.asarray(self.models["p50"].feature_importances_, dtype=float)
        total = float(np.sum(raw)) or 1.0
        pairs = sorted(zip(FEATURE_COLS, raw / total), key=lambda item: item[1], reverse=True)
        return [{"feature": name, "importance": round(float(score), 4)} for name, score in pairs[:top_n]]


class ProphetDemandForecaster:
    """Prophet forecaster with external regressors and graceful fallback."""

    def __init__(self) -> None:
        self.model = None
        self.backend = "prophet"
        self._fallback_model: Ridge | None = None
        self._origin_date: pd.Timestamp | None = None

    def fit(self, train_df: pd.DataFrame) -> "ProphetDemandForecaster":
        """Fit Prophet on `date`, `demand`, and EXOGENOUS_COLS."""
        df = train_df.sort_values("date").reset_index(drop=True).copy()
        prophet_df = pd.DataFrame({"ds": pd.to_datetime(df["date"]), "y": df["demand"].astype(float)})
        for col in EXOGENOUS_COLS:
            prophet_df[col] = df[col].astype(float)

        try:
            from prophet import Prophet

            n_days = len(prophet_df)
            m = Prophet(
                yearly_seasonality=(n_days >= 365),
                weekly_seasonality=True,
                daily_seasonality=False,
                changepoint_prior_scale=0.08,
                seasonality_mode="additive",
                interval_width=0.80,
            )
            for col in EXOGENOUS_COLS:
                m.add_regressor(col)
            m.fit(prophet_df)
            self.model = m
            self.backend = "prophet"
        except Exception as exc:  # pragma: no cover - fallback only if cmdstan fails
            logger.warning("Prophet unavailable (%s); using Ridge seasonal fallback.", exc)
            self.backend = "ridge_seasonal_fallback"
            self._origin_date = prophet_df["ds"].iloc[0]
            X_fb = self._build_fallback_matrix(df)
            self._fallback_model = Ridge(alpha=1.0).fit(X_fb, df["demand"].astype(float))
        return self

    def _build_fallback_matrix(self, df: pd.DataFrame) -> np.ndarray:
        dates = pd.to_datetime(df["date"])
        origin = self._origin_date or dates.iloc[0]
        t_days = (dates - origin).dt.days.to_numpy(dtype=float)
        doy = dates.dt.day_of_year.to_numpy(dtype=float)
        dow = dates.dt.day_of_week.to_numpy(dtype=float)
        cols = [
            t_days / 365.25,
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
        ]
        for col in EXOGENOUS_COLS:
            cols.append(df[col].to_numpy(dtype=float))
        return np.column_stack(cols)

    def predict(self, future_df: pd.DataFrame) -> pd.DataFrame:
        """Predict `p10`, `p50`, `p90` over `future_df` containing `date` and EXOGENOUS_COLS."""
        if self.backend == "prophet" and self.model is not None:
            fut = pd.DataFrame({"ds": pd.to_datetime(future_df["date"])})
            for col in EXOGENOUS_COLS:
                fut[col] = future_df[col].astype(float).to_numpy()
            fcst = self.model.predict(fut)
            p50 = np.maximum(fcst["yhat"].to_numpy(), 0.0)
            p10 = np.maximum(np.minimum(fcst["yhat_lower"].to_numpy(), p50), 0.0)
            p90 = np.maximum(np.maximum(fcst["yhat_upper"].to_numpy(), p50), 0.0)
        else:
            assert self._fallback_model is not None
            X_fb = self._build_fallback_matrix(future_df)
            p50 = np.maximum(self._fallback_model.predict(X_fb), 0.0)
            p10 = np.maximum(p50 * 0.85, 0.0)
            p90 = p50 * 1.15

        return pd.DataFrame(
            {
                "date": future_df["date"].astype(str).to_numpy(),
                "p10": np.round(p10, 2),
                "p50": np.round(p50, 2),
                "p90": np.round(p90, 2),
            }
        )


class TimeGPTAdapter:
    """Optional Nixtla TimeGPT adapter enabled when NIXTLA_API_KEY is configured."""

    def __init__(self) -> None:
        self.api_key = os.getenv("NIXTLA_API_KEY", "").strip()

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def predict(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> pd.DataFrame:
        """Call Nixtla TimeGPT API with exogenous regressors if configured."""
        if not self.is_configured:
            raise RuntimeError("TimeGPT requires NIXTLA_API_KEY to be set in the environment.")
        from nixtla import NixtlaClient  # type: ignore

        client = NixtlaClient(api_key=self.api_key)
        train_frame = history_df[["date", "sku_id", "demand", *EXOGENOUS_COLS]].rename(
            columns={"date": "ds", "sku_id": "unique_id", "demand": "y"}
        )
        fut_frame = future_df[["date", *EXOGENOUS_COLS]].copy()
        fut_frame["unique_id"] = history_df["sku_id"].iloc[0]
        fut_frame = fut_frame.rename(columns={"date": "ds"})
        fcst = client.forecast(
            df=train_frame,
            X_df=fut_frame,
            h=len(future_df),
            level=[80],
        )
        return pd.DataFrame(
            {
                "date": future_df["date"].astype(str).to_numpy(),
                "p10": np.round(np.maximum(fcst["TimeGPT-lo-80"].to_numpy(), 1.0), 2),
                "p50": np.round(np.maximum(fcst["TimeGPT"].to_numpy(), 1.0), 2),
                "p90": np.round(np.maximum(fcst["TimeGPT-hi-80"].to_numpy(), 1.0), 2),
            }
        )


def blend_forecasts(
    lgb_fcst: pd.DataFrame,
    prophet_fcst: pd.DataFrame,
    lgb_weight: float = 0.65,
) -> pd.DataFrame:
    """Create a weighted ensemble forecast preserving calibrated uncertainty bands."""
    w_lgb = float(np.clip(lgb_weight, 0.0, 1.0))
    w_pro = 1.0 - w_lgb
    p50 = w_lgb * lgb_fcst["p50"].to_numpy() + w_pro * prophet_fcst["p50"].to_numpy()
    p10 = w_lgb * lgb_fcst["p10"].to_numpy() + w_pro * prophet_fcst["p10"].to_numpy()
    p90 = w_lgb * lgb_fcst["p90"].to_numpy() + w_pro * prophet_fcst["p90"].to_numpy()
    p10 = np.maximum(np.minimum(p10, p50), 0.0)
    p90 = np.maximum(p90, p50)
    return pd.DataFrame(
        {
            "date": lgb_fcst["date"].astype(str).to_numpy(),
            "p10": np.round(p10, 2),
            "p50": np.round(p50, 2),
            "p90": np.round(p90, 2),
        }
    )
