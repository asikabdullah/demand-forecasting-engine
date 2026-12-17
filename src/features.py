"""Leak-free feature engineering for short-term demand forecasting."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.config import LAG_DAYS, ROLLING_WINDOWS

EXOGENOUS_COLS = [
    "price",
    "discount_pct",
    "is_promo",
    "is_holiday",
    "temperature_c",
    "precipitation_mm",
]

FEATURE_COLS = [
    "trend_idx",
    "dow",
    "dom",
    "month",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_holiday",
    "is_holiday_eve",
    "is_post_holiday",
    "price",
    "price_ratio",
    "log_price",
    "discount_pct",
    "is_promo",
    "promo_x_weekend",
    "promo_x_holiday",
    "temperature_c",
    "precipitation_mm",
    "is_rainy",
    "is_warm",
    "temp_x_promo",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_14",
    "roll_mean_28",
]


def add_static_exogenous_features(
    df: pd.DataFrame,
    base_price: float,
    origin_date: pd.Timestamp,
) -> pd.DataFrame:
    """Compute calendar, holiday-window, weather, and price-promo features (no target lags)."""
    out = df.copy()
    dates = pd.to_datetime(out["date"])
    out["date_dt"] = dates

    out["trend_idx"] = (dates - origin_date).dt.days.astype(float)
    out["dow"] = dates.dt.day_of_week.astype(int)
    out["dom"] = dates.dt.day.astype(int)
    out["month"] = dates.dt.month.astype(int)
    out["is_weekend"] = (out["dow"] >= 5).astype(int)

    out["dow_sin"] = np.sin(2.0 * np.pi * out["dow"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["dow"] / 7.0)
    doy = dates.dt.day_of_year.to_numpy()
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    out["is_holiday"] = out["is_holiday"].astype(int)
    out["is_holiday_eve"] = out.get("is_holiday_eve", 0)
    out["is_post_holiday"] = out.get("is_post_holiday", 0)

    out["price"] = out["price"].astype(float)
    out["price_ratio"] = out["price"] / max(base_price, 1e-6)
    out["log_price"] = np.log(np.maximum(out["price"], 1e-3))
    out["discount_pct"] = out["discount_pct"].astype(float)
    out["is_promo"] = out["is_promo"].astype(int)
    out["promo_x_weekend"] = out["is_promo"] * out["is_weekend"]
    out["promo_x_holiday"] = out["is_promo"] * out["is_holiday"]

    out["temperature_c"] = out["temperature_c"].astype(float)
    out["precipitation_mm"] = out["precipitation_mm"].astype(float)
    out["is_rainy"] = (out["precipitation_mm"] >= 2.0).astype(int)
    out["is_warm"] = (out["temperature_c"] >= 24.0).astype(int)
    out["temp_x_promo"] = out["temperature_c"] * out["is_promo"]
    return out


def build_training_features(
    sku_df: pd.DataFrame,
    base_price: float,
    holiday_dates: set[date] | None = None,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Build full leak-free training feature frame for a single SKU sorted by date."""
    df = sku_df.sort_values("date").reset_index(drop=True).copy()
    dates = pd.to_datetime(df["date"])
    origin_date = dates.iloc[0]

    if holiday_dates is not None:
        df["is_holiday_eve"] = [1 if (d.date() + timedelta(days=1)) in holiday_dates else 0 for d in dates]
        df["is_post_holiday"] = [1 if (d.date() - timedelta(days=1)) in holiday_dates else 0 for d in dates]
    else:
        df["is_holiday_eve"] = df["is_holiday"].shift(-1, fill_value=0).astype(int)
        df["is_post_holiday"] = df["is_holiday"].shift(1, fill_value=0).astype(int)

    df = add_static_exogenous_features(df, base_price=base_price, origin_date=origin_date)

    # Target lags and rolling stats computed strictly on shifted demand
    shifted = df["demand"].shift(1)
    for lag in LAG_DAYS:
        df[f"lag_{lag}"] = shifted.shift(lag - 1) if lag > 1 else shifted

    for win in ROLLING_WINDOWS:
        df[f"roll_mean_{win}"] = shifted.rolling(win, min_periods=win).mean()
    df["roll_std_7"] = shifted.rolling(7, min_periods=7).std().fillna(0.0)

    df = df.dropna(subset=[f"lag_{max(LAG_DAYS)}", f"roll_mean_{max(ROLLING_WINDOWS)}"]).reset_index(drop=True)
    return df, origin_date


def build_single_step_features(
    future_row: dict,
    demand_history: list[float],
    base_price: float,
    origin_date: pd.Timestamp,
    holiday_dates: set[date],
) -> pd.DataFrame:
    """Construct a 1-row feature DataFrame matching FEATURE_COLS for recursive inference."""
    d_dt = pd.to_datetime(future_row["date"])
    row_copy = dict(future_row)
    row_copy["is_holiday_eve"] = int((d_dt.date() + timedelta(days=1)) in holiday_dates)
    row_copy["is_post_holiday"] = int((d_dt.date() - timedelta(days=1)) in holiday_dates)

    frame = pd.DataFrame([row_copy])
    frame = add_static_exogenous_features(frame, base_price=base_price, origin_date=origin_date)

    hist = np.asarray(demand_history, dtype=float)
    for lag in LAG_DAYS:
        frame[f"lag_{lag}"] = float(hist[-lag]) if len(hist) >= lag else float(np.mean(hist))

    for win in ROLLING_WINDOWS:
        window_slice = hist[-win:] if len(hist) >= win else hist
        frame[f"roll_mean_{win}"] = float(np.mean(window_slice))
    last7 = hist[-7:] if len(hist) >= 7 else hist
    frame["roll_std_7"] = float(np.std(last7, ddof=1)) if len(last7) > 1 else 0.0

    return frame[FEATURE_COLS]
