"""Synthetic retail demand dataset generator with realistic external regressors."""

from __future__ import annotations

from datetime import date, timedelta

import holidays
import numpy as np
import pandas as pd

from src.config import DATA_DIR, SKU_CATALOG, SKUConfig


def build_holiday_lookup(years: list[int], country: str = "US") -> dict[date, str]:
    """Return a date -> holiday name mapping for the requested years."""
    cal = holidays.country_holidays(country, years=years)
    lookup: dict[date, str] = {d: str(name) for d, name in cal.items()}
    for yr in years:
        # Commercial shopping events not always listed as federal holidays
        nov_first = date(yr, 11, 1)
        first_thu_offset = (3 - nov_first.weekday()) % 7
        thanksgiving = nov_first + timedelta(days=first_thu_offset + 21)
        black_friday = thanksgiving + timedelta(days=1)
        cyber_monday = thanksgiving + timedelta(days=4)
        lookup.setdefault(black_friday, "Black Friday")
        lookup.setdefault(cyber_monday, "Cyber Monday")
    return lookup


def generate_weather_series(dates: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    """Generate smooth, realistic daily temperature (C) and precipitation (mm)."""
    n = len(dates)
    day_of_year = dates.day_of_year.to_numpy()
    seasonal_temp = 17.0 + 11.0 * np.sin(2.0 * np.pi * (day_of_year - 105) / 365.25)

    # Autoregressive weather shocks so consecutive days correlate naturally
    temp_noise = np.zeros(n)
    for i in range(1, n):
        temp_noise[i] = 0.65 * temp_noise[i - 1] + rng.normal(0.0, 2.2)
    temperature_c = np.round(seasonal_temp + temp_noise, 1)

    rain_prob = 0.22 + 0.10 * np.cos(2.0 * np.pi * (day_of_year - 45) / 365.25)
    is_rain = rng.random(n) < rain_prob
    precip_raw = np.where(is_rain, rng.gamma(shape=1.8, scale=4.5, size=n), 0.0)
    precipitation_mm = np.round(np.clip(precip_raw, 0.0, 48.0), 1)

    return pd.DataFrame(
        {
            "date": dates,
            "temperature_c": temperature_c,
            "precipitation_mm": precipitation_mm,
        }
    )


def _simulate_sku_series(
    sku: SKUConfig,
    weather_df: pd.DataFrame,
    holiday_map: dict[date, str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate daily demand for one SKU with price elasticity, promos, weather, and holidays."""
    dates = pd.to_datetime(weather_df["date"])
    n = len(dates)
    t_idx = np.arange(n, dtype=float)

    doy = dates.dt.day_of_year.to_numpy()
    dow = dates.dt.day_of_week.to_numpy()
    is_weekend = (dow >= 5).astype(int)

    holiday_names = [holiday_map.get(d.date(), "") for d in dates]
    is_holiday = np.array([1 if h else 0 for h in holiday_names], dtype=int)

    # Promotional calendar: ~14% of days, clustered in 3-5 day campaigns + holiday boosts
    is_promo = np.zeros(n, dtype=int)
    i = 0
    while i < n:
        trigger_prob = 0.045 if not is_holiday[i] else 0.35
        if rng.random() < trigger_prob:
            length = int(rng.integers(3, 6))
            is_promo[i : min(i + length, n)] = 1
            i += length + int(rng.integers(5, 11))
        else:
            i += 1

    # Discount & effective price
    discount_pct = np.where(
        is_promo == 1,
        np.round(rng.uniform(0.12, 0.28, size=n), 2),
        np.where(rng.random(n) < 0.05, np.round(rng.uniform(0.05, 0.08, size=n), 2), 0.0),
    )
    list_price_drift = 1.0 + 0.03 * (t_idx / max(n - 1, 1))
    noise_price = rng.normal(1.0, 0.025, size=n)
    price = np.round(
        np.clip(sku.base_price * list_price_drift * noise_price * (1.0 - discount_pct), sku.min_price, sku.max_price),
        2,
    )

    # Demand structural components
    trend_factor = 1.0 + 0.14 * (t_idx / max(n - 1, 1))
    annual_seasonality = 1.0 + 0.14 * np.sin(2.0 * np.pi * (doy - 90) / 365.25)
    dow_profile = np.array([0.92, 0.94, 0.97, 1.01, 1.12, 1.22, 1.14])
    dow_factor = dow_profile[dow] * (1.0 + 0.15 * sku.weekend_lift * is_weekend)

    price_factor = np.power(price / sku.base_price, sku.price_elasticity)
    promo_factor = 1.0 + sku.promo_lift * is_promo + 0.45 * discount_pct
    holiday_factor = 1.0 + sku.holiday_lift * is_holiday

    temp = weather_df["temperature_c"].to_numpy()
    precip = weather_df["precipitation_mm"].to_numpy()
    weather_delta = sku.temp_sensitivity * (temp - 18.0) + sku.rain_sensitivity * np.sqrt(precip)

    expected_demand = (
        sku.base_demand
        * trend_factor
        * annual_seasonality
        * dow_factor
        * price_factor
        * promo_factor
        * holiday_factor
        + weather_delta
    )
    expected_demand = np.maximum(expected_demand, 5.0)

    # Overdispersed Poisson-like retail noise
    sigma = np.maximum(0.06 * expected_demand, 2.0)
    realized_demand = np.round(np.maximum(expected_demand + rng.normal(0.0, sigma), 1.0)).astype(int)

    return pd.DataFrame(
        {
            "date": dates.dt.strftime("%Y-%m-%d"),
            "sku_id": sku.sku_id,
            "sku_name": sku.name,
            "category": sku.category,
            "demand": realized_demand,
            "price": price,
            "unit_cost": sku.unit_cost,
            "discount_pct": discount_pct,
            "is_promo": is_promo,
            "is_holiday": is_holiday,
            "holiday_name": holiday_names,
            "temperature_c": temp,
            "precipitation_mm": precip,
        }
    )


def generate_retail_dataset(
    end_date: date | None = None,
    n_days: int = 760,
    seed: int = 42,
    save_csv: bool = True,
) -> pd.DataFrame:
    """Generate ~2 years of multi-SKU daily retail demand with external regressors."""
    rng = np.random.default_rng(seed)
    final_date = end_date or date(2026, 12, 15)
    start_date = final_date - timedelta(days=n_days - 1)
    dates = pd.date_range(start=start_date, end=final_date, freq="D")

    years = sorted({d.year for d in dates} | {final_date.year + 1})
    holiday_map = build_holiday_lookup(years)
    weather_df = generate_weather_series(dates, rng)

    frames = [_simulate_sku_series(sku, weather_df, holiday_map, rng) for sku in SKU_CATALOG.values()]
    df = pd.concat(frames, ignore_index=True)

    if save_csv:
        df.to_csv(DATA_DIR / "retail_demand.csv", index=False)
    return df


def load_or_create_dataset(force_regenerate: bool = False) -> pd.DataFrame:
    """Load cached retail dataset from CSV or generate it if absent."""
    csv_path = DATA_DIR / "retail_demand.csv"
    if csv_path.exists() and not force_regenerate:
        return pd.read_csv(csv_path)
    return generate_retail_dataset(save_csv=True)
