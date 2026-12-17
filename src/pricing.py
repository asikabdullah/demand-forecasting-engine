"""Empirical price elasticity estimation and dynamic pricing optimizer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def estimate_price_elasticity(sku_df: pd.DataFrame, fallback_elasticity: float = -1.5) -> float:
    """Estimate log-log price elasticity controlling for promos, holidays, weather, and weekends."""
    df = sku_df.copy()
    df = df[(df["price"] > 0) & (df["demand"] > 0)]
    if len(df) < 30:
        return float(fallback_elasticity)

    dates = pd.to_datetime(df["date"])
    is_weekend = (dates.dt.day_of_week >= 5).astype(float).to_numpy()
    # Omit discount_pct from elasticity regression to avoid collinearity with log(price);
    # keep is_promo to separate merchandising/visibility lift from pure price sensitivity.
    X = np.column_stack(
        [
            np.log(df["price"].to_numpy(dtype=float)),
            df["is_promo"].to_numpy(dtype=float),
            df["is_holiday"].to_numpy(dtype=float),
            df["temperature_c"].to_numpy(dtype=float),
            df["precipitation_mm"].to_numpy(dtype=float),
            is_weekend,
        ]
    )
    y = np.log(df["demand"].to_numpy(dtype=float))
    model = Ridge(alpha=0.05).fit(X, y)
    est = float(model.coef_[0])
    # Clamp to economically plausible negative elasticity range
    return round(float(np.clip(est, -4.0, -0.35)), 3)


def optimize_dynamic_price(
    reference_demand: float,
    reference_price: float,
    unit_cost: float,
    min_price: float,
    max_price: float,
    elasticity: float,
    objective: str = "profit",
    n_grid: int = 45,
) -> dict:
    """Find optimal price across [min_price, max_price] maximizing gross profit or revenue."""
    low = max(float(min_price), float(unit_cost) * 1.05, 0.1)
    high = max(float(max_price), low * 1.15)
    candidate_prices = np.linspace(low, high, n_grid)

    ref_p = max(float(reference_price), 0.1)
    ref_d = max(float(reference_demand), 1.0)
    eps = float(np.clip(elasticity, -4.0, -0.25))

    curve = []
    best_row = None
    best_score = -np.inf

    for p in candidate_prices:
        expected_demand = max(ref_d * ((p / ref_p) ** eps), 0.5)
        expected_revenue = p * expected_demand
        expected_profit = (p - unit_cost) * expected_demand
        margin_pct = ((p - unit_cost) / p) * 100.0 if p > 0 else 0.0

        row = {
            "price": round(float(p), 2),
            "expected_demand": round(float(expected_demand), 2),
            "expected_revenue": round(float(expected_revenue), 2),
            "expected_profit": round(float(expected_profit), 2),
            "gross_margin_pct": round(float(margin_pct), 2),
        }
        curve.append(row)

        score = expected_profit if objective == "profit" else expected_revenue
        if score > best_score:
            best_score = score
            best_row = row

    baseline_revenue = ref_p * ref_d
    baseline_profit = (ref_p - unit_cost) * ref_d
    assert best_row is not None

    profit_lift_pct = (
        ((best_row["expected_profit"] - baseline_profit) / abs(baseline_profit)) * 100.0
        if abs(baseline_profit) > 1e-6
        else 0.0
    )
    revenue_lift_pct = (
        ((best_row["expected_revenue"] - baseline_revenue) / abs(baseline_revenue)) * 100.0
        if abs(baseline_revenue) > 1e-6
        else 0.0
    )

    return {
        "objective": objective,
        "elasticity_used": eps,
        "reference_price": round(ref_p, 2),
        "reference_demand": round(ref_d, 2),
        "baseline_revenue": round(float(baseline_revenue), 2),
        "baseline_profit": round(float(baseline_profit), 2),
        "recommended_price": best_row["price"],
        "expected_demand_at_optimal": best_row["expected_demand"],
        "expected_revenue_at_optimal": best_row["expected_revenue"],
        "expected_profit_at_optimal": best_row["expected_profit"],
        "gross_margin_pct_at_optimal": best_row["gross_margin_pct"],
        "profit_lift_pct": round(float(profit_lift_pct), 2),
        "revenue_lift_pct": round(float(revenue_lift_pct), 2),
        "price_curve": curve,
    }
