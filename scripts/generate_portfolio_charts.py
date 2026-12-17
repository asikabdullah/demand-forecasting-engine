"""Generate high-resolution portfolio charts for README.md from real trained artifacts."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pipeline import DemandForecastingEngine  # noqa: E402

ASSETS_DIR = ROOT_DIR / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0e1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
            "grid.color": "#21262d",
            "font.size": 10,
        }
    )

    eng = DemandForecastingEngine().load_or_train()
    sku_id = "85123A"

    # 1. Forecast + Dynamic Pricing Overview
    fcst = eng.forecast(sku_id=sku_id, horizon_days=14, model_name="ensemble", is_promo=True, discount_pct=0.10)
    opt = eng.recommend_price(sku_id=sku_id, objective="profit")

    hist_df = pd.DataFrame(fcst["recent_history"])
    pred_df = pd.DataFrame(fcst["predictions"])
    curve_df = pd.DataFrame(opt["price_curve"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=220)

    x_hist = np.arange(len(hist_df))
    x_pred = np.arange(len(hist_df), len(hist_df) + len(pred_df))

    ax1.plot(x_hist, hist_df["demand"], color="#58a6ff", lw=2.0, label="Actual Demand (UCI Retail)")
    ax1.fill_between(x_pred, pred_df["p10"], pred_df["p90"], color="#ff9f43", alpha=0.22, label="P10–P90 Interval")
    ax1.plot(x_pred, pred_df["p50"], color="#ff9f43", lw=2.5, marker="o", ms=4, label="Ensemble P50")
    ax1.plot(x_pred, pred_df["lgb_p50"], color="#3fb950", lw=1.4, ls=":", label="LightGBM P50")
    ax1.plot(x_pred, pred_df["prophet_p50"], color="#bc8cff", lw=1.4, ls="--", label="Prophet P50")
    ax1.axvline(len(hist_df) - 0.5, color="#8b949e", ls="--", lw=1)

    all_dates = list(hist_df["date"]) + list(pred_df["date"])
    tick_idx = np.linspace(0, len(all_dates) - 1, 7, dtype=int)
    ax1.set_xticks(tick_idx)
    ax1.set_xticklabels([all_dates[i][5:] for i in tick_idx], rotation=20)
    ax1.set_title(f"{sku_id} ({fcst['sku_name']}) — 14-Day Demand Forecast", fontweight="bold", pad=10)
    ax1.set_ylabel("Daily Units Sold")
    ax1.grid(True, alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="#0e1117", edgecolor="#30363d", fontsize=8.5)

    ax2.plot(curve_df["price"], curve_df["expected_profit"], color="#3fb950", lw=2.6, label="Expected Daily Profit")
    ax2.plot(curve_df["price"], curve_df["expected_revenue"], color="#58a6ff", lw=1.8, ls="--", label="Expected Daily Revenue")
    ax2.axvline(opt["recommended_price"], color="#f85149", lw=2.0, ls=":", label=f"Optimal Price (${opt['recommended_price']:.2f})")
    ax2.axvline(opt["reference_price"], color="#8b949e", lw=1.5, ls="-.", label=f"Base Price (${opt['reference_price']:.2f})")
    ax2.set_title(
        f"Dynamic Price Optimizer (ε = {opt['elasticity_used']:.2f} | Profit Lift: {opt['profit_lift_pct']:+.1f}%)",
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Unit Price")
    ax2.set_ylabel("Expected Daily Value")
    ax2.grid(True, alpha=0.5)
    ax2.legend(loc="best", frameon=True, facecolor="#0e1117", edgecolor="#30363d", fontsize=8.5)

    fig.tight_layout(pad=2.0)
    fig.savefig(ASSETS_DIR / "forecast_pricing_overview.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2. Drift Monitoring + Feature Importance
    drift_ok = eng.check_drift(sku_id=sku_id)
    drift_shock = eng.check_drift(sku_id=sku_id, simulate_price_shift_pct=30.0, simulate_demand_shock_pct=35.0)
    fi_df = pd.DataFrame(eng.metrics_summary[sku_id]["feature_importances"]).head(10).sort_values("importance")

    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(15, 5.2), dpi=220)

    cov_ok = pd.DataFrame(drift_ok["covariate_drift"])
    cov_shk = pd.DataFrame(drift_shock["covariate_drift"])
    y_pos = np.arange(len(cov_ok))
    h = 0.36
    ax3.barh(y_pos - h / 2, cov_ok["psi"], height=h, color="#3fb950", label=f"Baseline ({drift_ok['overall_status']})")
    ax3.barh(y_pos + h / 2, cov_shk["psi"], height=h, color="#f85149", label=f"Simulated +30% Price Shift ({drift_shock['overall_status']})")
    ax3.axvline(0.10, color="#d29922", ls="--", lw=1.4, label="Warning PSI (0.10)")
    ax3.axvline(0.25, color="#f85149", ls=":", lw=1.6, label="Critical PSI (0.25)")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(cov_ok["feature"])
    ax3.set_xlabel("Population Stability Index (PSI)")
    ax3.set_title("Covariate Drift Diagnostics (PSI Thresholds)", fontweight="bold", pad=10)
    ax3.grid(True, axis="x", alpha=0.5)
    ax3.legend(loc="upper right", frameon=True, facecolor="#0e1117", edgecolor="#30363d", fontsize=8.5)

    ax4.barh(fi_df["feature"], fi_df["importance"], color="#58a6ff")
    ax4.set_xlabel("Normalized Importance Share")
    ax4.set_title(f"Top LightGBM Demand Drivers ({sku_id})", fontweight="bold", pad=10)
    ax4.grid(True, axis="x", alpha=0.5)

    fig2.tight_layout(pad=2.0)
    fig2.savefig(ASSETS_DIR / "drift_and_drivers.png", dpi=220, bbox_inches="tight")
    plt.close(fig2)
    print("Generated charts in", ASSETS_DIR)


if __name__ == "__main__":
    main()
