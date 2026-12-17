"""Interactive Streamlit & Plotly dashboard for Demand Forecasting, Dynamic Pricing & Drift Tracking."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pipeline import DemandForecastingEngine  # noqa: E402

API_URL = os.getenv("FORECAST_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Dynamic Pricing & Demand Forecasting Engine",
    page_icon="📈",
    layout="wide",
)


@st.cache_resource
def get_local_engine() -> DemandForecastingEngine:
    return DemandForecastingEngine().load_or_train()


def api_available(base_url: str) -> bool:
    try:
        r = httpx.get(f"{base_url}/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


def call_backend(
    use_api: bool,
    method: str,
    path: str,
    payload: dict | None = None,
    local_fn=None,
):
    if use_api:
        with httpx.Client(timeout=30.0) as client:
            if method == "GET":
                resp = client.get(f"{API_URL}{path}")
            else:
                resp = client.post(f"{API_URL}{path}", json=payload or {})
            resp.raise_for_status()
            return resp.json()
    return local_fn()


use_api = api_available(API_URL)
local_engine = None if use_api else get_local_engine()

st.title("Dynamic Pricing & Demand Forecasting Engine")
st.caption(
    "Short-term demand forecasting with external regressors (holidays, weather, promotions) "
    "powered by LightGBM + Prophet, elasticity-driven dynamic pricing, and PSI/WAPE drift monitoring."
)

# Sidebar controls
with st.sidebar:
    st.header("Configuration")
    if use_api:
        st.success(f"Connected to FastAPI ({API_URL})")
    else:
        st.info("Running in Local Engine mode (start FastAPI on :8000 to switch to API mode)")

    skus = call_backend(
        use_api,
        "GET",
        "/skus",
        local_fn=lambda: local_engine.list_skus(),
    )
    active_dataset = skus[0].get("dataset_label", "uci_real") if skus else "uci_real"
    st.caption(f"Active Dataset: `{active_dataset}`")

    with st.expander("Dataset Source / Upload CSV", expanded=False):
        preset_choice = st.selectbox(
            "Built-in Dataset",
            options=["uci_real", "synthetic"],
            format_func=lambda k: "Real Retail (UCI Online Retail II + Open-Meteo)" if k == "uci_real" else "Synthetic Multi-SKU Benchmark",
            index=0 if active_dataset == "uci_real" else 1,
        )
        if st.button("Load Selected Preset", width="stretch"):
            with st.spinner("Loading dataset & training models..."):
                call_backend(
                    use_api,
                    "POST",
                    "/dataset/switch",
                    payload={"source": preset_choice},
                    local_fn=lambda: local_engine.train_all(source=preset_choice),
                )
            st.rerun()

        uploaded_csv = st.file_uploader("Or Upload Kaggle / Custom Retail CSV", type=["csv"])
        hol_country = st.selectbox("Holiday Calendar", ["GB", "US", "DE", "IN", "BD"], index=0)
        if uploaded_csv is not None and st.button("Train on Uploaded CSV", width="stretch"):
            with st.spinner("Normalizing CSV & training LightGBM + Prophet..."):
                if use_api:
                    with httpx.Client(timeout=120.0) as client:
                        resp = client.post(
                            f"{API_URL}/dataset/upload",
                            files={"file": (uploaded_csv.name, uploaded_csv.getvalue(), "text/csv")},
                            data={"country": hol_country},
                        )
                        resp.raise_for_status()
                else:
                    raw_df = pd.read_csv(uploaded_csv)
                    local_engine.train_all(
                        custom_df=raw_df,
                        custom_label=f"custom_csv:{uploaded_csv.name}",
                        country=hol_country,
                    )
            st.success(f"Trained on {uploaded_csv.name}!")
            st.rerun()

    sku_map = {s["sku_id"]: s for s in skus}
    selected_sku_id = st.selectbox(
        "Select SKU",
        options=list(sku_map.keys()),
        format_func=lambda k: f"{k} — {sku_map[k]['name']}",
    )
    sku_info = sku_map[selected_sku_id]

    st.metric("Base Price", f"${sku_info['base_price']:.2f}")
    st.metric("Unit Cost", f"${sku_info['unit_cost']:.2f}")
    st.metric("Est. Price Elasticity", f"{sku_info['estimated_elasticity']:.2f}")
    st.metric("Recent 30d Avg Demand", f"{sku_info['recent_avg_demand']:.1f} units/day")

    if st.button("Retrain Models", width="stretch"):
        src_arg = "synthetic" if active_dataset == "synthetic" else "uci_real"
        with st.spinner("Retraining LightGBM & Prophet models..."):
            call_backend(
                use_api,
                "POST",
                "/retrain",
                payload={"source": src_arg, "force_regenerate": False},
                local_fn=lambda: {"status": "retrained", "metrics_summary": local_engine.train_all(source=src_arg).metrics_summary},
            )
        st.success("Models retrained and artifacts updated!")
        st.rerun()


tab_fcst, tab_price, tab_eval, tab_drift = st.tabs(
    [
        "1. Demand Forecast & What-If",
        "2. Dynamic Pricing Optimizer",
        "3. Model Comparison & Drivers",
        "4. Forecast & Data Drift",
    ]
)

# ------------------------------------------------------------------
# TAB 1: Demand Forecast & Scenario Simulator
# ------------------------------------------------------------------
with tab_fcst:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        model_name = st.selectbox("Forecasting Model", ["ensemble", "lightgbm", "prophet"], index=0)
        horizon_days = st.slider("Forecast Horizon (days)", min_value=7, max_value=30, value=14)
    with c2:
        price_step = 0.05 if float(sku_info["max_price"]) <= 15.0 else 0.25
        scenario_price = st.slider(
            "Planned Price ($/£)",
            min_value=float(sku_info["min_price"]),
            max_value=float(sku_info["max_price"]),
            value=float(min(max(sku_info["base_price"], sku_info["min_price"]), sku_info["max_price"])),
            step=price_step,
        )
        discount_pct = st.slider("Discount (%)", min_value=0, max_value=45, value=0, step=5) / 100.0
    with c3:
        temperature_c = st.slider("Forecast Avg Temp (°C)", min_value=-5.0, max_value=40.0, value=20.0, step=0.5)
        precipitation_mm = st.slider("Precipitation (mm/day)", min_value=0.0, max_value=35.0, value=0.0, step=1.0)
    with c4:
        is_promo = st.checkbox("Promotion Active", value=False)
        force_holiday = st.checkbox("Force Holiday Lift", value=False)

    fcst_payload = {
        "sku_id": selected_sku_id,
        "horizon_days": horizon_days,
        "model_name": model_name,
        "price": scenario_price,
        "discount_pct": discount_pct,
        "is_promo": is_promo,
        "temperature_c": temperature_c,
        "precipitation_mm": precipitation_mm,
        "force_holiday": force_holiday,
    }
    fcst_res = call_backend(
        use_api,
        "POST",
        "/forecast",
        payload=fcst_payload,
        local_fn=lambda: local_engine.forecast(**fcst_payload),
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Predicted Demand", f"{fcst_res['total_predicted_demand']:,.1f} units")
    k2.metric("Avg Daily Demand", f"{fcst_res['avg_daily_demand']:,.1f} units/day")
    k3.metric("Expected Revenue", f"${fcst_res['total_expected_revenue']:,.2f}")
    k4.metric("Expected Gross Profit", f"${fcst_res['total_expected_profit']:,.2f}")

    hist_df = pd.DataFrame(fcst_res["recent_history"])
    pred_df = pd.DataFrame(fcst_res["predictions"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["date"],
            y=hist_df["demand"],
            mode="lines+markers",
            name="Historical Actuals",
            line=dict(color="#1f77b4", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pd.concat([pred_df["date"], pred_df["date"][::-1]]),
            y=pd.concat([pred_df["p90"], pred_df["p10"][::-1]]),
            fill="toself",
            fillcolor="rgba(255, 127, 14, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            name="P10–P90 Interval",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred_df["date"],
            y=pred_df["p50"],
            mode="lines+markers",
            name=f"Forecast P50 ({model_name})",
            line=dict(color="#ff7f0e", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred_df["date"],
            y=pred_df["lgb_p50"],
            mode="lines",
            name="LightGBM P50",
            line=dict(color="#2ca02c", width=1.5, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred_df["date"],
            y=pred_df["prophet_p50"],
            mode="lines",
            name="Prophet P50",
            line=dict(color="#9467bd", width=1.5, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"{selected_sku_id}: Historical Demand & {horizon_days}-Day Short-Term Forecast",
        xaxis_title="Date",
        yaxis_title="Daily Units",
        hovermode="x unified",
        height=440,
    )
    st.plotly_chart(fig, width="stretch")

    with st.expander("View Daily Forecast Table"):
        st.dataframe(pred_df, width="stretch")

# ------------------------------------------------------------------
# TAB 2: Dynamic Pricing Optimizer
# ------------------------------------------------------------------
with tab_price:
    pc1, pc2, pc3, pc4 = st.columns(4)
    with pc1:
        objective = st.radio("Optimization Objective", ["profit", "revenue"], horizontal=True)
    with pc2:
        opt_temp = st.slider("Scenario Temp (°C)", min_value=-5.0, max_value=40.0, value=22.0, step=0.5, key="opt_temp")
    with pc3:
        opt_precip = st.slider("Scenario Rain (mm)", min_value=0.0, max_value=35.0, value=0.0, step=1.0, key="opt_rain")
    with pc4:
        opt_promo = st.checkbox("Promo Active", value=False, key="opt_promo")
        opt_holiday = st.checkbox("Holiday Window", value=False, key="opt_hol")

    opt_payload = {
        "sku_id": selected_sku_id,
        "objective": objective,
        "model_name": "ensemble",
        "horizon_days": 7,
        "temperature_c": opt_temp,
        "precipitation_mm": opt_precip,
        "is_promo": opt_promo,
        "is_holiday": opt_holiday,
    }
    opt_res = call_backend(
        use_api,
        "POST",
        "/optimize-price",
        payload=opt_payload,
        local_fn=lambda: local_engine.recommend_price(**opt_payload),
    )

    ok1, ok2, ok3, ok4, ok5 = st.columns(5)
    ok1.metric("Recommended Price", f"${opt_res['recommended_price']:.2f}", f"vs ${opt_res['reference_price']:.2f} base")
    ok2.metric("Expected Daily Units", f"{opt_res['expected_demand_at_optimal']:.1f}")
    ok3.metric("Daily Profit at Optimal", f"${opt_res['expected_profit_at_optimal']:,.2f}", f"{opt_res['profit_lift_pct']:+.2f}%")
    ok4.metric("Daily Revenue at Optimal", f"${opt_res['expected_revenue_at_optimal']:,.2f}", f"{opt_res['revenue_lift_pct']:+.2f}%")
    ok5.metric("Gross Margin", f"{opt_res['gross_margin_pct_at_optimal']:.1f}%")

    curve_df = pd.DataFrame(opt_res["price_curve"])
    col_left, col_right = st.columns(2)
    with col_left:
        p_fig = go.Figure()
        p_fig.add_trace(go.Scatter(x=curve_df["price"], y=curve_df["expected_profit"], name="Expected Profit ($)", line=dict(color="#2ca02c", width=3)))
        p_fig.add_trace(go.Scatter(x=curve_df["price"], y=curve_df["expected_revenue"], name="Expected Revenue ($)", line=dict(color="#1f77b4", width=2, dash="dash")))
        p_fig.add_vline(x=opt_res["recommended_price"], line_dash="dot", line_color="#d62728", annotation_text=f"Optimal ${opt_res['recommended_price']:.2f}")
        p_fig.add_vline(x=opt_res["reference_price"], line_dash="dot", line_color="#7f7f7f", annotation_text=f"Base ${opt_res['reference_price']:.2f}")
        p_fig.update_layout(title="Price Response: Expected Profit & Revenue", xaxis_title="Price ($)", yaxis_title="Daily ($)", height=400)
        st.plotly_chart(p_fig, width="stretch")

    with col_right:
        d_fig = go.Figure()
        d_fig.add_trace(go.Scatter(x=curve_df["price"], y=curve_df["expected_demand"], name="Expected Demand (units)", line=dict(color="#ff7f0e", width=3)))
        d_fig.add_vline(x=opt_res["recommended_price"], line_dash="dot", line_color="#d62728", annotation_text=f"Optimal ${opt_res['recommended_price']:.2f}")
        d_fig.update_layout(title=f"Demand Elasticity Curve (ε = {opt_res['elasticity_used']:.2f})", xaxis_title="Price ($)", yaxis_title="Expected Daily Units", height=400)
        st.plotly_chart(d_fig, width="stretch")

# ------------------------------------------------------------------
# TAB 3: Model Comparison & Explainability
# ------------------------------------------------------------------
with tab_eval:
    metrics_all = call_backend(
        use_api,
        "GET",
        "/metrics",
        local_fn=lambda: local_engine.metrics_summary,
    )
    backtest_res = call_backend(
        use_api,
        "GET",
        f"/metrics/{selected_sku_id}/backtest",
        local_fn=lambda: {
            "sku_id": selected_sku_id,
            "holdout": local_engine.sku_artifacts[selected_sku_id]["holdout_forecasts"],
            "metrics": local_engine.metrics_summary[selected_sku_id]["metrics"],
        },
    )

    m_info = metrics_all[selected_sku_id]["metrics"]
    rows = []
    for m_key in ["lightgbm", "prophet", "ensemble"]:
        rows.append({"Model": m_key.upper(), **m_info[m_key]})
    st.subheader(f"30-Day Holdout Backtest Metrics — {selected_sku_id}")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    bt = backtest_res["holdout"]
    bt_fig = go.Figure()
    bt_fig.add_trace(go.Scatter(x=bt["dates"], y=bt["actual"], name="Actual Demand", line=dict(color="#111111", width=2.5)))
    bt_fig.add_trace(go.Scatter(x=bt["dates"], y=bt["lightgbm"], name="LightGBM P50", line=dict(color="#2ca02c", width=2, dash="dot")))
    bt_fig.add_trace(go.Scatter(x=bt["dates"], y=bt["prophet"], name="Prophet P50", line=dict(color="#9467bd", width=2, dash="dash")))
    bt_fig.add_trace(go.Scatter(x=bt["dates"], y=bt["ensemble"], name="Ensemble P50", line=dict(color="#ff7f0e", width=2.5)))
    bt_fig.update_layout(title="Holdout Actual vs Predicted Demand", xaxis_title="Date", yaxis_title="Units", hovermode="x unified", height=400)
    st.plotly_chart(bt_fig, width="stretch")

    fi_df = pd.DataFrame(metrics_all[selected_sku_id]["feature_importances"]).sort_values("importance", ascending=True)
    fi_fig = go.Figure(
        go.Bar(
            x=fi_df["importance"],
            y=fi_df["feature"],
            orientation="h",
            marker_color="#1f77b4",
        )
    )
    fi_fig.update_layout(title="Top LightGBM Feature Importances (Normalized)", xaxis_title="Importance Share", yaxis_title="Feature", height=380)
    st.plotly_chart(fi_fig, width="stretch")

# ------------------------------------------------------------------
# TAB 4: Forecast & Data Drift Monitor
# ------------------------------------------------------------------
with tab_drift:
    st.markdown("Simulate production distribution shifts or demand shocks to verify **PSI**, **KS-test**, and **WAPE/bias** drift alerts.")
    dc1, dc2, dc3, dc4 = st.columns(4)
    with dc1:
        win_days = st.slider("Monitoring Window (days)", min_value=14, max_value=30, value=30)
    with dc2:
        sim_price = st.slider("Simulate Price Shift (%)", min_value=-40.0, max_value=50.0, value=0.0, step=2.5)
    with dc3:
        sim_temp = st.slider("Simulate Temp Shift (°C)", min_value=-15.0, max_value=15.0, value=0.0, step=1.0)
    with dc4:
        sim_shock = st.slider("Simulate Demand Shock (%)", min_value=-40.0, max_value=60.0, value=0.0, step=5.0)

    drift_payload = {
        "sku_id": selected_sku_id,
        "window_days": win_days,
        "simulate_price_shift_pct": sim_price,
        "simulate_temp_shift_c": sim_temp,
        "simulate_demand_shock_pct": sim_shock,
    }
    drift_res = call_backend(
        use_api,
        "POST",
        "/drift/check",
        payload=drift_payload,
        local_fn=lambda: local_engine.check_drift(**drift_payload),
    )

    status = drift_res["overall_status"]
    if status == "CRITICAL":
        st.error(f"DRIFT STATUS: {status} — {drift_res['recommendation']}")
    elif status == "WARNING":
        st.warning(f"DRIFT STATUS: {status} — {drift_res['recommendation']}")
    else:
        st.success(f"DRIFT STATUS: {status} — {drift_res['recommendation']}")

    perf = drift_res["performance_drift"]
    pk1, pk2, pk3, pk4 = st.columns(4)
    pk1.metric("Baseline WAPE", f"{perf['baseline_wape'] * 100:.2f}%")
    pk2.metric("Recent WAPE", f"{perf['recent_wape'] * 100:.2f}%", f"{perf['wape_delta'] * 100:+.2f} pp")
    pk3.metric("Mean Residual Bias", f"{perf['mean_bias']:+.2f} units")
    pk4.metric("Bias Z-Score", f"{perf['bias_zscore']:+.2f}", perf["status"])

    cov_df = pd.DataFrame(drift_res["covariate_drift"])
    st.subheader("Covariate Drift Diagnostics (PSI & Kolmogorov–Smirnov)")
    st.dataframe(cov_df, width="stretch", hide_index=True)

    psi_colors = ["#d62728" if s == "CRITICAL" else "#ff7f0e" if s == "WARNING" else "#2ca02c" for s in cov_df["status"]]
    psi_fig = go.Figure(go.Bar(x=cov_df["feature"], y=cov_df["psi"], marker_color=psi_colors))
    psi_fig.add_hline(y=0.10, line_dash="dash", line_color="#ff7f0e", annotation_text="Warning (0.10)")
    psi_fig.add_hline(y=0.25, line_dash="dash", line_color="#d62728", annotation_text="Critical (0.25)")
    psi_fig.update_layout(title="Feature Population Stability Index (PSI)", xaxis_title="Regressor", yaxis_title="PSI", height=360)
    st.plotly_chart(psi_fig, width="stretch")
