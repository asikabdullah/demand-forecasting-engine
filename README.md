# Dynamic Pricing & Demand Forecasting Engine

[![CI](https://github.com/asikabdullah/demand-forecasting-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/asikabdullah/demand-forecasting-engine/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://asik-retail-forecast.streamlit.app/)

**Live Interactive Dashboard:** https://asik-retail-forecast.streamlit.app/

An end-to-end **Demand Forecasting, Dynamic Pricing & MLOps Drift Monitoring** platform built with **LightGBM** (multi-quantile P10/P50/P90), **Prophet**, **FastAPI**, and an interactive **Streamlit + Plotly** dashboard.

Trained by default on **real-world UK retail transactions** ([UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), Dec 2009 – Dec 2011) enriched with **real historical London weather** ([Open-Meteo Archive API](https://open-meteo.com/)) and **UK bank holidays**, with one-click support for **uploading any Kaggle or custom retail CSV** (Rossmann, Store-Item Demand, Supermart, POS exports).

---

## Visual Overview

![Demand Forecast and Dynamic Price Optimizer](assets/forecast_pricing_overview.png)

![Covariate Drift Diagnostics and Feature Importances](assets/drift_and_drivers.png)

---

## Architecture

```text
  [UCI Online Retail II / Kaggle CSV / Synthetic]
                        │
                        ▼
        src/dataset_loader.py (Schema Normalizer + Open-Meteo + Holidays)
                        │
                        ▼
        src/features.py (Leak-free Lags, Rolling Windows, Weather/Promo Interactions)
                        │
            ┌───────────┴───────────┐
            ▼                       ▼
   LightGBM (P10/P50/P90)     Prophet + Regressors (+ Optional TimeGPT)
            └───────────┬───────────┘
                        ▼
         src/pricing.py (Empirical Elasticity + Profit/Revenue Optimizer)
                        │
                        ▼
         src/drift.py (PSI, Kolmogorov–Smirnov, WAPE Delta, Bias Z-Score)
                        │
            ┌───────────┴───────────┐
            ▼                       ▼
      app/main.py (FastAPI)   dashboard/app.py (Streamlit + Plotly)
```

---

## 30-Day Holdout Benchmark (Real UCI Retail II)

| SKU | Description | Best Model | MAE (units) | WAPE (%) | Est. Price Elasticity ($\varepsilon$) |
|---|---|---|---:|---:|---:|
| `20725` | Lunch Bag Red Retrospot | **Prophet** | 27.62 | 48.04% | -0.774 |
| `85099B` | Jumbo Bag Red Retrospot | **LightGBM** | 60.64 | 56.39% | -2.951 |
| `85123A` | White Hanging Heart T-Light Holder | **LightGBM** | 66.18 | 51.37% | -4.000 |

---

## Quickstart

### Local Python Setup
```powershell
git clone https://github.com/asikabdullah/demand-forecasting-engine.git
cd demand-forecasting-engine
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
```

### Run FastAPI + Dashboard Together (Windows)
```bat
run_all.bat
```
- **Interactive Dashboard:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`

### Docker
```bash
# Run Interactive Streamlit Dashboard
docker build -t demand-forecasting-engine .
docker run -p 8501:8501 demand-forecasting-engine

# Or run FastAPI service
docker run -p 8000:8000 demand-forecasting-engine uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Deploy Free on Streamlit Community Cloud
1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) → **Create app** → select your repository and branch (`main`).
3. Set **Main file path** to `dashboard/app.py` and click **Deploy** (the dashboard automatically runs in standalone engine mode when FastAPI is not hosted separately).

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status, active dataset label, loaded SKU count |
| `GET` | `/skus` | SKU catalog, estimated elasticity, recent 30d demand/price |
| `GET` | `/metrics` | 30-day holdout MAE, RMSE, MAPE, WAPE & LightGBM feature importances |
| `GET` | `/metrics/{sku_id}/backtest` | Holdout actual vs LightGBM / Prophet / Ensemble series |
| `POST` | `/forecast` | 1–45 day forecast with custom price, promo, holiday & weather inputs |
| `POST` | `/optimize-price` | Elasticity-driven optimal price + full profit/revenue curve |
| `POST` | `/drift/check` | Covariate (PSI/KS) & performance (WAPE/bias) drift diagnostics |
| `POST` | `/dataset/switch` | Switch between `uci_real` and `synthetic` datasets |
| `POST` | `/dataset/upload` | Upload a custom/Kaggle retail CSV and retrain models |
| `POST` | `/retrain` | Retrain models and persist artifacts |
