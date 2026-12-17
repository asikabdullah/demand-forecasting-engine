"""Reproducible script to build data/real_retail_daily.csv from UCI Online Retail II + Open-Meteo."""

from __future__ import annotations

import zipfile
from pathlib import Path

import holidays
import httpx
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
OUT_CSV = ROOT_DIR / "data" / "real_retail_daily.csv"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
TARGET_SKUS = {
    "85123A": {"name": "White Hanging Heart T-Light Holder", "category": "Home Decor", "cost_ratio": 0.48},
    "85099B": {"name": "Jumbo Bag Red Retrospot", "category": "Bags & Totes", "cost_ratio": 0.45},
    "20725": {"name": "Lunch Bag Red Retrospot", "category": "Bags & Totes", "cost_ratio": 0.46},
}


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "online_retail_ii.zip"
    xlsx_path = RAW_DIR / "online_retail_II.xlsx"

    if not xlsx_path.exists():
        if not zip_path.exists():
            print(f"Downloading {UCI_ZIP_URL} ...")
            with httpx.stream("GET", UCI_ZIP_URL, follow_redirects=True, timeout=90.0) as resp:
                resp.raise_for_status()
                with open(zip_path, "wb") as f:
                    for chunk in resp.iter_bytes(65536):
                        f.write(chunk)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("online_retail_II.xlsx", RAW_DIR)

    xl = pd.ExcelFile(xlsx_path)
    raw = pd.concat([pd.read_excel(xl, s) for s in xl.sheet_names], ignore_index=True)
    raw = raw.dropna(subset=["StockCode", "Description", "InvoiceDate", "Quantity", "Price"])
    raw = raw[(raw["Quantity"] > 0) & (raw["Price"] > 0)]
    raw = raw[~raw["Invoice"].astype(str).str.startswith("C")]
    raw["StockCode"] = raw["StockCode"].astype(str).str.strip()
    raw["date"] = pd.to_datetime(raw["InvoiceDate"]).dt.strftime("%Y-%m-%d")

    sub = raw[raw["StockCode"].isin(TARGET_SKUS.keys())].copy()
    q995 = sub.groupby("StockCode")["Quantity"].transform(lambda s: s.quantile(0.995))
    sub = sub[sub["Quantity"] <= q995].copy()
    sub["rev"] = sub["Quantity"] * sub["Price"]

    min_d, max_d = sub["date"].min(), sub["date"].max()
    all_dates = pd.date_range(min_d, max_d, freq="D")

    w_url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude=51.5074&longitude=-0.1278&start_date={min_d}&end_date={max_d}"
        "&daily=temperature_2m_mean,precipitation_sum&timezone=UTC"
    )
    w_json = httpx.get(w_url, timeout=30.0).json()["daily"]
    w_df = pd.DataFrame(
        {
            "date": w_json["time"],
            "temperature_c": np.round(w_json["temperature_2m_mean"], 1),
            "precipitation_mm": np.round(w_json["precipitation_sum"], 1),
        }
    )

    uk_hol = holidays.country_holidays("GB", years=[2009, 2010, 2011, 2012])

    frames = []
    for sku_id, meta in TARGET_SKUS.items():
        s = sub[sub["StockCode"] == sku_id]
        daily = s.groupby("date").agg(demand=("Quantity", "sum"), total_rev=("rev", "sum")).reset_index()
        daily["price"] = np.round(daily["total_rev"] / daily["demand"], 2)
        full = pd.DataFrame({"date": all_dates.strftime("%Y-%m-%d")}).merge(
            daily[["date", "demand", "price"]], on="date", how="left"
        )
        full["demand"] = full["demand"].fillna(0).astype(int)
        med_price = float(full["price"].median())
        full["price"] = full["price"].ffill().bfill().fillna(med_price)
        list_price = full["price"].rolling(28, min_periods=1).quantile(0.75)
        full["discount_pct"] = np.round(
            np.clip((list_price - full["price"]) / np.maximum(list_price, 0.1), 0.0, 0.6), 2
        )
        full["is_promo"] = (full["discount_pct"] >= 0.08).astype(int)
        full["sku_id"] = sku_id
        full["sku_name"] = meta["name"]
        full["category"] = meta["category"]
        full["unit_cost"] = round(med_price * meta["cost_ratio"], 2)
        dts = pd.to_datetime(full["date"])
        full["holiday_name"] = [str(uk_hol.get(d.date(), "")) for d in dts]
        full["is_holiday"] = (full["holiday_name"] != "").astype(int)
        full = full.merge(w_df, on="date", how="left")
        frames.append(full)

    out = pd.concat(frames, ignore_index=True)
    out = out[
        [
            "date",
            "sku_id",
            "sku_name",
            "category",
            "demand",
            "price",
            "unit_cost",
            "discount_pct",
            "is_promo",
            "is_holiday",
            "holiday_name",
            "temperature_c",
            "precipitation_mm",
        ]
    ]
    out.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV} ({len(out)} rows)")


if __name__ == "__main__":
    main()
