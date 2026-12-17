"""Dataset loaders and schema normalizers for real retail & Kaggle CSV datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import holidays
import numpy as np
import pandas as pd

from src.config import DATA_DIR, SKUConfig
from src.data_generator import generate_retail_dataset

REAL_CSV_PATH = DATA_DIR / "real_retail_daily.csv"

_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "Date", "ds", "InvoiceDate", "Order Date", "order_date", "timestamp"),
    "sku_id": ("sku_id", "StockCode", "item", "Store", "store", "Product ID", "product_id", "SKU", "unique_id"),
    "sku_name": ("sku_name", "Description", "Product Name", "product_name", "item_name"),
    "category": ("category", "Category", "Dept", "dept", "StoreType"),
    "demand": ("demand", "Sales", "sales", "Units", "units", "Quantity", "quantity", "y", "qty"),
    "price": ("price", "Price", "UnitPrice", "unit_price"),
    "unit_cost": ("unit_cost", "cost", "Cost"),
    "discount_pct": ("discount_pct", "Discount", "discount"),
    "is_promo": ("is_promo", "Promo", "promo", "onpromotion", "promo_flag"),
    "is_holiday": ("is_holiday", "StateHoliday", "SchoolHoliday", "holiday", "Holiday"),
    "temperature_c": ("temperature_c", "Temperature", "temp", "tavg"),
    "precipitation_mm": ("precipitation_mm", "Precipitation", "precip", "prcp"),
}


def _find_col(columns: Iterable[str], candidates: tuple[str, ...]) -> str | None:
    col_set = set(columns)
    for cand in candidates:
        if cand in col_set:
            return cand
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _coerce_binary(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return (pd.to_numeric(series, errors="coerce").fillna(0) > 0).astype(int)
    vals = series.astype(str).str.strip().str.lower()
    return (~vals.isin({"", "0", "0.0", "none", "false", "no", "nan"})).astype(int)


def normalize_retail_csv(
    raw_df: pd.DataFrame,
    country: str = "GB",
    max_skus: int = 5,
) -> pd.DataFrame:
    """Normalize any retail/Kaggle CSV (e.g. Rossmann, Store-Item, Supermart) into engine schema."""
    if raw_df.empty:
        raise ValueError("Uploaded CSV is empty.")

    df = raw_df.copy()
    date_col = _find_col(df.columns, _COLUMN_ALIASES["date"])
    demand_col = _find_col(df.columns, _COLUMN_ALIASES["demand"])
    if not date_col or not demand_col:
        raise ValueError(
            "CSV must contain a date column (e.g. 'date', 'Date', 'ds') and a demand/sales column "
            "(e.g. 'demand', 'Sales', 'sales', 'Quantity')."
        )

    sku_col = _find_col(df.columns, _COLUMN_ALIASES["sku_id"])
    name_col = _find_col(df.columns, _COLUMN_ALIASES["sku_name"])
    cat_col = _find_col(df.columns, _COLUMN_ALIASES["category"])
    price_col = _find_col(df.columns, _COLUMN_ALIASES["price"])
    cost_col = _find_col(df.columns, _COLUMN_ALIASES["unit_cost"])
    disc_col = _find_col(df.columns, _COLUMN_ALIASES["discount_pct"])
    promo_col = _find_col(df.columns, _COLUMN_ALIASES["is_promo"])
    hol_col = _find_col(df.columns, _COLUMN_ALIASES["is_holiday"])
    temp_col = _find_col(df.columns, _COLUMN_ALIASES["temperature_c"])
    precip_col = _find_col(df.columns, _COLUMN_ALIASES["precipitation_mm"])

    work = pd.DataFrame()
    work["date"] = pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
    work = work.dropna(subset=["date"]).copy()
    idx = work.index

    work["demand"] = pd.to_numeric(df.loc[idx, demand_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    work["sku_id"] = df.loc[idx, sku_col].astype(str).str.strip() if sku_col else "SKU-CUSTOM-001"
    work["sku_name"] = df.loc[idx, name_col].astype(str).str.strip() if name_col else work["sku_id"]
    work["category"] = df.loc[idx, cat_col].astype(str).str.strip() if cat_col else "Retail"

    if price_col:
        work["price"] = pd.to_numeric(df.loc[idx, price_col], errors="coerce")
    else:
        work["price"] = 10.0

    if cost_col:
        work["unit_cost"] = pd.to_numeric(df.loc[idx, cost_col], errors="coerce")
    else:
        work["unit_cost"] = np.nan

    work["discount_pct"] = (
        pd.to_numeric(df.loc[idx, disc_col], errors="coerce").fillna(0.0).clip(0.0, 0.8) if disc_col else 0.0
    )
    work["is_promo"] = _coerce_binary(df.loc[idx, promo_col]) if promo_col else (work["discount_pct"] > 0.05).astype(int)

    if hol_col:
        work["is_holiday"] = _coerce_binary(df.loc[idx, hol_col])
    else:
        work["is_holiday"] = 0

    work["temperature_c"] = (
        pd.to_numeric(df.loc[idx, temp_col], errors="coerce").fillna(15.0) if temp_col else 15.0
    )
    work["precipitation_mm"] = (
        pd.to_numeric(df.loc[idx, precip_col], errors="coerce").fillna(0.0).clip(lower=0.0) if precip_col else 0.0
    )

    # Keep top-N SKUs with longest history to keep multi-SKU training fast
    top_skus = (
        work.groupby("sku_id")["date"]
        .nunique()
        .sort_values(ascending=False)
        .head(max_skus)
        .index.tolist()
    )
    work = work[work["sku_id"].isin(top_skus)].copy()
    work["rev"] = work["demand"] * work["price"].fillna(10.0)

    daily = (
        work.groupby(["sku_id", "date"], as_index=False)
        .agg(
            sku_name=("sku_name", "first"),
            category=("category", "first"),
            demand=("demand", "sum"),
            rev=("rev", "sum"),
            price_mean=("price", "mean"),
            unit_cost=("unit_cost", "median"),
            discount_pct=("discount_pct", "mean"),
            is_promo=("is_promo", "max"),
            is_holiday=("is_holiday", "max"),
            temperature_c=("temperature_c", "mean"),
            precipitation_mm=("precipitation_mm", "mean"),
        )
        .sort_values(["sku_id", "date"])
    )
    daily["price"] = np.where(daily["demand"] > 0, daily["rev"] / np.maximum(daily["demand"], 1e-6), daily["price_mean"])

    # Fill calendar gaps per SKU so lag windows remain exact calendar days
    all_dates = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    years = sorted({d.year for d in all_dates})
    hol_cal = holidays.country_holidays(country, years=years)

    filled_frames = []
    for sku_id, grp in daily.groupby("sku_id"):
        base = pd.DataFrame({"date": all_dates.strftime("%Y-%m-%d")}).merge(grp, on="date", how="left")
        base["sku_id"] = sku_id
        base["sku_name"] = base["sku_name"].ffill().bfill().fillna(sku_id)
        base["category"] = base["category"].ffill().bfill().fillna("Retail")
        base["demand"] = base["demand"].fillna(0.0).round(0).astype(int)
        med_p = float(base["price"].median()) if base["price"].notna().any() else 10.0
        base["price"] = base["price"].ffill().bfill().fillna(med_p).round(2)
        med_c = float(base["unit_cost"].median()) if base["unit_cost"].notna().any() else round(med_p * 0.5, 2)
        base["unit_cost"] = round(med_c, 2)
        base["discount_pct"] = base["discount_pct"].fillna(0.0).round(2)
        base["is_promo"] = base["is_promo"].fillna(0).astype(int)

        dts = pd.to_datetime(base["date"])
        cal_hol_names = [str(hol_cal.get(d.date(), "")) for d in dts]
        cal_hol_flag = np.array([1 if h else 0 for h in cal_hol_names], dtype=int)
        if hol_col:
            base["is_holiday"] = np.maximum(base["is_holiday"].fillna(0).astype(int), cal_hol_flag)
        else:
            base["is_holiday"] = cal_hol_flag
        base["holiday_name"] = [
            name if name else ("Holiday" if flag else "")
            for name, flag in zip(cal_hol_names, base["is_holiday"])
        ]
        base["temperature_c"] = base["temperature_c"].ffill().bfill().fillna(15.0).round(1)
        base["precipitation_mm"] = base["precipitation_mm"].fillna(0.0).round(1)
        filled_frames.append(base)

    out = pd.concat(filled_frames, ignore_index=True)
    cols = [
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
    return out[cols]


def build_sku_catalog_from_df(df: pd.DataFrame) -> dict[str, SKUConfig]:
    """Derive dynamic SKUConfig metadata for every SKU in any normalized retail DataFrame."""
    catalog: dict[str, SKUConfig] = {}
    for sku_id, grp in df.groupby("sku_id"):
        med_price = float(grp["price"].median()) if len(grp) else 10.0
        unit_cost = float(grp["unit_cost"].median()) if "unit_cost" in grp and grp["unit_cost"].notna().any() else round(med_price * 0.5, 2)
        q05 = float(grp["price"].quantile(0.05))
        q95 = float(grp["price"].quantile(0.95))
        min_price = round(max(q05 * 0.85, unit_cost * 1.05, 0.25), 2)
        max_price = round(max(q95 * 1.25, med_price * 1.40, min_price + 1.0), 2)
        catalog[str(sku_id)] = SKUConfig(
            sku_id=str(sku_id),
            name=str(grp["sku_name"].iloc[0]),
            category=str(grp["category"].iloc[0]),
            base_demand=round(float(grp["demand"].mean()), 2),
            base_price=round(med_price, 2),
            unit_cost=round(unit_cost, 2),
            min_price=min_price,
            max_price=max_price,
            price_elasticity=-1.5,
            temp_sensitivity=0.0,
            rain_sensitivity=0.0,
            promo_lift=0.25,
            holiday_lift=0.25,
            weekend_lift=0.15,
        )
    return catalog


def load_dataset(source: str = "uci_real", csv_path: Path | None = None) -> tuple[pd.DataFrame, str]:
    """Load real UCI dataset, synthetic benchmark, or a custom CSV path."""
    if csv_path is not None:
        raw = pd.read_csv(csv_path)
        return normalize_retail_csv(raw), f"custom_csv:{csv_path.name}"

    if source == "uci_real" and REAL_CSV_PATH.exists():
        return pd.read_csv(REAL_CSV_PATH), "uci_real"

    return generate_retail_dataset(save_csv=False), "synthetic"
