"""Configuration, SKU catalog metadata, and paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class SKUConfig:
    """Static business configuration for a single retail SKU."""

    sku_id: str
    name: str
    category: str
    base_demand: float
    base_price: float
    unit_cost: float
    min_price: float
    max_price: float
    price_elasticity: float
    temp_sensitivity: float
    rain_sensitivity: float
    promo_lift: float
    holiday_lift: float
    weekend_lift: float


SKU_CATALOG: dict[str, SKUConfig] = {
    "SKU-BEV-001": SKUConfig(
        sku_id="SKU-BEV-001",
        name="Sparkling Citrus Cold Brew (12-Pack)",
        category="Beverages",
        base_demand=185.0,
        base_price=18.0,
        unit_cost=8.5,
        min_price=12.0,
        max_price=26.0,
        price_elasticity=-1.65,
        temp_sensitivity=2.6,
        rain_sensitivity=-1.8,
        promo_lift=0.32,
        holiday_lift=0.28,
        weekend_lift=0.22,
    ),
    "SKU-SNK-002": SKUConfig(
        sku_id="SKU-SNK-002",
        name="Artisan Sea-Salt Kettle Chips (Family Bag)",
        category="Snacks",
        base_demand=240.0,
        base_price=6.5,
        unit_cost=2.4,
        min_price=4.0,
        max_price=10.0,
        price_elasticity=-1.35,
        temp_sensitivity=0.4,
        rain_sensitivity=1.4,
        promo_lift=0.28,
        holiday_lift=0.38,
        weekend_lift=0.30,
    ),
    "SKU-ELC-003": SKUConfig(
        sku_id="SKU-ELC-003",
        name="Smart USB-C GaN Travel Charger (65W)",
        category="Electronics",
        base_demand=75.0,
        base_price=45.0,
        unit_cost=21.0,
        min_price=29.0,
        max_price=62.0,
        price_elasticity=-1.95,
        temp_sensitivity=-0.1,
        rain_sensitivity=0.9,
        promo_lift=0.42,
        holiday_lift=0.55,
        weekend_lift=0.10,
    ),
}

DEFAULT_HORIZON_DAYS = 14
TEST_HOLD_OUT_DAYS = 30
LAG_DAYS = (1, 7, 14, 28)
ROLLING_WINDOWS = (7, 14, 28)
DRIFT_PSI_WARN = 0.10
DRIFT_PSI_CRIT = 0.25
DRIFT_WAPE_WARN_DELTA = 0.04
DRIFT_WAPE_CRIT_DELTA = 0.08
