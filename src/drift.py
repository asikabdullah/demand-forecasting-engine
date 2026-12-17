"""Covariate and forecast-performance drift monitoring."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src.config import DRIFT_PSI_CRIT, DRIFT_PSI_WARN, DRIFT_WAPE_CRIT_DELTA, DRIFT_WAPE_WARN_DELTA

MONITORED_FEATURES = [
    "price",
    "discount_pct",
    "is_promo",
    "temperature_c",
    "precipitation_mm",
]


@dataclass
class FeatureDriftResult:
    """Covariate drift metrics for a single regressor."""

    feature: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    ref_mean: float
    cur_mean: float
    mean_shift_pct: float
    status: str


@dataclass
class PerformanceDriftResult:
    """Rolling forecast error and bias drift diagnostics."""

    baseline_wape: float
    recent_wape: float
    wape_delta: float
    baseline_mae: float
    recent_mae: float
    mean_bias: float
    bias_zscore: float
    status: str


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index using reference quantile bins."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    # Binary or low-cardinality features use value-level proportions
    unique_vals = np.unique(np.concatenate([ref, cur]))
    if len(unique_vals) <= 4:
        eps = 1e-4
        psi = 0.0
        for val in unique_vals:
            p_ref = max(np.mean(ref == val), eps)
            p_cur = max(np.mean(cur == val), eps)
            psi += (p_cur - p_ref) * np.log(p_cur / p_ref)
        return float(max(psi, 0.0))

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    eps = 1e-4
    ref_pct = np.maximum(ref_counts / max(len(ref), 1), eps)
    cur_pct = np.maximum(cur_counts / max(len(cur), 1), eps)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return max(psi, 0.0)


def _classify_psi(psi: float) -> str:
    if psi >= DRIFT_PSI_CRIT:
        return "CRITICAL"
    if psi >= DRIFT_PSI_WARN:
        return "WARNING"
    return "OK"


def evaluate_covariate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: list[str] | None = None,
) -> list[FeatureDriftResult]:
    """Compare reference vs current regressor distributions using PSI and KS test."""
    cols = features or MONITORED_FEATURES
    results: list[FeatureDriftResult] = []
    for col in cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = reference_df[col].dropna().to_numpy(dtype=float)
        cur_vals = current_df[col].dropna().to_numpy(dtype=float)
        psi = compute_psi(ref_vals, cur_vals)
        ks_stat, ks_p = stats.ks_2samp(ref_vals, cur_vals)
        ref_mean = float(np.mean(ref_vals)) if len(ref_vals) else 0.0
        cur_mean = float(np.mean(cur_vals)) if len(cur_vals) else 0.0
        denom = abs(ref_mean) if abs(ref_mean) > 1e-6 else 1.0
        shift_pct = ((cur_mean - ref_mean) / denom) * 100.0
        results.append(
            FeatureDriftResult(
                feature=col,
                psi=round(psi, 4),
                ks_statistic=round(float(ks_stat), 4),
                ks_pvalue=round(float(ks_p), 5),
                ref_mean=round(ref_mean, 3),
                cur_mean=round(cur_mean, 3),
                mean_shift_pct=round(float(shift_pct), 2),
                status=_classify_psi(psi),
            )
        )
    return results


def _wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum(np.abs(y_true)))
    return float(np.sum(np.abs(y_true - y_pred)) / denom) if denom > 1e-6 else 0.0


def evaluate_performance_drift(
    baseline_actual: np.ndarray,
    baseline_pred: np.ndarray,
    recent_actual: np.ndarray,
    recent_pred: np.ndarray,
) -> PerformanceDriftResult:
    """Detect forecast accuracy degradation (WAPE jump) and systematic bias shift."""
    base_y = np.asarray(baseline_actual, dtype=float)
    base_p = np.asarray(baseline_pred, dtype=float)
    rec_y = np.asarray(recent_actual, dtype=float)
    rec_p = np.asarray(recent_pred, dtype=float)

    base_wape = _wape(base_y, base_p)
    rec_wape = _wape(rec_y, rec_p)
    wape_delta = rec_wape - base_wape

    base_mae = float(np.mean(np.abs(base_y - base_p)))
    rec_mae = float(np.mean(np.abs(rec_y - rec_p)))

    base_resid = base_y - base_p
    rec_resid = rec_y - rec_p
    mean_bias = float(np.mean(rec_resid))
    se_resid = float(np.std(base_resid, ddof=1) / np.sqrt(max(len(rec_resid), 1)))
    bias_z = mean_bias / se_resid if se_resid > 1e-6 else 0.0

    if wape_delta >= DRIFT_WAPE_CRIT_DELTA or abs(bias_z) >= 3.5:
        status = "CRITICAL"
    elif wape_delta >= DRIFT_WAPE_WARN_DELTA or abs(bias_z) >= 2.2:
        status = "WARNING"
    else:
        status = "OK"

    return PerformanceDriftResult(
        baseline_wape=round(base_wape, 4),
        recent_wape=round(rec_wape, 4),
        wape_delta=round(wape_delta, 4),
        baseline_mae=round(base_mae, 2),
        recent_mae=round(rec_mae, 2),
        mean_bias=round(mean_bias, 2),
        bias_zscore=round(bias_z, 2),
        status=status,
    )


def build_drift_report(
    sku_id: str,
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    baseline_actual: np.ndarray,
    baseline_pred: np.ndarray,
    recent_actual: np.ndarray,
    recent_pred: np.ndarray,
) -> dict:
    """Aggregate covariate and performance drift into an API-ready report."""
    cov_results = evaluate_covariate_drift(reference_df, current_df)
    perf_result = evaluate_performance_drift(
        baseline_actual=baseline_actual,
        baseline_pred=baseline_pred,
        recent_actual=recent_actual,
        recent_pred=recent_pred,
    )

    statuses = [r.status for r in cov_results] + [perf_result.status]
    if "CRITICAL" in statuses:
        overall = "CRITICAL"
        recommendation = "Retraining recommended: significant covariate or forecast error drift detected."
    elif "WARNING" in statuses:
        overall = "WARNING"
        recommendation = "Monitor closely: moderate distribution or residual shift detected."
    else:
        overall = "OK"
        recommendation = "Healthy: covariates and forecast residuals remain within reference bounds."

    return {
        "sku_id": sku_id,
        "overall_status": overall,
        "retrain_recommended": overall == "CRITICAL",
        "recommendation": recommendation,
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "covariate_drift": [asdict(r) for r in cov_results],
        "performance_drift": asdict(perf_result),
    }
