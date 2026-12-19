"""Data/model drift monitoring: Population Stability Index (PSI) and
Kolmogorov-Smirnov test between a training-time reference distribution
and live production inputs — the MLOps "model monitoring" requirement.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def population_stability_index(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    breakpoints = np.linspace(0, 100, n_bins + 1)
    bin_edges = np.percentile(reference, breakpoints)
    bin_edges[0], bin_edges[-1] = -np.inf, np.inf

    ref_pct = np.histogram(reference, bins=bin_edges)[0] / len(reference)
    cur_pct = np.histogram(current, bins=bin_edges)[0] / len(current)
    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_drift_test(reference: np.ndarray, current: np.ndarray, alpha: float = 0.05) -> dict:
    statistic, p_value = stats.ks_2samp(reference, current)
    return {"ks_statistic": float(statistic), "p_value": float(p_value), "drift_detected": bool(p_value < alpha)}


def drift_report(reference: dict[str, np.ndarray], current: dict[str, np.ndarray]) -> dict:
    report = {}
    for feature in reference:
        if feature not in current:
            continue
        psi = population_stability_index(reference[feature], current[feature])
        ks = ks_drift_test(reference[feature], current[feature])
        severity = "high" if psi > 0.25 else "moderate" if psi > 0.1 else "low"
        report[feature] = {"psi": psi, "severity": severity, **ks}
    return report
