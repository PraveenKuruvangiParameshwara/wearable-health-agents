"""A/B experiment design and analysis: sample-size planning (power
analysis) and a two-proportion / two-mean significance test for
evaluating e.g. "does a cardiac-agent nudge increase ECG app usage" or
"does the new forecaster improve readiness-score accuracy".
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def required_sample_size(baseline_rate: float, minimum_detectable_effect: float, alpha: float = 0.05, power: float = 0.8) -> int:
    p1 = baseline_rate
    p2 = baseline_rate + minimum_detectable_effect
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    pooled = (p1 + p2) / 2
    n = ((z_alpha * np.sqrt(2 * pooled * (1 - pooled)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (minimum_detectable_effect**2)
    return int(np.ceil(n))


def two_proportion_z_test(successes_a: int, n_a: int, successes_b: int, n_b: int) -> dict:
    p_a, p_b = successes_a / n_a, successes_b / n_b
    p_pool = (successes_a + successes_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se if se > 0 else 0.0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return {"rate_a": p_a, "rate_b": p_b, "z_stat": float(z), "p_value": float(p_value), "significant_at_0.05": bool(p_value < 0.05)}


def two_mean_t_test(sample_a: np.ndarray, sample_b: np.ndarray) -> dict:
    t_stat, p_value = stats.ttest_ind(sample_a, sample_b, equal_var=False)
    effect_size = (np.mean(sample_b) - np.mean(sample_a)) / np.sqrt((np.var(sample_a) + np.var(sample_b)) / 2)
    return {"mean_a": float(np.mean(sample_a)), "mean_b": float(np.mean(sample_b)), "t_stat": float(t_stat), "p_value": float(p_value), "cohens_d": float(effect_size)}
