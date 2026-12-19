"""Statistical modeling: hypothesis testing, regression, and causal
inference utilities used to validate that an intervention (e.g. a sleep
coaching nudge) has a real, non-random effect on outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors


def welch_t_test(group_a: pd.Series, group_b: pd.Series) -> dict:
    t_stat, p_value = stats.ttest_ind(group_a.dropna(), group_b.dropna(), equal_var=False)
    return {
        "test": "welch_t_test",
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "significant_at_0.05": bool(p_value < 0.05),
        "mean_a": float(group_a.mean()),
        "mean_b": float(group_b.mean()),
    }


def one_way_anova(*groups: pd.Series) -> dict:
    f_stat, p_value = stats.f_oneway(*[g.dropna() for g in groups])
    return {"test": "anova", "f_stat": float(f_stat), "p_value": float(p_value), "significant_at_0.05": bool(p_value < 0.05)}


def pearson_correlation(x: pd.Series, y: pd.Series) -> dict:
    mask = x.notna() & y.notna()
    r, p_value = stats.pearsonr(x[mask], y[mask])
    return {"r": float(r), "p_value": float(p_value), "n": int(mask.sum())}


def ols_regression_summary(X: pd.DataFrame, y: pd.Series) -> dict:
    import statsmodels.api as sm

    X_const = sm.add_constant(X.select_dtypes(include=[np.number]))
    model = sm.OLS(y, X_const, missing="drop").fit()
    return {
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "coefficients": model.params.to_dict(),
        "p_values": model.pvalues.to_dict(),
    }


def propensity_score_matching(
    df: pd.DataFrame, treatment_col: str, covariate_cols: list[str], outcome_col: str, k_neighbors: int = 1
) -> dict:
    """Estimates an average treatment effect on the treated (ATT) via
    nearest-neighbor propensity score matching — e.g. did users who got a
    "low HRV, consider an easy day" nudge actually recover readiness faster
    than similar users who didn't get it.
    """
    data = df.dropna(subset=covariate_cols + [treatment_col, outcome_col]).copy()
    X = data[covariate_cols].values
    treated_mask = data[treatment_col].astype(bool).values

    ps_model = LogisticRegression(max_iter=1000).fit(X, treated_mask)
    propensity = ps_model.predict_proba(X)[:, 1]
    data["propensity"] = propensity

    treated = data[treated_mask]
    control = data[~treated_mask]
    if treated.empty or control.empty:
        return {"att": None, "n_treated": len(treated), "n_control": len(control), "note": "insufficient variation"}

    nn = NearestNeighbors(n_neighbors=min(k_neighbors, len(control))).fit(control[["propensity"]].values)
    _, idx = nn.kneighbors(treated[["propensity"]].values)
    matched_control_outcomes = control.iloc[idx.flatten()][outcome_col].values.reshape(len(treated), k_neighbors).mean(axis=1)

    att = float(treated[outcome_col].values.mean() - matched_control_outcomes.mean())
    return {"att": att, "n_treated": len(treated), "n_control": len(control)}


def uplift_by_quantile(df: pd.DataFrame, score_col: str, treatment_col: str, outcome_col: str, n_bins: int = 4) -> pd.DataFrame:
    data = df.copy()
    data["bin"] = pd.qcut(data[score_col].rank(method="first"), n_bins, labels=False)
    rows = []
    for b, grp in data.groupby("bin"):
        treated_mean = grp.loc[grp[treatment_col].astype(bool), outcome_col].mean()
        control_mean = grp.loc[~grp[treatment_col].astype(bool), outcome_col].mean()
        rows.append({"bin": int(b), "n": len(grp), "treated_mean": treated_mean, "control_mean": control_mean, "uplift": treated_mean - control_mean})
    return pd.DataFrame(rows)
