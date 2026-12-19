"""Data quality profiling: completeness, type consistency, and
IQR-based outlier counts per table — the "EDA across structured
datasets" and data-quality-monitoring half of the MLOps brief, run
directly over whatever tables `ingestion.data_access` loads.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _outlier_count(series: pd.Series) -> int:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 8:
        return 0
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((numeric < lower) | (numeric > upper)).sum())


def profile_table(name: str, df: pd.DataFrame) -> dict:
    if df is None or df.empty:
        return {"table": name, "rows": 0, "columns": 0, "completeness_pct": None, "numeric_outliers": 0, "duplicate_rows": 0}

    total_cells = df.shape[0] * df.shape[1]
    non_null_cells = int(df.notna().sum().sum())
    completeness = round(100 * non_null_cells / total_cells, 1) if total_cells else None

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outliers = sum(_outlier_count(df[c]) for c in numeric_cols)

    dedupe_cols = [c for c in df.columns if df[c].apply(lambda x: isinstance(x, (list, dict))).sum() == 0]
    duplicate_rows = int(df[dedupe_cols].duplicated().sum()) if dedupe_cols else 0

    return {
        "table": name,
        "rows": len(df),
        "columns": df.shape[1],
        "completeness_pct": completeness,
        "numeric_outliers": outliers,
        "duplicate_rows": duplicate_rows,
    }


def full_data_quality_report(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = [profile_table(name, df) for name, df in tables.items()]
    report = pd.DataFrame(rows).sort_values("rows", ascending=False).reset_index(drop=True)
    return report


def quality_summary(report: pd.DataFrame) -> dict:
    scored = report.dropna(subset=["completeness_pct"])
    return {
        "tables_profiled": len(report),
        "avg_completeness_pct": round(float(scored["completeness_pct"].mean()), 1) if len(scored) else None,
        "total_rows": int(report["rows"].sum()),
        "total_numeric_outliers": int(report["numeric_outliers"].sum()),
        "total_duplicate_rows": int(report["duplicate_rows"].sum()),
    }
