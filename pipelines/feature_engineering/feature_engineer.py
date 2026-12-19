"""Raw per-domain tables -> model-ready feature frames.

Builds rolling-window features (the kind a GBM / LSTM / Transformer below
actually consumes): trailing means, EMA baselines, deltas-from-baseline,
and simple join keys across the heart-vitals / sleep / activity domains.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_features(df: pd.DataFrame, value_col: str, group_col: str = "user_id", windows=(3, 7, 14)) -> pd.DataFrame:
    df = df.sort_values([group_col, df.columns[df.columns.str.contains("date|timestamp")][0]])
    out = df.copy()
    grouped = out.groupby(group_col)[value_col]
    for w in windows:
        out[f"{value_col}_roll_mean_{w}"] = grouped.transform(lambda s: s.rolling(w, min_periods=1).mean())
        out[f"{value_col}_roll_std_{w}"] = grouped.transform(lambda s: s.rolling(w, min_periods=1).std().fillna(0))
    out[f"{value_col}_ema_baseline"] = grouped.transform(lambda s: s.ewm(span=30, min_periods=1).mean())
    out[f"{value_col}_delta_from_baseline"] = out[value_col] - out[f"{value_col}_ema_baseline"]
    return out


def build_heart_vitals_features(heart_vitals: pd.DataFrame) -> pd.DataFrame:
    df = heart_vitals.copy()
    df = _rolling_features(df, "resting_hr_bpm")
    df = _rolling_features(df, "hrv_sdnn_ms")
    df["hr_hrv_coupling"] = df["hrv_sdnn_ms"] / df["resting_hr_bpm"].replace(0, np.nan)
    return df


def build_sleep_features(sleep: pd.DataFrame) -> pd.DataFrame:
    df = sleep.copy()
    df["total_sleep_minutes"] = df[["deep_minutes", "core_minutes", "rem_minutes", "awake_minutes"]].sum(axis=1)
    df["deep_sleep_pct"] = df["deep_minutes"] / df["total_sleep_minutes"].replace(0, np.nan)
    df["rem_sleep_pct"] = df["rem_minutes"] / df["total_sleep_minutes"].replace(0, np.nan)
    df["sleep_efficiency_pct"] = 1 - df["awake_minutes"] / df["total_sleep_minutes"].replace(0, np.nan)
    df = _rolling_features(df, "sleep_score")
    df = _rolling_features(df, "readiness_score")
    return df


def build_activity_features(activity: pd.DataFrame) -> pd.DataFrame:
    df = activity.copy()
    df["rings_closed"] = (
        (df["move_ring_pct"] >= 100).astype(int)
        + (df["exercise_ring_pct"] >= 100).astype(int)
        + (df["stand_ring_pct"] >= 100).astype(int)
    )
    df = _rolling_features(df, "steps")
    df = _rolling_features(df, "active_energy_kcal")
    return df


def build_training_frame(
    heart_vitals: pd.DataFrame,
    sleep: pd.DataFrame,
    activity: pd.DataFrame,
    target_col: str = "sleep_score",
    horizon_days: int = 1,
) -> tuple[pd.DataFrame, pd.Series]:
    """Joins the three domains on (user_id, day) and shifts the target
    forward by `horizon_days` to build a supervised next-day forecasting
    frame, e.g. "predict tomorrow's sleep_score from today's signals".
    """
    hv = build_heart_vitals_features(heart_vitals)
    hv["day"] = pd.to_datetime(hv["timestamp"]).dt.date
    sl = build_sleep_features(sleep)
    sl["day"] = pd.to_datetime(sl["sleep_date"])
    sl["day"] = sl["day"].dt.date
    ac = build_activity_features(activity)
    ac["day"] = pd.to_datetime(ac["activity_date"]).dt.date

    merged = hv.merge(sl, on=["user_id", "day"], how="inner", suffixes=("", "_sleep"))
    merged = merged.merge(ac, on=["user_id", "day"], how="inner", suffixes=("", "_activity"))
    merged = merged.sort_values(["user_id", "day"])

    merged["target"] = merged.groupby("user_id")[target_col].shift(-horizon_days)
    merged = merged.dropna(subset=["target"])

    feature_cols = [
        c
        for c in merged.columns
        if c
        not in {
            "user_id",
            "day",
            "timestamp",
            "sleep_date",
            "activity_date",
            "target",
            "irregular_rhythm_notification",
            "sleep_apnea_notification",
            "high_hr_alert",
            "low_hr_alert",
        }
        and pd.api.types.is_numeric_dtype(merged[c])
    ]
    X = merged[["user_id", "day"] + feature_cols].reset_index(drop=True)
    y = merged["target"].reset_index(drop=True)
    return X, y
