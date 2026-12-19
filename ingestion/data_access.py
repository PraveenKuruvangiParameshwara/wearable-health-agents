"""Single data-access bridge used by the FastAPI app, the CLI bot, and
the Streamlit dashboard: loads every generated Parquet table once,
generating the sample dataset on first run if it doesn't exist yet.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from config.settings import settings

TABLE_NAMES = [
    "user_profiles", "heart_vitals", "ecg_records", "blood_oxygen", "hypertension_notifications",
    "sleep_records", "cycle_insights", "activity_records", "workout_records", "mobility",
    "safety_events", "noise_exposure", "mindfulness", "journal_entries", "health_age",
]


@lru_cache(maxsize=1)
def load_all_tables() -> dict[str, pd.DataFrame]:
    sample_dir = settings.sample_data_dir
    if not (sample_dir / "user_profiles.parquet").exists():
        from ingestion.sample_data_generator import generate_all

        return generate_all()

    tables = {}
    for name in TABLE_NAMES:
        path = sample_dir / f"{name}.parquet"
        tables[name] = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return tables


def list_user_ids() -> list[str]:
    return sorted(load_all_tables()["user_profiles"]["user_id"].tolist())


def get_user_profile(user_id: str) -> pd.Series:
    profiles = load_all_tables()["user_profiles"]
    row = profiles[profiles["user_id"] == user_id]
    if row.empty:
        raise KeyError(f"Unknown user_id: {user_id}")
    return row.iloc[0]


def get_user_tables(user_id: str) -> dict[str, pd.DataFrame]:
    tables = load_all_tables()
    return {name: df[df["user_id"] == user_id].copy() if "user_id" in df.columns and not df.empty else df for name, df in tables.items()}
