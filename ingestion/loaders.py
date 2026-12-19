"""Multi-format ingestion layer.

Apple Watch health data shows up in the wild in at least five shapes:
  - CSV exports from third-party dashboards
  - JSON payloads from a companion API / webhook
  - Apple Health's native `export.xml` (HealthKit `<Record>` / `<Workout>` elements)
  - Parquet, from a curated lakehouse layer (see aws/ Glue curated zone)
  - Relational rows from an operational SQL database

`IngestionPipeline` normalizes all five into pandas DataFrames with a
consistent column contract so every downstream feature-engineering /
ML / NLP module is format-agnostic.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd

# Apple Health export.xml uses these HKQuantityTypeIdentifier strings.
HK_TYPE_MAP = {
    "HKQuantityTypeIdentifierHeartRate": "resting_hr_bpm",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv_sdnn_ms",
    "HKQuantityTypeIdentifierOxygenSaturation": "spo2_pct",
    "HKQuantityTypeIdentifierVO2Max": "vo2_max",
    "HKQuantityTypeIdentifierRespiratoryRate": "respiratory_rate",
    "HKQuantityTypeIdentifierStepCount": "steps",
    "HKQuantityTypeIdentifierActiveEnergyBurned": "active_energy_kcal",
    "HKQuantityTypeIdentifierWalkingSpeed": "walking_speed_m_s",
    "HKQuantityTypeIdentifierWalkingAsymmetryPercentage": "walking_asymmetry_pct",
    "HKQuantityTypeIdentifierEnvironmentalAudioExposure": "db_level",
}


class IngestionError(ValueError):
    pass


def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return _parse_timestamp_columns(df)


def load_json(path: str | Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    records = payload["records"] if isinstance(payload, dict) and "records" in payload else payload
    df = pd.json_normalize(records)
    return _parse_timestamp_columns(df)


def load_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_sql(db_path: str | Path, query: str) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(query, conn)


def load_apple_health_xml(path: str | Path) -> pd.DataFrame:
    """Parses a HealthKit `export.xml`-style document into a long DataFrame
    of (user_id, timestamp, metric, value) rows, one per `<Record>`.
    """
    tree = ET.parse(path)
    root = tree.getroot()
    rows = []
    for record in root.iter("Record"):
        hk_type = record.get("type", "")
        metric = HK_TYPE_MAP.get(hk_type)
        if metric is None:
            continue
        rows.append(
            {
                "user_id": record.get("sourceName", "unknown_user"),
                "timestamp": record.get("startDate"),
                "metric": metric,
                "value": float(record.get("value", "nan")),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    return df


def apple_health_xml_to_wide(path: str | Path) -> pd.DataFrame:
    """Pivots the long `load_apple_health_xml` output into one row per
    (user_id, day) with one column per metric, matching the shape produced
    by the CSV / JSON / Parquet / SQL loaders.
    """
    long_df = load_apple_health_xml(path)
    if long_df.empty:
        return long_df
    long_df["activity_date"] = long_df["timestamp"].dt.date
    wide = (
        long_df.groupby(["user_id", "activity_date", "metric"])["value"]
        .mean()
        .unstack("metric")
        .reset_index()
    )
    return wide


def _parse_timestamp_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if "date" in col.lower() or "timestamp" in col.lower() or col.lower() == "start_time":
            try:
                df[col] = pd.to_datetime(df[col], errors="raise")
            except (ValueError, TypeError):
                pass
    return df


class IngestionPipeline:
    """Format-dispatching entry point: `.load(path)` figures out CSV / JSON /
    XML / Parquet from the extension and returns a normalized DataFrame.
    """

    LOADERS = {
        ".csv": load_csv,
        ".json": load_json,
        ".parquet": load_parquet,
        ".xml": apple_health_xml_to_wide,
    }

    def load(self, path: str | Path) -> pd.DataFrame:
        path = Path(path)
        loader = self.LOADERS.get(path.suffix.lower())
        if loader is None:
            raise IngestionError(f"Unsupported ingestion format: {path.suffix}")
        return loader(path)

    def load_many(self, paths: list[str | Path]) -> pd.DataFrame:
        frames = [self.load(p) for p in paths]
        frames = [f for f in frames if f is not None and not f.empty]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True, sort=False)
