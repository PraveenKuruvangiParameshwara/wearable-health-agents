import pandas as pd

from config.settings import settings
from ingestion.loaders import IngestionPipeline, load_apple_health_xml


def test_sample_tables_generated(sample_tables):
    assert "user_profiles" in sample_tables
    assert len(sample_tables["user_profiles"]) == 10
    assert len(sample_tables["heart_vitals"]) > 0


def test_csv_ingestion(sample_tables):
    path = settings.sample_data_dir / "activity_records_sample.csv"
    df = IngestionPipeline().load(path)
    assert isinstance(df, pd.DataFrame)
    assert "steps" in df.columns


def test_json_ingestion(sample_tables):
    path = settings.sample_data_dir / "journal_entries_sample.json"
    df = IngestionPipeline().load(path)
    assert isinstance(df, pd.DataFrame)


def test_apple_health_xml_ingestion(sample_tables):
    path = settings.sample_data_dir / "export_sample.xml"
    long_df = load_apple_health_xml(path)
    assert not long_df.empty
    assert {"user_id", "timestamp", "metric", "value"}.issubset(long_df.columns)


def test_parquet_ingestion(sample_tables):
    path = settings.sample_data_dir / "user_profiles.parquet"
    df = IngestionPipeline().load(path)
    assert "user_id" in df.columns
