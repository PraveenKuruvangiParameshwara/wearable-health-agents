from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM providers
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    coach_model: str = "claude-opus-5-5"  # LLM router + tool-calling coach (needs anthropic_api_key)
    bedrock_model_id: str = "anthropic.claude-3-sonnet-20240229-v1:0"

    # AWS
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_region: str = "us-east-1"
    aws_s3_bucket: str = "wearable-health-agents"
    sagemaker_role_arn: str = ""
    sagemaker_default_bucket: str = "wearable-health-agents"
    glue_database: str = "apple_watch_curated"
    redshift_host: str = ""
    redshift_port: int = 5439
    redshift_db: str = "applewatch"
    dynamodb_table_events: str = "apple_watch_realtime_events"

    # RAG / vector store
    chroma_persist_dir: str = str(ROOT_DIR / "data" / "chroma_db")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Paths
    data_dir: Path = ROOT_DIR / "data"
    sample_data_dir: Path = ROOT_DIR / "data" / "sample"
    model_registry_dir: Path = ROOT_DIR / "model_registry"
    knowledge_base_dir: Path = ROOT_DIR / "rag" / "knowledge_base"

    log_level: str = "INFO"


settings = Settings()

# Apple Watch device tiers and the features each tier supports.
# SE 3 omits the diagnostic-grade sensors (ECG, Blood Oxygen, hypertension
# notifications) that ship on Series 12 and Ultra 4.
DEVICE_FEATURES = {
    "Apple Watch SE 3": {
        "ecg": False,
        "blood_oxygen": False,
        "hypertension_notifications": False,
        "satellite": False,
        "always_on_display": False,
        "max_brightness_nits": 1000,
        "battery_hours_normal": 18,
    },
    "Apple Watch Series 12": {
        "ecg": True,
        "blood_oxygen": True,
        "hypertension_notifications": True,
        "satellite": False,
        "always_on_display": True,
        "max_brightness_nits": 2000,
        "battery_hours_normal": 24,
    },
    "Apple Watch Ultra 4": {
        "ecg": True,
        "blood_oxygen": True,
        "hypertension_notifications": True,
        "satellite": True,
        "always_on_display": True,
        "max_brightness_nits": 3000,
        "battery_hours_normal": 50,
    },
}
