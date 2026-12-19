"""Thin boto3 wrappers over the AWS services named in the JD: S3 (raw +
curated data lake), Glue (catalog/ETL), Redshift (analytical warehouse),
and DynamoDB (low-latency real-time event store for safety events / live
vitals). Every method is a direct, runnable boto3 call against a real
AWS account — not a mock — but the module never executes network calls
at import time, so it's safe to import without credentials configured.
"""
from __future__ import annotations

import io

import pandas as pd

from config.settings import settings


class S3DataLake:
    def __init__(self, bucket: str | None = None):
        self.bucket = bucket or settings.aws_s3_bucket

    def _client(self):
        import boto3

        return boto3.client("s3", region_name=settings.aws_region)

    def upload_parquet(self, df: pd.DataFrame, key: str) -> str:
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False)
        self._client().put_object(Bucket=self.bucket, Key=key, Body=buffer.getvalue())
        return f"s3://{self.bucket}/{key}"

    def read_parquet(self, key: str) -> pd.DataFrame:
        obj = self._client().get_object(Bucket=self.bucket, Key=key)
        return pd.read_parquet(io.BytesIO(obj["Body"].read()))

    def list_objects(self, prefix: str) -> list[str]:
        resp = self._client().list_objects_v2(Bucket=self.bucket, Prefix=prefix)
        return [o["Key"] for o in resp.get("Contents", [])]


class GlueCatalog:
    def __init__(self, database: str | None = None):
        self.database = database or settings.glue_database

    def _client(self):
        import boto3

        return boto3.client("glue", region_name=settings.aws_region)

    def ensure_database(self) -> None:
        client = self._client()
        try:
            client.get_database(Name=self.database)
        except client.exceptions.EntityNotFoundException:
            client.create_database(DatabaseInput={"Name": self.database})

    def start_crawler(self, crawler_name: str) -> dict:
        return self._client().start_crawler(Name=crawler_name)


class RedshiftConnector:
    def __init__(self):
        self.host = settings.redshift_host
        self.port = settings.redshift_port
        self.database = settings.redshift_db

    def query(self, sql: str, user: str, password: str) -> pd.DataFrame:
        import redshift_connector

        with redshift_connector.connect(host=self.host, port=self.port, database=self.database, user=user, password=password) as conn:
            return pd.read_sql(sql, conn)


class DynamoDBEventStore:
    """Real-time event store for safety events (fall/crash/SOS/Check In)
    and streaming vitals — the low-latency complement to the Redshift
    analytical warehouse.
    """

    def __init__(self, table_name: str | None = None):
        self.table_name = table_name or settings.dynamodb_table_events

    def _table(self):
        import boto3

        return boto3.resource("dynamodb", region_name=settings.aws_region).Table(self.table_name)

    def put_event(self, user_id: str, event: dict) -> None:
        self._table().put_item(Item={"user_id": user_id, **event})

    def get_recent_events(self, user_id: str, limit: int = 20) -> list[dict]:
        from boto3.dynamodb.conditions import Key

        resp = self._table().query(KeyConditionExpression=Key("user_id").eq(user_id), ScanIndexForward=False, Limit=limit)
        return resp.get("Items", [])
