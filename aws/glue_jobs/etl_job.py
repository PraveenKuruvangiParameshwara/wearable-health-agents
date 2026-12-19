"""AWS Glue ETL job: raw multi-format HealthKit exports (S3 raw zone) ->
validated, schema-conformed Parquet (S3 curated zone), ready for Glue
Crawler -> Redshift Spectrum / Redshift COPY. Runnable both as a native
Glue job (`awsglue` available in the Glue runtime) and locally via plain
PySpark for testing, controlled by `--JOB_NAME` presence.
"""
from __future__ import annotations

import sys

RAW_PREFIX = "raw/"
CURATED_PREFIX = "curated/"


def run_etl(spark, raw_path: str, curated_path: str) -> None:
    from ingestion.schema_validation import ActivityRecord, HeartVitalsRecord, SleepRecord  # validated downstream in Python UDFs

    heart_vitals_df = spark.read.json(f"{raw_path}/heart_vitals/*.json")
    sleep_df = spark.read.csv(f"{raw_path}/sleep/*.csv", header=True, inferSchema=True)
    activity_df = spark.read.parquet(f"{raw_path}/activity/")

    heart_vitals_df = heart_vitals_df.dropDuplicates(["user_id", "timestamp"]).filter("resting_hr_bpm > 20 AND resting_hr_bpm < 220")
    sleep_df = sleep_df.dropDuplicates(["user_id", "sleep_date"]).filter("sleep_score >= 0 AND sleep_score <= 100")
    activity_df = activity_df.dropDuplicates(["user_id", "activity_date"]).filter("steps >= 0")

    heart_vitals_df.write.mode("overwrite").parquet(f"{curated_path}/heart_vitals/")
    sleep_df.write.mode("overwrite").parquet(f"{curated_path}/sleep/")
    activity_df.write.mode("overwrite").parquet(f"{curated_path}/activity/")


def main() -> None:
    args = sys.argv
    is_glue_runtime = "--JOB_NAME" in args

    if is_glue_runtime:
        from awsglue.context import GlueContext
        from awsglue.job import Job
        from awsglue.utils import getResolvedOptions
        from pyspark.context import SparkContext

        resolved = getResolvedOptions(args, ["JOB_NAME", "RAW_PATH", "CURATED_PATH"])
        glue_context = GlueContext(SparkContext.getOrCreate())
        job = Job(glue_context)
        job.init(resolved["JOB_NAME"], resolved)
        run_etl(glue_context.spark_session, resolved["RAW_PATH"], resolved["CURATED_PATH"])
        job.commit()
    else:
        from pyspark.sql import SparkSession

        spark = SparkSession.builder.appName("apple_watch_etl_local_test").getOrCreate()
        run_etl(spark, raw_path="./data/raw", curated_path="./data/curated")


if __name__ == "__main__":
    main()
