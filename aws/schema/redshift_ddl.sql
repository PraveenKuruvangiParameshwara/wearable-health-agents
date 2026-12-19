-- Redshift DDL: curated analytical warehouse schema for Apple Watch
-- health data, mirroring the Parquet tables produced by
-- ingestion/sample_data_generator.py (or a real HealthKit export pipeline
-- landing in S3 and crawled by Glue into this schema).

CREATE SCHEMA IF NOT EXISTS apple_watch;

CREATE TABLE IF NOT EXISTS apple_watch.user_profiles (
    user_id            VARCHAR(32)  PRIMARY KEY,
    name                VARCHAR(128),
    age                 SMALLINT,
    sex                 VARCHAR(16),
    height_cm           FLOAT,
    weight_kg           FLOAT,
    device_model        VARCHAR(64),
    primary_goal        VARCHAR(64),
    conditions          VARCHAR(256),
    chronological_age_years FLOAT
) DISTSTYLE ALL;

CREATE TABLE IF NOT EXISTS apple_watch.heart_vitals (
    user_id                      VARCHAR(32),
    event_timestamp              TIMESTAMP,
    resting_hr_bpm               FLOAT,
    hrv_sdnn_ms                  FLOAT,
    walking_hr_avg_bpm           FLOAT,
    high_hr_alert                BOOLEAN,
    low_hr_alert                 BOOLEAN,
    irregular_rhythm_notification BOOLEAN
) DISTKEY(user_id) SORTKEY(event_timestamp);

CREATE TABLE IF NOT EXISTS apple_watch.ecg_records (
    user_id            VARCHAR(32),
    event_timestamp    TIMESTAMP,
    classification      VARCHAR(32),
    device_supports_ecg BOOLEAN
) DISTKEY(user_id) SORTKEY(event_timestamp);

CREATE TABLE IF NOT EXISTS apple_watch.blood_oxygen (
    user_id              VARCHAR(32),
    event_timestamp      TIMESTAMP,
    spo2_pct              FLOAT,
    device_supports_spo2  BOOLEAN
) DISTKEY(user_id) SORTKEY(event_timestamp);

CREATE TABLE IF NOT EXISTS apple_watch.sleep_records (
    user_id                  VARCHAR(32),
    sleep_date                DATE,
    deep_minutes               FLOAT,
    core_minutes                FLOAT,
    rem_minutes                 FLOAT,
    awake_minutes                FLOAT,
    sleep_score                   FLOAT,
    sleep_apnea_notification      BOOLEAN,
    readiness_score                FLOAT
) DISTKEY(user_id) SORTKEY(sleep_date);

CREATE TABLE IF NOT EXISTS apple_watch.activity_records (
    user_id              VARCHAR(32),
    activity_date         DATE,
    steps                   INT,
    active_energy_kcal      FLOAT,
    exercise_minutes         FLOAT,
    stand_hours               SMALLINT,
    move_ring_pct              FLOAT,
    exercise_ring_pct          FLOAT,
    stand_ring_pct             FLOAT
) DISTKEY(user_id) SORTKEY(activity_date);

CREATE TABLE IF NOT EXISTS apple_watch.workout_records (
    user_id          VARCHAR(32),
    workout_id        VARCHAR(128) PRIMARY KEY,
    workout_type       VARCHAR(64),
    start_time          TIMESTAMP,
    duration_min         FLOAT,
    avg_hr_bpm             FLOAT,
    calories_kcal           FLOAT
) DISTKEY(user_id) SORTKEY(start_time);

CREATE TABLE IF NOT EXISTS apple_watch.mobility_records (
    user_id                   VARCHAR(32),
    measured_date              DATE,
    walking_speed_m_s           FLOAT,
    step_length_cm                FLOAT,
    double_support_pct             FLOAT,
    walking_asymmetry_pct           FLOAT,
    vo2_max                           FLOAT
) DISTKEY(user_id) SORTKEY(measured_date);

CREATE TABLE IF NOT EXISTS apple_watch.safety_events (
    user_id      VARCHAR(32),
    event_timestamp TIMESTAMP,
    event_type       VARCHAR(32),
    resolved           BOOLEAN,
    notes                VARCHAR(512)
) DISTKEY(user_id) SORTKEY(event_timestamp);

CREATE TABLE IF NOT EXISTS apple_watch.health_age (
    user_id                    VARCHAR(32),
    as_of_date                  DATE,
    health_age_years             FLOAT,
    chronological_age_years       FLOAT
) DISTKEY(user_id) SORTKEY(as_of_date);

-- Materialized view: one row per user with the latest snapshot across
-- domains, the table the Streamlit dashboard and RAG context-builder
-- read from for O(1) "current state" lookups instead of re-aggregating.
CREATE MATERIALIZED VIEW apple_watch.user_state_view AS
SELECT
    p.user_id,
    p.device_model,
    p.primary_goal,
    s.sleep_score,
    s.readiness_score,
    h.resting_hr_bpm,
    h.hrv_sdnn_ms,
    a.steps,
    ha.health_age_years
FROM apple_watch.user_profiles p
LEFT JOIN apple_watch.sleep_records s ON p.user_id = s.user_id
LEFT JOIN apple_watch.heart_vitals h ON p.user_id = h.user_id
LEFT JOIN apple_watch.activity_records a ON p.user_id = a.user_id
LEFT JOIN apple_watch.health_age ha ON p.user_id = ha.user_id;
