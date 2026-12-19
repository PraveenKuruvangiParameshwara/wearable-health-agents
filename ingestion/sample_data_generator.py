"""Synthetic Apple Watch data generator.

Produces a multi-user, multi-domain dataset covering every feature area in
the brief: heart & vitals, ECG / Blood Oxygen / hypertension notifications
(gated by device tier), sleep + readiness + sleep apnea, cycle insights,
activity rings, workouts, mobility + VO2 max, safety events, noise
exposure, mindfulness, free-text journal entries, and Health Age.

Writes the primary tables as Parquet, plus one CSV, one JSON, and one
Apple Health-style XML export to exercise every `ingestion.loaders` path.
"""
from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import DEVICE_FEATURES, settings

random.seed(42)
np.random.seed(42)

DEVICE_MODELS = list(DEVICE_FEATURES.keys())
GOALS = ["cardio_fitness", "sleep_quality", "afib_monitoring", "weight_management", "marathon_training"]
WORKOUT_TYPES = ["Outdoor Run", "Cycling", "Strength Training", "Yoga", "Swimming", "HIIT", "Walking"]
CONDITIONS_POOL = ["hypertension", "prediabetes", "arrhythmia_history", None, None, None]

JOURNAL_TEMPLATES = [
    "Felt a bit lightheaded during my run this morning, HR spiked faster than usual.",
    "Great sleep last night, woke up refreshed and ready to train.",
    "Noticed my chest felt fluttery for a few seconds while sitting at my desk.",
    "Stressful day at work, could feel my heart racing during the afternoon meeting.",
    "Took it easy today, mild headache and slightly elevated resting heart rate.",
    "Awesome workout, new personal best pace on the 5k.",
    "Trouble falling asleep, kept waking up around 3am.",
    "Everything feels normal today, just a regular recovery day.",
    "Shortness of breath climbing the stairs, might need to check with my doctor.",
    "Mood has been low this week, also sleeping less than usual.",
]


def _n_users() -> int:
    return 10


def _date_range(n_days: int = 180) -> list[datetime]:
    start = datetime.now() - timedelta(days=n_days)
    return [start + timedelta(days=i) for i in range(n_days)]


def generate_user_profiles(n_users: int = _n_users()) -> pd.DataFrame:
    rows = []
    for i in range(1, n_users + 1):
        user_id = f"user_{i:03d}"
        age = random.randint(22, 68)
        rows.append(
            {
                "user_id": user_id,
                "name": f"Watch User {i}",
                "age": age,
                "sex": random.choice(["female", "male"]),
                "height_cm": round(random.uniform(155, 190), 1),
                "weight_kg": round(random.uniform(55, 95), 1),
                "device_model": random.choice(DEVICE_MODELS),
                "primary_goal": random.choice(GOALS),
                "conditions": [c for c in [random.choice(CONDITIONS_POOL)] if c],
                "chronological_age_years": float(age),
            }
        )
    return pd.DataFrame(rows)


def generate_heart_vitals(profiles: pd.DataFrame, dates: list[datetime]) -> pd.DataFrame:
    rows = []
    for _, u in profiles.iterrows():
        baseline_rhr = random.uniform(52, 68)
        baseline_hrv = random.uniform(30, 65)
        for d in dates:
            drift = np.sin(d.timetuple().tm_yday / 20) * 2
            rhr = max(38, baseline_rhr + drift + np.random.normal(0, 3))
            hrv = max(10, baseline_hrv - drift * 1.5 + np.random.normal(0, 5))
            high_alert = rhr > 100 and random.random() < 0.3
            low_alert = rhr < 42 and random.random() < 0.3
            irregular = "arrhythmia_history" in u["conditions"] and random.random() < 0.04
            rows.append(
                {
                    "user_id": u["user_id"],
                    "timestamp": d.replace(hour=7, minute=0),
                    "resting_hr_bpm": round(rhr, 1),
                    "hrv_sdnn_ms": round(hrv, 1),
                    "walking_hr_avg_bpm": round(rhr + random.uniform(20, 45), 1),
                    "high_hr_alert": bool(high_alert),
                    "low_hr_alert": bool(low_alert),
                    "irregular_rhythm_notification": bool(irregular),
                }
            )
    return pd.DataFrame(rows)


def generate_ecg_and_spo2(profiles: pd.DataFrame, dates: list[datetime]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ecg_rows, spo2_rows, htn_rows = [], [], []
    for _, u in profiles.iterrows():
        supports = DEVICE_FEATURES[u["device_model"]]
        for d in dates[::3]:
            if supports["ecg"]:
                has_history = "arrhythmia_history" in u["conditions"]
                classification = "Atrial Fibrillation" if (has_history and random.random() < 0.08) else "Sinus Rhythm"
                if random.random() < 0.03:
                    classification = "Inconclusive"
            else:
                classification = "Not Available"
            ecg_rows.append(
                {
                    "user_id": u["user_id"],
                    "timestamp": d,
                    "classification": classification,
                    "device_supports_ecg": supports["ecg"],
                }
            )
            spo2_rows.append(
                {
                    "user_id": u["user_id"],
                    "timestamp": d,
                    "spo2_pct": round(random.uniform(94, 99), 1) if supports["blood_oxygen"] else np.nan,
                    "device_supports_spo2": supports["blood_oxygen"],
                }
            )
            htn_triggered = supports["hypertension_notifications"] and "hypertension" in u["conditions"] and random.random() < 0.05
            htn_rows.append(
                {
                    "user_id": u["user_id"],
                    "timestamp": d,
                    "triggered": bool(htn_triggered),
                    "device_supports_feature": supports["hypertension_notifications"],
                }
            )
    return pd.DataFrame(ecg_rows), pd.DataFrame(spo2_rows), pd.DataFrame(htn_rows)


def generate_sleep_and_cycle(profiles: pd.DataFrame, dates: list[datetime]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sleep_rows, cycle_rows = [], []
    for _, u in profiles.iterrows():
        baseline_quality = random.uniform(55, 90)
        for d in dates:
            total = random.uniform(360, 480)
            deep = total * random.uniform(0.12, 0.22)
            rem = total * random.uniform(0.18, 0.28)
            awake = total * random.uniform(0.02, 0.08)
            core = total - deep - rem - awake
            quality_noise = np.random.normal(0, 8)
            sleep_score = float(np.clip(baseline_quality + quality_noise, 20, 100))
            readiness = float(np.clip(sleep_score / 10 + np.random.normal(0, 0.6), 0, 10))
            apnea_flag = random.random() < 0.015
            sleep_rows.append(
                {
                    "user_id": u["user_id"],
                    "sleep_date": d.date(),
                    "deep_minutes": round(deep, 1),
                    "core_minutes": round(core, 1),
                    "rem_minutes": round(rem, 1),
                    "awake_minutes": round(awake, 1),
                    "sleep_score": round(sleep_score, 1),
                    "sleep_apnea_notification": bool(apnea_flag),
                    "readiness_score": round(readiness, 1),
                }
            )
            if u["sex"] == "female" and random.random() < 0.9:
                cycle_day = d.timetuple().tm_yday % 28
                phase = (
                    "menstrual" if cycle_day < 5 else
                    "follicular" if cycle_day < 13 else
                    "ovulation" if cycle_day < 16 else
                    "luteal"
                )
                cycle_rows.append(
                    {
                        "user_id": u["user_id"],
                        "log_date": d.date(),
                        "phase": phase,
                        "wrist_temp_deviation_c": round(np.random.normal(0.3 if phase == "luteal" else -0.1, 0.15), 2),
                    }
                )
    return pd.DataFrame(sleep_rows), pd.DataFrame(cycle_rows)


def generate_activity_and_workouts(profiles: pd.DataFrame, dates: list[datetime]) -> tuple[pd.DataFrame, pd.DataFrame]:
    activity_rows, workout_rows = [], []
    for _, u in profiles.iterrows():
        activity_level = random.uniform(0.7, 1.3)
        # Some users are weekend warriors (more active Sat/Sun), others are
        # weekday-active (gym before/after work) — real weekly seasonality
        # that also gives Holt-Winters' seasonal_periods=7 something to fit.
        weekend_multiplier = random.uniform(1.1, 1.3) if random.random() < 0.6 else random.uniform(0.75, 0.9)
        for d in dates:
            is_weekend = d.weekday() >= 5
            day_multiplier = weekend_multiplier if is_weekend else 1.0
            steps = max(500, int(np.random.normal(7500 * activity_level * day_multiplier, 2200)))
            active_energy = steps * random.uniform(0.035, 0.05)
            exercise_min = max(0, np.random.normal(28 * activity_level * day_multiplier, 15))
            stand_hours = min(24, max(0, int(np.random.normal(10, 3))))
            activity_rows.append(
                {
                    "user_id": u["user_id"],
                    "activity_date": d.date(),
                    "steps": steps,
                    "active_energy_kcal": round(active_energy, 1),
                    "exercise_minutes": round(exercise_min, 1),
                    "stand_hours": stand_hours,
                    "move_ring_pct": round(min(150, active_energy / 5.0), 1),
                    "exercise_ring_pct": round(min(150, exercise_min / 30 * 100), 1),
                    "stand_ring_pct": round(min(150, stand_hours / 12 * 100), 1),
                }
            )
            if random.random() < 0.4:
                wt = random.choice(WORKOUT_TYPES)
                duration = random.uniform(15, 75)
                workout_rows.append(
                    {
                        "user_id": u["user_id"],
                        "workout_id": f"{u['user_id']}_{d.date()}_{wt.replace(' ', '')}",
                        "workout_type": wt,
                        "start_time": d.replace(hour=random.randint(6, 19)),
                        "duration_min": round(duration, 1),
                        "avg_hr_bpm": round(random.uniform(105, 165), 1),
                        "calories_kcal": round(duration * random.uniform(6, 12), 1),
                    }
                )
    return pd.DataFrame(activity_rows), pd.DataFrame(workout_rows)


def generate_mobility_safety_misc(profiles: pd.DataFrame, dates: list[datetime]) -> dict[str, pd.DataFrame]:
    mobility_rows, safety_rows, noise_rows, mindful_rows, journal_rows, health_age_rows = [], [], [], [], [], []
    for _, u in profiles.iterrows():
        baseline_vo2 = random.uniform(32, 52)
        for d in dates[::2]:
            mobility_rows.append(
                {
                    "user_id": u["user_id"],
                    "measured_date": d.date(),
                    "walking_speed_m_s": round(random.uniform(0.9, 1.5), 2),
                    "step_length_cm": round(random.uniform(60, 80), 1),
                    "double_support_pct": round(random.uniform(18, 30), 1),
                    "walking_asymmetry_pct": round(random.uniform(0, 8), 1),
                    "vo2_max": round(baseline_vo2 + np.random.normal(0, 1.5), 1),
                }
            )
        for d in dates:
            if random.random() < 0.01:
                safety_rows.append(
                    {
                        "user_id": u["user_id"],
                        "timestamp": d,
                        "event_type": random.choice(["fall_detected", "crash_detected", "sos_triggered", "check_in_missed"]),
                        "resolved": random.random() < 0.9,
                        "notes": None,
                    }
                )
            if random.random() < 0.15:
                noise_rows.append(
                    {
                        "user_id": u["user_id"],
                        "timestamp": d,
                        "db_level": round(random.uniform(55, 95), 1),
                        "alert_triggered": random.random() < 0.1,
                    }
                )
            if random.random() < 0.3:
                mindful_rows.append({"user_id": u["user_id"], "session_date": d.date(), "minutes": round(random.uniform(3, 20), 1)})
            if random.random() < 0.25:
                journal_rows.append({"user_id": u["user_id"], "timestamp": d, "text": random.choice(JOURNAL_TEMPLATES)})

        health_age_delta = np.random.normal(-2 if "fitness" in u["primary_goal"] or "marathon" in u["primary_goal"] else 1, 3)
        health_age_rows.append(
            {
                "user_id": u["user_id"],
                "as_of_date": dates[-1].date(),
                "health_age_years": round(max(16, u["age"] + health_age_delta), 1),
                "chronological_age_years": float(u["age"]),
            }
        )
    return {
        "mobility": pd.DataFrame(mobility_rows),
        "safety_events": pd.DataFrame(safety_rows),
        "noise_exposure": pd.DataFrame(noise_rows),
        "mindfulness": pd.DataFrame(mindful_rows),
        "journal_entries": pd.DataFrame(journal_rows),
        "health_age": pd.DataFrame(health_age_rows),
    }


def apply_cross_domain_realism(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Post-processing pass that links domains generated independently
    above, so the dataset carries real, discoverable signal instead of
    being internally independent noise: a poor night's sleep nudges up
    the next day's resting heart rate and nudges down HRV (the HRV/RHR
    "sleep debt" coupling used throughout `pipelines/evaluation/statistics.py`
    and the cardiac/sleep agents), and the previous day's exercise load
    has the expected acute (fatigue) vs. chronic (fitness) effect on HRV.
    """
    hv = tables["heart_vitals"].copy()
    sl = tables["sleep_records"].copy()
    ac = tables["activity_records"].copy()

    hv["day"] = pd.to_datetime(hv["timestamp"]).dt.date

    sleep_effect = sl[["user_id", "sleep_date", "sleep_score"]].copy()
    sleep_effect["day"] = pd.to_datetime(sleep_effect["sleep_date"]) + pd.Timedelta(days=1)
    sleep_effect["day"] = sleep_effect["day"].dt.date
    sleep_effect = sleep_effect.rename(columns={"sleep_score": "prev_sleep_score"})

    exercise_effect = ac[["user_id", "activity_date", "exercise_minutes"]].copy()
    exercise_effect["day"] = pd.to_datetime(exercise_effect["activity_date"]) + pd.Timedelta(days=1)
    exercise_effect["day"] = exercise_effect["day"].dt.date
    exercise_effect = exercise_effect.rename(columns={"exercise_minutes": "prev_exercise_minutes"})

    merged = hv.merge(sleep_effect[["user_id", "day", "prev_sleep_score"]], on=["user_id", "day"], how="left")
    merged = merged.merge(exercise_effect[["user_id", "day", "prev_exercise_minutes"]], on=["user_id", "day"], how="left")

    rng = np.random.default_rng(7)
    sleep_debt = (50 - merged["prev_sleep_score"].fillna(70)).clip(lower=0) / 10
    merged["resting_hr_bpm"] = merged["resting_hr_bpm"] + sleep_debt * rng.uniform(0.6, 1.1, len(merged))
    merged["hrv_sdnn_ms"] = (merged["hrv_sdnn_ms"] - sleep_debt * rng.uniform(0.8, 1.6, len(merged))).clip(lower=8)

    exercise_min = merged["prev_exercise_minutes"].fillna(25)
    acute_fatigue = (exercise_min > 60).astype(float) * rng.uniform(1.0, 2.5, len(merged))
    chronic_fitness = ((exercise_min.between(20, 60))).astype(float) * rng.uniform(0.3, 0.9, len(merged))
    merged["hrv_sdnn_ms"] = (merged["hrv_sdnn_ms"] - acute_fatigue + chronic_fitness).clip(lower=8)

    hv_out = merged.drop(columns=["day", "prev_sleep_score", "prev_exercise_minutes"])
    hv_out["resting_hr_bpm"] = hv_out["resting_hr_bpm"].round(1)
    hv_out["hrv_sdnn_ms"] = hv_out["hrv_sdnn_ms"].round(1)

    tables["heart_vitals"] = hv_out
    return tables


def generate_all(output_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    out = Path(output_dir or settings.sample_data_dir)
    out.mkdir(parents=True, exist_ok=True)

    dates = _date_range()
    profiles = generate_user_profiles()
    heart_vitals = generate_heart_vitals(profiles, dates)
    ecg, spo2, htn = generate_ecg_and_spo2(profiles, dates)
    sleep, cycle = generate_sleep_and_cycle(profiles, dates)
    activity, workouts = generate_activity_and_workouts(profiles, dates)
    misc = generate_mobility_safety_misc(profiles, dates)

    tables = {
        "user_profiles": profiles,
        "heart_vitals": heart_vitals,
        "ecg_records": ecg,
        "blood_oxygen": spo2,
        "hypertension_notifications": htn,
        "sleep_records": sleep,
        "cycle_insights": cycle,
        "activity_records": activity,
        "workout_records": workouts,
        **misc,
    }
    tables = apply_cross_domain_realism(tables)

    for name, df in tables.items():
        if df is None or df.empty:
            continue
        write_df = df.copy()
        if "conditions" in write_df.columns:
            write_df["conditions"] = write_df["conditions"].apply(lambda x: ",".join(x) if isinstance(x, list) else x)
        write_df.to_parquet(out / f"{name}.parquet", index=False)

    # Exercise the other three ingestion formats with representative slices.
    tables["activity_records"].head(200).to_csv(out / "activity_records_sample.csv", index=False)
    tables["journal_entries"].to_json(out / "journal_entries_sample.json", orient="records", date_format="iso")
    _write_apple_health_xml_sample(tables["heart_vitals"], tables["activity_records"], out / "export_sample.xml")

    return tables


def _write_apple_health_xml_sample(heart_vitals: pd.DataFrame, activity: pd.DataFrame, path: Path) -> None:
    root = ET.Element("HealthData")
    for _, row in heart_vitals.head(50).iterrows():
        ET.SubElement(
            root,
            "Record",
            type="HKQuantityTypeIdentifierHeartRate",
            sourceName=row["user_id"],
            startDate=row["timestamp"].isoformat(),
            value=str(row["resting_hr_bpm"]),
            unit="count/min",
        )
    for _, row in activity.head(50).iterrows():
        ET.SubElement(
            root,
            "Record",
            type="HKQuantityTypeIdentifierStepCount",
            sourceName=row["user_id"],
            startDate=datetime.combine(row["activity_date"], datetime.min.time()).isoformat(),
            value=str(row["steps"]),
            unit="count",
        )
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    generated = generate_all()
    for name, df in generated.items():
        print(f"{name}: {len(df)} rows")
