"""Pydantic schemas for every Apple Watch data domain.

These are the contract every loader in `ingestion/loaders.py` normalizes
raw, heterogeneous input (CSV / JSON / Apple Health XML export / SQL rows)
into, regardless of source format or device tier (SE 3 / Series 12 / Ultra 4).
"""
from __future__ import annotations

from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class Sex(str, Enum):
    FEMALE = "female"
    MALE = "male"
    OTHER = "other"


class DeviceModel(str, Enum):
    SE_3 = "Apple Watch SE 3"
    SERIES_12 = "Apple Watch Series 12"
    ULTRA_4 = "Apple Watch Ultra 4"


class ECGClassification(str, Enum):
    SINUS_RHYTHM = "Sinus Rhythm"
    AFIB = "Atrial Fibrillation"
    INCONCLUSIVE = "Inconclusive"
    LOW_HIGH_HR = "Low or High Heart Rate"
    NOT_AVAILABLE = "Not Available"


class SafetyEventType(str, Enum):
    FALL_DETECTED = "fall_detected"
    CRASH_DETECTED = "crash_detected"
    SOS_TRIGGERED = "sos_triggered"
    CHECK_IN_MISSED = "check_in_missed"


class UserProfile(BaseModel):
    user_id: str
    name: str
    age: int = Field(ge=0, le=120)
    sex: Sex
    height_cm: float
    weight_kg: float
    device_model: DeviceModel
    primary_goal: str
    conditions: list[str] = Field(default_factory=list)
    chronological_age_years: float | None = None


class HeartVitalsRecord(BaseModel):
    user_id: str
    timestamp: datetime
    resting_hr_bpm: float = Field(ge=20, le=220)
    hrv_sdnn_ms: float = Field(ge=0)
    walking_hr_avg_bpm: float | None = None
    high_hr_alert: bool = False
    low_hr_alert: bool = False
    irregular_rhythm_notification: bool = False


class ECGRecord(BaseModel):
    user_id: str
    timestamp: datetime
    classification: ECGClassification
    device_supports_ecg: bool = True


class BloodOxygenRecord(BaseModel):
    user_id: str
    timestamp: datetime
    spo2_pct: float = Field(ge=50, le=100)
    device_supports_spo2: bool = True


class HypertensionNotification(BaseModel):
    user_id: str
    timestamp: datetime
    triggered: bool = False
    device_supports_feature: bool = True


class SleepRecord(BaseModel):
    user_id: str
    sleep_date: date
    deep_minutes: float = Field(ge=0)
    core_minutes: float = Field(ge=0)
    rem_minutes: float = Field(ge=0)
    awake_minutes: float = Field(ge=0)
    sleep_score: float = Field(ge=0, le=100)
    sleep_apnea_notification: bool = False
    readiness_score: float = Field(ge=0, le=10)

    @property
    def total_minutes(self) -> float:
        return self.deep_minutes + self.core_minutes + self.rem_minutes + self.awake_minutes


class CycleInsight(BaseModel):
    user_id: str
    log_date: date
    phase: str
    wrist_temp_deviation_c: float


class ActivityRecord(BaseModel):
    user_id: str
    activity_date: date
    steps: int = Field(ge=0)
    active_energy_kcal: float = Field(ge=0)
    exercise_minutes: float = Field(ge=0)
    stand_hours: int = Field(ge=0, le=24)
    move_ring_pct: float = Field(ge=0)
    exercise_ring_pct: float = Field(ge=0)
    stand_ring_pct: float = Field(ge=0)


class WorkoutRecord(BaseModel):
    user_id: str
    workout_id: str
    workout_type: str
    start_time: datetime
    duration_min: float = Field(ge=0)
    avg_hr_bpm: float | None = None
    calories_kcal: float = Field(ge=0)


class MobilityRecord(BaseModel):
    user_id: str
    measured_date: date
    walking_speed_m_s: float = Field(ge=0)
    step_length_cm: float = Field(ge=0)
    double_support_pct: float = Field(ge=0, le=100)
    walking_asymmetry_pct: float = Field(ge=0, le=100)
    vo2_max: float | None = Field(default=None, ge=0)


class SafetyEvent(BaseModel):
    user_id: str
    timestamp: datetime
    event_type: SafetyEventType
    resolved: bool = False
    notes: str | None = None


class NoiseExposureRecord(BaseModel):
    user_id: str
    timestamp: datetime
    db_level: float = Field(ge=0, le=140)
    alert_triggered: bool = False


class MindfulnessRecord(BaseModel):
    user_id: str
    session_date: date
    minutes: float = Field(ge=0)


class JournalEntry(BaseModel):
    user_id: str
    timestamp: datetime
    text: str


class HealthAgeRecord(BaseModel):
    user_id: str
    as_of_date: date
    health_age_years: float
    chronological_age_years: float

    @field_validator("health_age_years")
    @classmethod
    def _reasonable(cls, v: float) -> float:
        if not (0 <= v <= 130):
            raise ValueError("health_age_years out of plausible range")
        return v
