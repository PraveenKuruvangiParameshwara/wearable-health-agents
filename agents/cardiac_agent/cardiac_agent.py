"""Cardiac & Heart Health agent — the Apple Watch signature feature
area (ECG, irregular-rhythm notification, HRV, hypertension
notifications). Demonstrates agentic multi-step reasoning: check device
capability -> check notification history -> run anomaly detection ->
retrieve clinical guidance -> decide an escalation tier.
"""
from __future__ import annotations

import pandas as pd

from config.settings import DEVICE_FEATURES
from models.ml.health_models import CardiacAnomalyDetector
from models.user_representation.user_state_model import UserState
from rag.retrieval.health_rag import HealthRAGEngine

ESCALATION_TIERS = ["none", "monitor", "clinical_follow_up", "urgent"]


class CardiacAgent:
    def __init__(self):
        self.rag = HealthRAGEngine()

    def respond(self, user_state: UserState, heart_vitals: pd.DataFrame, ecg: pd.DataFrame) -> dict:
        device_caps = DEVICE_FEATURES.get(user_state.identity.device_model, {})
        recent_vitals = heart_vitals.sort_values("timestamp").tail(14)
        irregular_count = int(recent_vitals["irregular_rhythm_notification"].sum()) if len(recent_vitals) else 0
        high_alerts = int(recent_vitals["high_hr_alert"].sum()) if len(recent_vitals) else 0

        afib_classifications = 0
        if device_caps.get("ecg") and len(ecg):
            afib_classifications = int((ecg.sort_values("timestamp").tail(10)["classification"] == "Atrial Fibrillation").sum())

        anomaly_result = {"is_anomaly": False, "anomaly_score": 0.0}
        feature_cols = ["resting_hr_bpm", "hrv_sdnn_ms", "walking_hr_avg_bpm"]
        if len(recent_vitals) >= 10:
            detector = CardiacAnomalyDetector().fit(recent_vitals[feature_cols].iloc[:-1])
            scored = detector.score(recent_vitals[feature_cols].iloc[[-1]])
            anomaly_result = scored.iloc[0].to_dict()

        tier = self._escalation_tier(irregular_count, afib_classifications, anomaly_result["is_anomaly"], "arrhythmia_history" in user_state.identity.conditions)
        guidance = self.rag.retrieve("irregular rhythm AFib ECG escalation", top_k=2)

        return {
            "agent": "cardiac_agent",
            "device_supports_ecg": device_caps.get("ecg", False),
            "device_supports_hypertension_alerts": device_caps.get("hypertension_notifications", False),
            "irregular_rhythm_notifications_14d": irregular_count,
            "high_hr_alerts_14d": high_alerts,
            "afib_classifications_recent": afib_classifications,
            "ml_anomaly_detected": bool(anomaly_result["is_anomaly"]),
            "anomaly_score": float(anomaly_result["anomaly_score"]),
            "escalation_tier": tier,
            "guidance": guidance,
            "recommendation": self._recommendation_for_tier(tier),
        }

    @staticmethod
    def _escalation_tier(irregular_count: int, afib_count: int, ml_anomaly: bool, has_history: bool) -> str:
        if afib_count >= 2 or (afib_count >= 1 and has_history):
            return "urgent"
        if irregular_count >= 2 or (ml_anomaly and has_history):
            return "clinical_follow_up"
        if irregular_count == 1 or ml_anomaly:
            return "monitor"
        return "none"

    @staticmethod
    def _recommendation_for_tier(tier: str) -> str:
        return {
            "urgent": "Multiple AFib classifications detected — contact a healthcare provider promptly; consider Emergency SOS if symptomatic.",
            "clinical_follow_up": "Recurring irregular-rhythm signals — schedule a clinical follow-up and keep logging ECG readings.",
            "monitor": "An isolated irregular signal was detected — keep monitoring, no immediate action required.",
            "none": "No cardiac anomalies detected in the recent window.",
        }[tier]
