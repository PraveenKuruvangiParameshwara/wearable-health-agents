from __future__ import annotations

import pandas as pd

from models.ml.health_models import SleepScoreForecaster
from models.user_representation.user_state_model import UserState
from rag.retrieval.health_rag import HealthRAGEngine


class SleepAgent:
    """Multi-step reasoning: (1) summarize recent sleep architecture,
    (2) flag apnea notifications / low scores, (3) retrieve guidance,
    (4) forecast tomorrow's sleep score, (5) synthesize a recommendation.
    """

    def __init__(self):
        self.rag = HealthRAGEngine()

    def respond(self, user_state: UserState, sleep_df: pd.DataFrame, X_forecast: pd.DataFrame | None = None) -> dict:
        recent = sleep_df.sort_values("sleep_date").tail(7)
        avg_score = float(recent["sleep_score"].mean()) if len(recent) else None
        apnea_flags = int(recent["sleep_apnea_notification"].sum()) if len(recent) else 0
        deep_pct = float((recent["deep_minutes"] / recent[["deep_minutes", "core_minutes", "rem_minutes", "awake_minutes"]].sum(axis=1)).mean()) if len(recent) else None

        guidance = self.rag.retrieve("sleep score readiness apnea", top_k=2)

        forecast = None
        if X_forecast is not None and len(X_forecast) >= 20:
            model = SleepScoreForecaster()
            metrics = model.fit(X_forecast.drop(columns=[c for c in ("user_id", "day") if c in X_forecast.columns]), sleep_df["sleep_score"].iloc[: len(X_forecast)])
            forecast = {"next_day_prediction": float(model.predict(X_forecast.drop(columns=[c for c in ("user_id", "day") if c in X_forecast.columns]).tail(1))[0]), "model_mae": metrics["mae"]}

        risk_flag = apnea_flags > 0 or (avg_score is not None and avg_score < 55)
        recommendation = (
            "Sleep apnea notification(s) detected recently — consider a clinical sleep evaluation and keep training load light."
            if apnea_flags > 0
            else "7-day average sleep score is low — prioritize an earlier bedtime and reduce evening screen/caffeine exposure."
            if risk_flag
            else "Sleep metrics look healthy — maintain your current sleep schedule."
        )

        return {
            "agent": "sleep_agent",
            "avg_sleep_score_7d": avg_score,
            "deep_sleep_pct_7d": deep_pct,
            "sleep_apnea_notifications_7d": apnea_flags,
            "risk_flag": risk_flag,
            "guidance": guidance,
            "forecast": forecast,
            "recommendation": recommendation,
        }
