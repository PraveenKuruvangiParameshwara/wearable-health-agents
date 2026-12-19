"""Four-layer longitudinal user state: the single object every agent,
RAG prompt, and dashboard panel reads from so recommendations stay
grounded in the user's actual data instead of LLM-hallucinated facts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class PhysiologicalState:
    sleep_debt_7d_min: float
    hrv_baseline_30d: float
    hrv_trend_pct: float
    readiness_ema: float
    resting_hr_baseline_30d: float


@dataclass
class BehavioralState:
    avg_steps_7d: float
    workout_frequency_7d: int
    sleep_consistency_std_min: float
    exercise_ring_close_rate_30d: float


@dataclass
class GoalPreferenceState:
    primary_goal: str
    must_not_show: list[str] = field(default_factory=list)
    preferred_insight_style: str = "concise"


@dataclass
class IdentityState:
    age: int
    sex: str
    device_model: str
    conditions: list[str] = field(default_factory=list)


@dataclass
class UserState:
    user_id: str
    physiological: PhysiologicalState
    behavioral: BehavioralState
    goal: GoalPreferenceState
    identity: IdentityState

    def to_grounded_context(self) -> str:
        """Renders the state as a compact fact sheet to inject into an LLM
        prompt, preventing the model from inventing vitals it doesn't have.
        """
        p, b = self.physiological, self.behavioral
        return (
            f"User {self.user_id} ({self.identity.age}y, {self.identity.sex}, {self.identity.device_model}). "
            f"Goal: {self.goal.primary_goal}. Conditions: {', '.join(self.identity.conditions) or 'none reported'}. "
            f"7d sleep debt: {p.sleep_debt_7d_min:.0f} min. HRV baseline(30d): {p.hrv_baseline_30d:.1f} ms "
            f"(trend {p.hrv_trend_pct:+.1f}%). RHR baseline(30d): {p.resting_hr_baseline_30d:.1f} bpm. "
            f"Readiness (EMA): {p.readiness_ema:.1f}/10. Avg steps(7d): {b.avg_steps_7d:.0f}. "
            f"Workouts(7d): {b.workout_frequency_7d}. Exercise-ring close rate(30d): {b.exercise_ring_close_rate_30d:.0%}."
        )


def build_user_state(
    user_id: str,
    profile_row: pd.Series,
    heart_vitals: pd.DataFrame,
    sleep: pd.DataFrame,
    activity: pd.DataFrame,
) -> UserState:
    hv = heart_vitals[heart_vitals["user_id"] == user_id].sort_values("timestamp")
    sl = sleep[sleep["user_id"] == user_id].sort_values("sleep_date")
    ac = activity[activity["user_id"] == user_id].sort_values("activity_date")

    hrv_30 = hv["hrv_sdnn_ms"].tail(30)
    hrv_7 = hv["hrv_sdnn_ms"].tail(7)
    hrv_trend_pct = float((hrv_7.mean() - hrv_30.mean()) / max(hrv_30.mean(), 1e-6) * 100) if len(hrv_30) else 0.0

    sleep_target_min = 480
    sleep_debt = float((sleep_target_min - sl["core_minutes"].tail(7).add(sl["deep_minutes"].tail(7)).add(sl["rem_minutes"].tail(7))).clip(lower=0).sum()) if len(sl) else 0.0

    physiological = PhysiologicalState(
        sleep_debt_7d_min=sleep_debt,
        hrv_baseline_30d=float(hrv_30.mean()) if len(hrv_30) else 0.0,
        hrv_trend_pct=hrv_trend_pct,
        readiness_ema=float(sl["readiness_score"].ewm(span=14).mean().iloc[-1]) if len(sl) else 5.0,
        resting_hr_baseline_30d=float(hv["resting_hr_bpm"].tail(30).mean()) if len(hv) else 60.0,
    )
    behavioral = BehavioralState(
        avg_steps_7d=float(ac["steps"].tail(7).mean()) if len(ac) else 0.0,
        workout_frequency_7d=int((ac["exercise_minutes"].tail(7) > 20).sum()) if len(ac) else 0,
        sleep_consistency_std_min=float(sl["sleep_score"].tail(14).std()) if len(sl) else 0.0,
        exercise_ring_close_rate_30d=float((ac["exercise_ring_pct"].tail(30) >= 100).mean()) if len(ac) else 0.0,
    )
    goal = GoalPreferenceState(primary_goal=profile_row.get("primary_goal", "general_wellness"))
    conditions = profile_row.get("conditions", [])
    conditions = conditions.split(",") if isinstance(conditions, str) and conditions else (conditions if isinstance(conditions, list) else [])
    identity = IdentityState(
        age=int(profile_row.get("age", 0)),
        sex=profile_row.get("sex", "unknown"),
        device_model=profile_row.get("device_model", "Apple Watch Series 12"),
        conditions=conditions,
    )
    return UserState(user_id=user_id, physiological=physiological, behavioral=behavioral, goal=goal, identity=identity)
