from __future__ import annotations

import pandas as pd

from models.user_representation.user_state_model import UserState


class ActivityAgent:
    """Green/Amber/Red training-load guidance from readiness + ring-close
    history + VO2 max trend — a lighter deterministic agent (no RAG call)
    to show that not every agent needs an LLM/retrieval step.
    """

    def respond(self, user_state: UserState, activity_df: pd.DataFrame, mobility_df: pd.DataFrame | None = None) -> dict:
        recent = activity_df.sort_values("activity_date").tail(7)
        rings_closed_rate = float(((recent["move_ring_pct"] >= 100) & (recent["exercise_ring_pct"] >= 100) & (recent["stand_ring_pct"] >= 100)).mean()) if len(recent) else 0.0
        readiness = user_state.physiological.readiness_ema

        zone = "green" if readiness >= 6.5 else "amber" if readiness >= 4 else "red"
        vo2_trend = None
        if mobility_df is not None and len(mobility_df) >= 4 and mobility_df["vo2_max"].notna().any():
            sorted_vo2 = mobility_df.sort_values("measured_date")["vo2_max"].dropna()
            vo2_trend = float(sorted_vo2.tail(4).mean() - sorted_vo2.head(4).mean())

        recommendation = {
            "green": "Readiness is high — good day for a harder workout or interval session.",
            "amber": "Readiness is moderate — stick to a steady moderate-intensity session today.",
            "red": "Readiness is low — prioritize active recovery (walk, light mobility work) today.",
        }[zone]

        return {
            "agent": "activity_agent",
            "zone": zone,
            "readiness_ema": readiness,
            "avg_steps_7d": user_state.behavioral.avg_steps_7d,
            "rings_closed_rate_7d": rings_closed_rate,
            "vo2_max_trend": vo2_trend,
            "recommendation": recommendation,
        }
