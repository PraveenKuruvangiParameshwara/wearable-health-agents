"""Tool-calling coach: a Claude-driven loop over read-only tools on the user's own data.

After the specialist agents have run, this loop lets the model look up numbers
itself (metric history, forecasts, anomaly scan, guidance passages) before
writing a short, grounded answer. Tools are closures over the user's tables, so
the model passes small enum/int arguments, never raw data.

Safety: tools are read-only; the loop is capped; refusals, truncation and tool
failures degrade to "no coach answer" (the specialist output still stands); the
orchestrator's output review runs over the final text.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable

import numpy as np
import pandas as pd

from agents.llm_router import make_client
from config.settings import settings
from models.forecasting.forecaster import ensemble_forecast
from models.ml.health_models import CardiacAnomalyDetector
from rag.retrieval.health_rag import HealthRAGEngine

log = logging.getLogger(__name__)

MAX_STEPS = 6
# metric -> (frame key, date column)
METRIC_SOURCES = {
    "sleep_score": ("sleep_df", "sleep_date"),
    "resting_hr_bpm": ("heart_vitals", "timestamp"),
    "hrv_sdnn_ms": ("heart_vitals", "timestamp"),
    "walking_hr_avg_bpm": ("heart_vitals", "timestamp"),
    "steps": ("activity_df", "activity_date"),
    "exercise_minutes": ("activity_df", "activity_date"),
}

TOOL_DEFS = [
    {
        "name": "get_metric_history",
        "description": "Recent daily values and summary stats (mean, min, max, trend per day) for one of the user's metrics.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"metric": {"type": "string", "enum": list(METRIC_SOURCES)}, "days": {"type": "integer", "description": "1-90"}},
            "required": ["metric", "days"],
            "additionalProperties": False,
        },
    },
    {
        "name": "forecast_metric",
        "description": "Forecast the next few daily values of a metric (best of Holt-Winters / GBM / seasonal-naive by walk-forward error).",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"metric": {"type": "string", "enum": list(METRIC_SOURCES)}, "horizon_days": {"type": "integer", "description": "1-14"}},
            "required": ["metric", "horizon_days"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_cardiac_anomaly",
        "description": "Scores the latest heart-rate / HRV reading against the user's own recent baseline (IsolationForest).",
        "strict": True,
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "search_guidance",
        "description": "Retrieves passages from the curated health knowledge base (HRV, sleep, AFib/ECG, VO2 max, hypertension, safety features).",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]

SYSTEM_PROMPT = (
    "You are a careful wearable-health coach. Answer in at most 5 sentences, grounded only in the user's data: "
    "call tools to look up numbers instead of guessing, and cite the figures you used. This is wellness "
    "information, not medical advice: never diagnose, never tell the user to start/stop/change medication, and "
    "suggest seeing a clinician when signals look concerning. If the data can't answer the question, say so."
)


class UserDataTools:
    """Read-only tool implementations bound to one user's data frames."""

    def __init__(self, frames: dict[str, pd.DataFrame], rag: HealthRAGEngine | None = None):
        self.frames = frames
        self.rag = rag
        self.registry: dict[str, Callable[..., Any]] = {
            "get_metric_history": self.get_metric_history,
            "forecast_metric": self.forecast_metric,
            "check_cardiac_anomaly": self.check_cardiac_anomaly,
            "search_guidance": self.search_guidance,
        }

    def _series(self, metric: str) -> pd.Series:
        if metric not in METRIC_SOURCES:
            raise ValueError(f"unknown metric {metric!r}; choose from {sorted(METRIC_SOURCES)}")
        key, date_col = METRIC_SOURCES[metric]
        df = self.frames.get(key)
        if df is None or df.empty or metric not in df:
            raise ValueError(f"no data available for {metric}")
        df = df.sort_values(date_col)
        return pd.Series(df[metric].values, index=pd.to_datetime(df[date_col]))

    def get_metric_history(self, metric: str, days: int) -> dict:
        days = max(1, min(int(days), 90))
        s = self._series(metric).tail(days)
        slope = float(np.polyfit(np.arange(len(s)), s.values.astype(float), 1)[0]) if len(s) > 2 else 0.0
        return {
            "metric": metric, "n": int(len(s)), "mean": round(float(s.mean()), 2), "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2), "trend_per_day": round(slope, 3),
            "values": [{"date": str(i.date()), "value": round(float(v), 2)} for i, v in s.tail(14).items()],
        }

    def forecast_metric(self, metric: str, horizon_days: int) -> dict:
        horizon = max(1, min(int(horizon_days), 14))
        s = self._series(metric)
        if len(s) < 14:
            raise ValueError("need at least 14 days of history to forecast")
        out = ensemble_forecast(s, horizon=horizon)
        best = out["best_method"]
        return {"metric": metric, "best_method": best, "forecast": [round(float(v), 2) for v in out["forecasts"][best]], "walk_forward_mae": out["metrics"].get(best, {}).get("mae")}

    def check_cardiac_anomaly(self) -> dict:
        hv = self.frames.get("heart_vitals")
        cols = ["resting_hr_bpm", "hrv_sdnn_ms", "walking_hr_avg_bpm"]
        if hv is None or len(hv) < 10:
            raise ValueError("need at least 10 heart-vitals rows")
        recent = hv.sort_values("timestamp").tail(14)[cols]
        det = CardiacAnomalyDetector().fit(recent.iloc[:-1])
        r = det.score(recent.iloc[[-1]]).iloc[0].to_dict()
        return {"is_anomaly": bool(r["is_anomaly"]), "anomaly_score": round(float(r["anomaly_score"]), 3)}

    def search_guidance(self, query: str) -> dict:
        rag = self.rag or HealthRAGEngine()
        return {"passages": [{"source": p.get("source"), "text": str(p.get("text", ""))[:600]} for p in rag.retrieve(query[:300], top_k=2)]}

    def run(self, name: str, args: dict) -> tuple[str, bool]:
        """Returns (json text, is_error). Never raises."""
        fn = self.registry.get(name)
        if fn is None:
            return json.dumps({"error": f"unknown tool {name}"}), True
        try:
            return json.dumps(fn(**(args or {}))), False
        except Exception as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True


class ToolCallingCoach:
    def __init__(self, client=None, model: str | None = None, max_steps: int = MAX_STEPS):
        self.client = client if client is not None else make_client()
        self.model = model or settings.coach_model
        self.max_steps = max_steps

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def answer(self, user_message: str, tools: UserDataTools, context: str = "") -> dict:
        """Returns {"text", "tool_trace", "steps"} or {"error", "tool_trace"}. Never raises."""
        trace: list[dict] = []
        if not self.enabled:
            return {"error": "LLM coach disabled (no API key)", "tool_trace": trace}
        system = SYSTEM_PROMPT + (f"\n\nContext about this user and what specialist agents found:\n{context}" if context else "")
        messages: list[dict] = [{"role": "user", "content": user_message}]
        try:
            for step in range(1, self.max_steps + 1):
                response = self.client.messages.create(
                    model=self.model, max_tokens=16000, system=system, tools=TOOL_DEFS, messages=messages,
                    output_config={"effort": "medium"},
                )
                if response.stop_reason == "end_turn":
                    text = "".join(b.text for b in response.content if b.type == "text").strip()
                    return {"text": text, "tool_trace": trace, "steps": step} if text else {"error": "empty answer", "tool_trace": trace}
                if response.stop_reason == "pause_turn":
                    messages.append({"role": "assistant", "content": response.content})
                    continue
                if response.stop_reason != "tool_use":  # refusal, max_tokens, ...
                    return {"error": f"model stopped: {response.stop_reason}", "tool_trace": trace}

                messages.append({"role": "assistant", "content": response.content})  # keeps thinking blocks intact
                results = []
                for block in (b for b in response.content if b.type == "tool_use"):
                    content, is_error = tools.run(block.name, dict(block.input))
                    trace.append({"tool": block.name, "input": dict(block.input), "error": is_error})
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": content, **({"is_error": True} if is_error else {})})
                messages.append({"role": "user", "content": results})  # all results in ONE message
            return {"error": f"no final answer within {self.max_steps} steps", "tool_trace": trace}
        except Exception as exc:
            log.warning("tool-calling coach failed: %s", exc)
            return {"error": f"{type(exc).__name__}: {exc}", "tool_trace": trace}
