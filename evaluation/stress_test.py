"""Stress test: sweeps every user x every forecastable metric x every
agent message x RAG/cardiac, catching exceptions and timing each
operation. This is a single-process local app, so the "stress" here is
breadth + correctness under the full real data matrix and edge cases
(SE 3 users with no ECG/SpO2, users with little history, etc.), not
concurrent load — the thing actually worth stress-testing in a data
science platform like this one.
"""
from __future__ import annotations

import time
from typing import Callable

import pandas as pd

from agents.cardiac_agent.cardiac_agent import CardiacAgent
from agents.orchestrator.health_coach_graph import HealthCoachRouter
from ingestion.data_access import get_user_profile, get_user_tables, list_user_ids
from models.forecasting.forecaster import ensemble_forecast
from models.user_representation.user_state_model import build_user_state
from rag.retrieval.health_rag import HealthRAGEngine

FORECAST_METRICS = {
    "sleep_score": ("sleep_records", "sleep_date"),
    "readiness_score": ("sleep_records", "sleep_date"),
    "resting_hr_bpm": ("heart_vitals", "timestamp"),
    "hrv_sdnn_ms": ("heart_vitals", "timestamp"),
    "steps": ("activity_records", "activity_date"),
}

AGENT_MESSAGES = [
    "Should I train hard today or take it easy?",
    "How's my heart rhythm looking?",
    "Did I sleep well last night?",
    "Forecast my sleep score for next week",
]


def _timed(results: list[dict], operation: str, fn: Callable[[], None]) -> None:
    start = time.perf_counter()
    try:
        fn()
        ok, error = True, None
    except Exception as exc:  # noqa: BLE001 - intentionally broad: this *is* the stress test
        ok, error = False, f"{type(exc).__name__}: {exc}"
    results.append({"operation": operation, "ok": ok, "latency_ms": round((time.perf_counter() - start) * 1000, 1), "error": error})


def run_stress_test(user_ids: list[str] | None = None, router: HealthCoachRouter | None = None, rag_engine: HealthRAGEngine | None = None) -> dict:
    user_ids = user_ids or list_user_ids()
    router = router or HealthCoachRouter()
    rag_engine = rag_engine or HealthRAGEngine()
    cardiac_agent = CardiacAgent()

    results: list[dict] = []

    for uid in user_ids:
        profile = get_user_profile(uid)
        tables = get_user_tables(uid)
        user_state = build_user_state(uid, profile, tables["heart_vitals"], tables["sleep_records"], tables["activity_records"])

        for metric, (table_name, date_col) in FORECAST_METRICS.items():
            def _forecast(metric=metric, table_name=table_name, date_col=date_col, tables=tables):
                df = tables[table_name].sort_values(date_col)
                series = pd.Series(df[metric].values, index=pd.to_datetime(df[date_col]))
                ensemble_forecast(series, horizon=7)

            _timed(results, f"forecast::{metric}::{uid}", _forecast)

        _timed(
            results, f"cardiac_agent::{uid}",
            lambda tables=tables, user_state=user_state: cardiac_agent.respond(user_state, tables["heart_vitals"], tables["ecg_records"]),
        )

        for msg in AGENT_MESSAGES:
            def _agent(msg=msg, uid=uid, tables=tables, user_state=user_state):
                kwargs = {
                    "cardiac_agent": {"user_state": user_state, "heart_vitals": tables["heart_vitals"], "ecg": tables["ecg_records"]},
                    "sleep_agent": {"user_state": user_state, "sleep_df": tables["sleep_records"]},
                    "activity_agent": {"user_state": user_state, "activity_df": tables["activity_records"], "mobility_df": tables["mobility"]},
                    "forecasting_agent": {"user_id": uid, "metric_series": pd.Series(tables["sleep_records"].sort_values("sleep_date")["sleep_score"].values)},
                }
                router.dispatch(msg, **kwargs)

            _timed(results, f"agent::{msg[:24]}::{uid}", _agent)

        _timed(
            results, f"rag_query::{uid}",
            lambda user_state=user_state: rag_engine.answer("Why might my HRV be dropping?", user_state.to_grounded_context()),
        )

    df = pd.DataFrame(results)
    summary = {
        "total_ops": len(df),
        "success_rate": round(float(df["ok"].mean()), 4) if len(df) else 0.0,
        "p50_latency_ms": round(float(df["latency_ms"].quantile(0.5)), 1) if len(df) else 0.0,
        "p95_latency_ms": round(float(df["latency_ms"].quantile(0.95)), 1) if len(df) else 0.0,
        "max_latency_ms": round(float(df["latency_ms"].max()), 1) if len(df) else 0.0,
        "n_failures": int((~df["ok"]).sum()) if len(df) else 0,
    }
    return {"results": df, "summary": summary}
