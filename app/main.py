"""FastAPI backend: the "supporting APIs for web-based and production
applications" surface over the same services the Streamlit dashboard and
CLI bot call — one source of truth, three front doors.
"""
from __future__ import annotations

import pandas as pd
from fastapi import FastAPI, HTTPException

from agents.orchestrator.health_coach_graph import HealthCoachRouter
from app.schemas.health_schemas import (
    ChatRequest, ChatResponse, ForecastRequest, ForecastResponse,
    RAGQueryRequest, RAGQueryResponse, ReadinessResponse,
)
from ingestion.data_access import get_user_profile, get_user_tables, list_user_ids
from models.forecasting.forecaster import ensemble_forecast
from models.ml.health_models import ReadinessScoringModel
from models.user_representation.user_state_model import build_user_state
from rag.retrieval.health_rag import HealthRAGEngine

app = FastAPI(title="Apple Watch Health Intelligence Platform")
router = HealthCoachRouter()
rag_engine = HealthRAGEngine()


@app.get("/")
def health_check():
    return {"status": "ok", "service": "apple-watch-health-platform"}


@app.get("/api/v1/users")
def get_users():
    return {"users": list_user_ids()}


@app.get("/api/v1/users/{user_id}/readiness", response_model=ReadinessResponse)
def get_readiness(user_id: str):
    tables = get_user_tables(user_id)
    sleep, hv, activity = tables["sleep_records"], tables["heart_vitals"], tables["activity_records"]
    if sleep.empty or hv.empty:
        raise HTTPException(404, "insufficient data for this user")

    scorer = ReadinessScoringModel()
    result = scorer.score(
        sleep_score=float(sleep.sort_values("sleep_date")["sleep_score"].iloc[-1]),
        hrv_today=float(hv.sort_values("timestamp")["hrv_sdnn_ms"].iloc[-1]),
        hrv_baseline=float(hv["hrv_sdnn_ms"].tail(30).mean()),
        rhr_today=float(hv.sort_values("timestamp")["resting_hr_bpm"].iloc[-1]),
        rhr_baseline=float(hv["resting_hr_bpm"].tail(30).mean()),
        exercise_minutes_yesterday=float(activity.sort_values("activity_date")["exercise_minutes"].iloc[-1]) if not activity.empty else 0.0,
    )
    return ReadinessResponse(user_id=user_id, **result)


@app.post("/api/v1/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest):
    tables = get_user_tables(req.user_id)
    source_map = {
        "sleep_score": ("sleep_records", "sleep_date"),
        "readiness_score": ("sleep_records", "sleep_date"),
        "resting_hr_bpm": ("heart_vitals", "timestamp"),
        "hrv_sdnn_ms": ("heart_vitals", "timestamp"),
        "steps": ("activity_records", "activity_date"),
    }
    if req.metric not in source_map:
        raise HTTPException(400, f"unsupported metric: {req.metric}")
    table_name, date_col = source_map[req.metric]
    df = tables[table_name].sort_values(date_col)
    if len(df) < 14:
        raise HTTPException(400, "not enough history to forecast")

    series = pd.Series(df[req.metric].values, index=pd.to_datetime(df[date_col]))
    result = ensemble_forecast(series, horizon=req.horizon)
    return ForecastResponse(user_id=req.user_id, metric=req.metric, best_method=result["best_method"], forecast=result["forecasts"][result["best_method"]], metrics=result["metrics"])


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    profile = get_user_profile(req.user_id)
    tables = get_user_tables(req.user_id)
    user_state = build_user_state(req.user_id, profile, tables["heart_vitals"], tables["sleep_records"], tables["activity_records"])

    route = router.route(req.message)
    kwargs = {
        "cardiac_agent": {"user_state": user_state, "heart_vitals": tables["heart_vitals"], "ecg": tables["ecg_records"]},
        "sleep_agent": {"user_state": user_state, "sleep_df": tables["sleep_records"]},
        "activity_agent": {"user_state": user_state, "activity_df": tables["activity_records"], "mobility_df": tables["mobility"]},
        "forecasting_agent": {"user_id": req.user_id, "metric_series": pd.Series(tables["sleep_records"].sort_values("sleep_date")["sleep_score"].values)},
    }
    result = router.dispatch(req.message, **kwargs)
    return ChatResponse(agent=result.get("agent", route), result=result)


@app.post("/api/v1/rag/query", response_model=RAGQueryResponse)
def rag_query(req: RAGQueryRequest):
    profile = get_user_profile(req.user_id)
    tables = get_user_tables(req.user_id)
    user_state = build_user_state(req.user_id, profile, tables["heart_vitals"], tables["sleep_records"], tables["activity_records"])
    result = rag_engine.answer(req.query, user_state.to_grounded_context(), top_k=req.top_k)
    return RAGQueryResponse(**result)
