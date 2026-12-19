"""Tool-use primitives shared by every agent: thin wrappers around the
ML/forecasting/RAG/knowledge-graph modules, exposed as plain functions
(LangChain `@tool`-decorated when langchain is installed) so an
LLM-driven agent can call them during a ReAct-style multi-step loop.
"""
from __future__ import annotations

import pandas as pd

from knowledge_graph.graph_builder import HealthKnowledgeGraph
from models.forecasting.forecaster import ensemble_forecast
from models.ml.health_models import CardiacAnomalyDetector
from rag.retrieval.health_rag import HealthRAGEngine

try:
    from langchain_core.tools import tool
except Exception:  # pragma: no cover - optional dependency
    def tool(func):  # type: ignore
        func.is_tool = True
        return func


@tool
def forecast_metric_tool(series_values: list[float], series_dates: list[str], horizon: int = 7) -> dict:
    """Forecasts the next `horizon` values of a daily health metric time series."""
    series = pd.Series(series_values, index=pd.to_datetime(series_dates))
    return ensemble_forecast(series, horizon=horizon)


@tool
def cardiac_anomaly_tool(feature_rows: list[list[float]], feature_names: list[str]) -> dict:
    """Flags physiologically anomalous HR/HRV rows using an IsolationForest
    trained on the same user's recent history."""
    df = pd.DataFrame(feature_rows, columns=feature_names)
    if len(df) < 10:
        return {"error": "insufficient history for anomaly detection (need >= 10 rows)"}
    detector = CardiacAnomalyDetector().fit(df.iloc[:-1])
    result = detector.score(df.iloc[[-1]])
    return result.iloc[0].to_dict()


@tool
def retrieve_health_knowledge_tool(query: str, top_k: int = 3) -> list[dict]:
    """Retrieves the most relevant Apple Watch health-guidance passages for a query."""
    engine = HealthRAGEngine()
    return engine.retrieve(query, top_k=top_k)


@tool
def knowledge_graph_impact_tool(node: str, max_depth: int = 2) -> list[str]:
    """Returns every entity within `max_depth` hops of `node` in the health knowledge graph."""
    kg = HealthKnowledgeGraph().add_device_models()
    return kg.impact_analysis(node, max_depth=max_depth)


ALL_TOOLS = [forecast_metric_tool, cardiac_anomaly_tool, retrieve_health_knowledge_tool, knowledge_graph_impact_tool]
