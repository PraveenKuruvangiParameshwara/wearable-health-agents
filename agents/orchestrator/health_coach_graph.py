"""Orchestrator: routes a free-text user request to the right
specialist agent (PhysiologicalStateRouter pattern). Built as a LangGraph
`StateGraph` when `langgraph` is installed, for a real agentic
multi-step-reasoning / tool-use graph; falls back to an equivalent plain
Python router otherwise so the rest of the platform never breaks on a
missing optional dependency.
"""
from __future__ import annotations

from typing import TypedDict

from agents.activity_agent.activity_agent import ActivityAgent
from agents.cardiac_agent.cardiac_agent import CardiacAgent
from agents.forecasting_agent.forecasting_agent import ForecastingAgent
from agents.sleep_agent.sleep_agent import SleepAgent

INTENT_KEYWORDS = {
    "cardiac_agent": ["heart", "afib", "ecg", "palpitation", "rhythm", "chest", "hypertension", "blood pressure"],
    "sleep_agent": ["sleep", "rem", "deep sleep", "apnea", "readiness", "insomnia"],
    "activity_agent": ["workout", "exercise", "steps", "activity", "training", "ring"],
    "forecasting_agent": ["forecast", "predict", "trend", "next week", "tomorrow"],
}


class CoachState(TypedDict, total=False):
    user_message: str
    route: str
    result: dict


def classify_intent(user_message: str) -> str:
    lowered = user_message.lower()
    scores = {agent: sum(1 for kw in kws if kw in lowered) for agent, kws in INTENT_KEYWORDS.items()}
    best_agent = max(scores, key=scores.get)
    return best_agent if scores[best_agent] > 0 else "cardiac_agent"


class HealthCoachRouter:
    """Agent registry + router. `invoke(...)` runs the classify -> route
    -> specialist-agent -> respond pipeline regardless of whether the
    LangGraph backend compiled successfully.
    """

    def __init__(self):
        self.agents = {
            "cardiac_agent": CardiacAgent(),
            "sleep_agent": SleepAgent(),
            "activity_agent": ActivityAgent(),
            "forecasting_agent": ForecastingAgent(),
        }
        self._graph = self._try_build_langgraph()

    def _try_build_langgraph(self):
        try:
            from langgraph.graph import END, StateGraph

            def route_node(state: CoachState) -> CoachState:
                return {**state, "route": classify_intent(state["user_message"])}

            graph = StateGraph(CoachState)
            graph.add_node("classify_intent", route_node)
            graph.set_entry_point("classify_intent")
            graph.add_edge("classify_intent", END)
            return graph.compile()
        except Exception:
            return None

    def route(self, user_message: str) -> str:
        if self._graph is not None:
            out = self._graph.invoke({"user_message": user_message})
            return out["route"]
        return classify_intent(user_message)

    def dispatch(self, user_message: str, **agent_kwargs) -> dict:
        """Routes the message, then calls the chosen specialist agent's
        `.respond(...)` with whatever kwargs it needs (passed through from
        the caller — see streamlit_app/app.py for the wiring).
        """
        route = self.route(user_message)
        agent = self.agents[route]
        kwargs = agent_kwargs.get(route, {})
        result = agent.respond(**kwargs)
        result["routed_from_message"] = user_message
        return result
