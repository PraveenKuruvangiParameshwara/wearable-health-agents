"""Orchestrator: a LangGraph `StateGraph` that screens, plans, fans out to
specialist agents, synthesizes, and safety-reviews every coach turn::

    safety_in --emergency--> emergency_response --> END
        |
        +--ok--> plan --> run_agents --> synthesize --> coach --> safety_out --> END

* `safety_in` / `safety_out` — red-flag screening of the message and a
  diagnostic-language review of the reply (see `agents/safety/guardrails.py`).
* `plan` — multi-intent planning (Claude with a JSON-schema-constrained answer
  when an API key is set, else keyword scoring): a primary specialist plus up
  to one secondary one (e.g. "does my poor sleep explain my high heart rate?"
  consults both the sleep and cardiac agents).
* `run_agents` — executes the plan; a failing *secondary* agent is recorded,
  not fatal.
* `synthesize` — the primary agent's result stays the top-level payload (so
  existing callers keep working); consulted agents and a merged `summary` are
  added when more than one agent ran.

When `langgraph` isn't installed the same nodes run through a plain Python
loop, so the platform never breaks on a missing optional dependency.
"""
from __future__ import annotations

from typing import Any, TypedDict

from agents.activity_agent.activity_agent import ActivityAgent
from agents.cardiac_agent.cardiac_agent import CardiacAgent
from agents.forecasting_agent.forecasting_agent import ForecastingAgent
from agents.llm_router import LLMRouter
from agents.safety.guardrails import check_input, review_output
from agents.sleep_agent.sleep_agent import SleepAgent
from agents.tool_coach import ToolCallingCoach, UserDataTools

INTENT_KEYWORDS = {
    "cardiac_agent": ["heart", "afib", "ecg", "palpitation", "rhythm", "chest", "hypertension", "blood pressure"],
    "sleep_agent": ["sleep", "rem", "deep sleep", "apnea", "readiness", "insomnia"],
    "activity_agent": ["workout", "exercise", "steps", "activity", "training", "ring"],
    "forecasting_agent": ["forecast", "predict", "trend", "next week", "tomorrow"],
}
# Explicit prediction requests outweigh incidental topic words ("forecast my sleep" is a forecast ask).
STRONG_FORECAST_KEYWORDS = ("forecast", "predict", "next week", "tomorrow")
DEFAULT_AGENT = "cardiac_agent"
MAX_AGENTS_PER_TURN = 2
SAFETY_AGENT = "safety_guardrail"


class CoachState(TypedDict, total=False):
    user_message: str
    agent_kwargs: dict[str, dict]
    route: str
    safety: dict
    plan: list[str]
    outputs: dict[str, dict]
    errors: dict[str, str]
    result: dict


def score_intents(user_message: str) -> dict[str, int]:
    lowered = user_message.lower()
    scores = {agent: sum(1 for kw in kws if kw in lowered) for agent, kws in INTENT_KEYWORDS.items()}
    scores["forecasting_agent"] += sum(1 for kw in STRONG_FORECAST_KEYWORDS if kw in lowered)
    return scores


def classify_intent(user_message: str) -> str:
    scores = score_intents(user_message)
    best_agent = max(scores, key=scores.get)  # ties resolve in INTENT_KEYWORDS order
    return best_agent if scores[best_agent] > 0 else DEFAULT_AGENT


def plan_agents(user_message: str, max_agents: int = MAX_AGENTS_PER_TURN) -> list[str]:
    """Primary agent first, then secondaries that also matched. The forecasting agent
    (the most expensive) is only ever consulted as the primary."""
    scores = score_intents(user_message)
    primary = classify_intent(user_message)
    secondary = sorted(
        (a for a, s in scores.items() if s > 0 and a != primary and a != "forecasting_agent"),
        key=lambda a: -scores[a],
    )
    return ([primary] + secondary)[:max_agents]


class HealthCoachRouter:
    """Agent registry + graph. `dispatch(...)` runs the full screened, planned,
    multi-agent pipeline whether or not LangGraph compiled."""

    def __init__(self, llm_router: LLMRouter | None = None, tool_coach: ToolCallingCoach | None = None):
        self.llm_router = llm_router if llm_router is not None else LLMRouter()
        self.tool_coach = tool_coach if tool_coach is not None else ToolCallingCoach()
        self.agents = {
            "cardiac_agent": CardiacAgent(),
            "sleep_agent": SleepAgent(),
            "activity_agent": ActivityAgent(),
            "forecasting_agent": ForecastingAgent(),
        }
        self._graph = self._try_build_langgraph()

    # ------------------------------------------------------------------ nodes
    def _safety_in(self, state: CoachState) -> CoachState:
        return {"safety": check_input(state["user_message"]).to_dict()}

    def _emergency_response(self, state: CoachState) -> CoachState:
        safety = state["safety"]
        result = {
            "agent": SAFETY_AGENT,
            "escalation_tier": "urgent",
            "recommendation": safety["message"],
            "agents_consulted": [],
            "safety": {**review_output({"escalation_tier": "urgent"}), "level": "emergency", "category": safety["category"]},
        }
        return {"plan": [], "result": result}

    def _plan(self, state: CoachState) -> CoachState:
        llm_plan = self.llm_router.plan(state["user_message"]) if self.llm_router.enabled else None
        return {"plan": llm_plan or plan_agents(state["user_message"])}

    def _run_agents(self, state: CoachState) -> CoachState:
        outputs: dict[str, dict] = {}
        errors: dict[str, str] = {}
        kwargs_by_agent = state.get("agent_kwargs", {})
        for i, name in enumerate(state["plan"]):
            try:
                outputs[name] = self.agents[name].respond(**kwargs_by_agent.get(name, {}))
            except Exception as exc:  # a secondary agent must not sink the turn
                if i == 0:
                    raise
                errors[name] = f"{type(exc).__name__}: {exc}"
        return {"outputs": outputs, "errors": errors}

    def _synthesize(self, state: CoachState) -> CoachState:
        plan, outputs = state["plan"], state["outputs"]
        result = dict(outputs[plan[0]])
        result["routed_from_message"] = state["user_message"]
        consulted = [a for a in plan if a in outputs]
        result["agents_consulted"] = consulted
        if len(consulted) > 1:
            result["secondary"] = {a: outputs[a] for a in consulted[1:]}
            recs = []
            for a in consulted:
                rec = outputs[a].get("recommendation") or outputs[a].get("explanation")
                if rec and rec not in recs:
                    recs.append(rec)
            result["summary"] = " ".join(recs)
        if state.get("errors"):
            result["secondary_errors"] = state["errors"]
        return {"result": result}

    def _coach(self, state: CoachState) -> CoachState:
        if not self.tool_coach.enabled:
            return {}
        kwargs = state.get("agent_kwargs", {})
        frames = {}
        for agent_kw in kwargs.values():
            for key in ("heart_vitals", "sleep_df", "activity_df", "mobility_df", "ecg"):
                if key in agent_kw:
                    frames[key] = agent_kw[key]
        user_state = next((kw["user_state"] for kw in kwargs.values() if "user_state" in kw), None)
        context = user_state.to_grounded_context() if user_state is not None else ""
        result = state["result"]
        if result.get("summary") or result.get("recommendation"):
            context += "\nSpecialist agents found: " + (result.get("summary") or result["recommendation"])
        out = self.tool_coach.answer(state["user_message"], UserDataTools(frames), context)
        result = dict(result)
        if "text" in out:
            result["coach_answer"] = out["text"]
            result["tool_trace"] = out["tool_trace"]
        else:
            result["coach_error"] = out["error"]
        return {"result": result}

    def _safety_out(self, state: CoachState) -> CoachState:
        result = dict(state["result"])
        text_source = dict(result)
        if "summary" in result:
            text_source["summary"] = result["summary"]
        result["safety"] = review_output(text_source)
        return {"result": result}

    @staticmethod
    def _after_safety_in(state: CoachState) -> str:
        return "emergency_response" if state["safety"]["level"] == "emergency" else "plan"

    # ------------------------------------------------------------------ graph
    def _try_build_langgraph(self):
        try:
            from langgraph.graph import END, StateGraph

            graph = StateGraph(CoachState)
            graph.add_node("safety_in", self._safety_in)
            graph.add_node("emergency_response", self._emergency_response)
            graph.add_node("plan", self._plan)
            graph.add_node("run_agents", self._run_agents)
            graph.add_node("synthesize", self._synthesize)
            graph.add_node("coach", self._coach)
            graph.add_node("safety_out", self._safety_out)
            graph.set_entry_point("safety_in")
            graph.add_conditional_edges("safety_in", self._after_safety_in, {"emergency_response": "emergency_response", "plan": "plan"})
            graph.add_edge("emergency_response", END)
            graph.add_edge("plan", "run_agents")
            graph.add_edge("run_agents", "synthesize")
            graph.add_edge("synthesize", "coach")
            graph.add_edge("coach", "safety_out")
            graph.add_edge("safety_out", END)
            return graph.compile()
        except Exception:
            return None

    def _run_without_langgraph(self, state: CoachState) -> CoachState:
        state = {**state, **self._safety_in(state)}
        if self._after_safety_in(state) == "emergency_response":
            return {**state, **self._emergency_response(state)}
        for node in (self._plan, self._run_agents, self._synthesize, self._coach, self._safety_out):
            state = {**state, **node(state)}
        return state

    # -------------------------------------------------------------------- API
    def route(self, user_message: str) -> str:
        """Primary specialist for a message (no safety screening, no execution)."""
        return classify_intent(user_message)

    def dispatch(self, user_message: str, **agent_kwargs: Any) -> dict:
        """Runs the full pipeline. `agent_kwargs` maps agent name -> the kwargs its
        `.respond(...)` needs (see streamlit_app/app.py for the wiring)."""
        state: CoachState = {"user_message": user_message, "agent_kwargs": agent_kwargs}
        final = self._graph.invoke(state) if self._graph is not None else self._run_without_langgraph(state)
        return final["result"]
