"""LLM-based intent planner with a deterministic fallback.

Asks Claude which specialist agents a message needs, constrained by a JSON
schema (structured outputs) so the answer is always parseable. Returns `None`
on *any* problem — no API key, network error, refusal, bad output — and the
orchestrator then uses the keyword planner, so the app keeps working offline.
"""
from __future__ import annotations

import json
import logging

from config.settings import settings

log = logging.getLogger(__name__)

AGENT_DESCRIPTIONS = {
    "cardiac_agent": "heart rate, HRV, ECG/AFib, irregular rhythm, blood pressure / hypertension signals",
    "sleep_agent": "sleep duration/stages/score, apnea notifications, readiness and recovery",
    "activity_agent": "workouts, steps, rings, training load, mobility, VO2 max",
    "forecasting_agent": "explicit requests to forecast / predict a metric's future values",
}
MAX_AGENTS = 2

_SCHEMA = {
    "type": "object",
    "properties": {"agents": {"type": "array", "items": {"type": "string", "enum": list(AGENT_DESCRIPTIONS)}}},
    "required": ["agents"],
    "additionalProperties": False,
}

_SYSTEM = (
    "You route a wearable-health question to specialist agents. Pick the most relevant agent first, "
    f"then at most {MAX_AGENTS - 1} other if the question clearly spans domains. Use forecasting_agent only "
    "as the first agent, and only when the user explicitly asks for a prediction or forecast. Agents:\n"
    + "\n".join(f"- {name}: {desc}" for name, desc in AGENT_DESCRIPTIONS.items())
)


def make_client():
    """An Anthropic client when an API key is configured, else None (offline mode)."""
    if not settings.anthropic_api_key:
        return None
    import anthropic

    return anthropic.Anthropic(api_key=settings.anthropic_api_key)


def normalize_plan(agents: list[str]) -> list[str]:
    """Dedupes, drops unknowns, caps length, and keeps forecasting primary-only."""
    plan: list[str] = []
    for a in agents:
        if a in AGENT_DESCRIPTIONS and a not in plan:
            plan.append(a)
    if "forecasting_agent" in plan[1:]:
        plan.remove("forecasting_agent")
    return plan[:MAX_AGENTS]


class LLMRouter:
    def __init__(self, client=None, model: str | None = None):
        self.client = client if client is not None else make_client()
        self.model = model or settings.coach_model

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def plan(self, user_message: str) -> list[str] | None:
        if not self.enabled:
            return None
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                system=_SYSTEM,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": _SCHEMA}},
                messages=[{"role": "user", "content": user_message}],
            )
            if response.stop_reason != "end_turn":  # refusal, max_tokens, ...
                log.warning("LLM router declined to plan (stop_reason=%s)", response.stop_reason)
                return None
            text = next(b.text for b in response.content if b.type == "text")
            plan = normalize_plan(json.loads(text)["agents"])
            return plan or None
        except Exception as exc:  # network, auth, parse — all degrade to the keyword planner
            log.warning("LLM router failed, using keyword planner: %s", exc)
            return None
