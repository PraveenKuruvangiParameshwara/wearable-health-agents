"""LLM router + tool-calling coach, exercised with a scripted fake Anthropic client
(no network, no API key)."""
import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from agents.llm_router import LLMRouter, normalize_plan
from agents.orchestrator.health_coach_graph import HealthCoachRouter
from agents.tool_coach import TOOL_DEFS, ToolCallingCoach, UserDataTools


def text(t): return NS(type="text", text=t)
def tool_use(i, name, **inp): return NS(type="tool_use", id=i, name=name, input=inp)
def resp(stop, *blocks): return NS(stop_reason=stop, content=list(blocks))


class FakeClient:
    """messages.create returns scripted responses in order and records every request."""
    def __init__(self, *responses, raises=None):
        self.responses, self.calls, self.raises = list(responses), [], raises
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        if self.raises:
            raise self.raises
        return self.responses.pop(0)


@pytest.fixture
def frames():
    d = pd.date_range("2026-01-01", periods=30)
    return {
        "sleep_df": pd.DataFrame({"sleep_date": d, "sleep_score": range(50, 80)}),
        "heart_vitals": pd.DataFrame({"timestamp": d, "resting_hr_bpm": [60 + i % 3 for i in range(30)], "hrv_sdnn_ms": [50.0 + i % 5 for i in range(30)], "walking_hr_avg_bpm": [90.0] * 30}),
    }


# ------------------------------------------------------------------ router
def test_normalize_plan_rules():
    assert normalize_plan(["sleep_agent", "sleep_agent", "bogus", "cardiac_agent", "activity_agent"]) == ["sleep_agent", "cardiac_agent"]
    assert normalize_plan(["sleep_agent", "forecasting_agent"]) == ["sleep_agent"]
    assert normalize_plan(["forecasting_agent", "sleep_agent"]) == ["forecasting_agent", "sleep_agent"]


def test_router_uses_schema_and_parses():
    c = FakeClient(resp("end_turn", text(json.dumps({"agents": ["sleep_agent", "cardiac_agent"]}))))
    assert LLMRouter(client=c).plan("why is my HR high after bad sleep") == ["sleep_agent", "cardiac_agent"]
    kw = c.calls[0]
    assert kw["output_config"]["format"]["type"] == "json_schema" and "tool_choice" not in kw


@pytest.mark.parametrize("client", [
    FakeClient(resp("refusal", text(""))),
    FakeClient(resp("end_turn", text("not json"))),
    FakeClient(resp("end_turn", text('{"agents": []}'))),
    FakeClient(raises=RuntimeError("network down")),
])
def test_router_degrades_to_none(client):
    assert LLMRouter(client=client).plan("anything") is None


def test_router_disabled_without_client(monkeypatch):
    monkeypatch.setattr("agents.llm_router.settings.anthropic_api_key", "")
    r = LLMRouter()
    assert not r.enabled and r.plan("x") is None


# -------------------------------------------------------------------- tools
def test_tools_return_real_data_and_validate(frames):
    t = UserDataTools(frames)
    out, err = t.run("get_metric_history", {"metric": "sleep_score", "days": 7})
    assert not err and json.loads(out)["n"] == 7 and json.loads(out)["trend_per_day"] == pytest.approx(1.0)
    assert not t.run("forecast_metric", {"metric": "sleep_score", "horizon_days": 3})[1]
    assert not t.run("check_cardiac_anomaly", {})[1]
    out, err = t.run("get_metric_history", {"metric": "steps", "days": 7})  # no activity frame
    assert err and "no data" in out
    assert t.run("nope", {})[1] and t.run("get_metric_history", {"bad": 1})[1]


def test_tool_definitions_are_strict():
    assert all(d["strict"] and d["input_schema"]["additionalProperties"] is False for d in TOOL_DEFS)


# --------------------------------------------------------------------- loop
def test_loop_runs_tools_then_answers(frames):
    c = FakeClient(
        resp("tool_use", text("looking"), tool_use("t1", "get_metric_history", metric="sleep_score", days=7), tool_use("t2", "check_cardiac_anomaly")),
        resp("end_turn", text("Your sleep score rose to 79.")),
    )
    out = ToolCallingCoach(client=c).answer("how is my sleep?", UserDataTools(frames), "ctx")
    assert out["text"] == "Your sleep score rose to 79." and out["steps"] == 2
    assert [t["tool"] for t in out["tool_trace"]] == ["get_metric_history", "check_cardiac_anomaly"]
    second = c.calls[1]["messages"]
    assert second[-1]["role"] == "user" and [r["tool_use_id"] for r in second[-1]["content"]] == ["t1", "t2"]  # all results, one message
    assert second[-2]["role"] == "assistant" and "tool_choice" not in c.calls[0] and "ctx" in c.calls[0]["system"]


def test_loop_reports_tool_errors_to_model_and_continues(frames):
    c = FakeClient(resp("tool_use", tool_use("t1", "get_metric_history", metric="steps", days=3)), resp("end_turn", text("No step data.")))
    out = ToolCallingCoach(client=c).answer("steps?", UserDataTools(frames))
    assert out["text"] == "No step data." and c.calls[1]["messages"][-1]["content"][0]["is_error"] is True


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_loop_degrades_on_bad_stop(frames, stop):
    out = ToolCallingCoach(client=FakeClient(resp(stop, text("")))).answer("q", UserDataTools(frames))
    assert "error" in out and "text" not in out


def test_coach_disabled_without_key(frames, monkeypatch):
    monkeypatch.setattr("agents.llm_router.settings.anthropic_api_key", "")
    assert "disabled" in ToolCallingCoach().answer("q", UserDataTools(frames))["error"]


def test_loop_is_capped_and_never_raises(frames):
    endless = [resp("tool_use", tool_use(f"t{i}", "check_cardiac_anomaly")) for i in range(10)]
    out = ToolCallingCoach(client=FakeClient(*endless), max_steps=3).answer("q", UserDataTools(frames))
    assert "within 3 steps" in out["error"] and len(out["tool_trace"]) == 3
    assert "error" in ToolCallingCoach(client=FakeClient(raises=RuntimeError("boom"))).answer("q", UserDataTools(frames))


# ------------------------------------------------------------ in the graph
@pytest.fixture(params=["langgraph", "fallback"])
def llm_router_graph(request, monkeypatch):
    monkeypatch.setattr("agents.llm_router.settings.anthropic_api_key", "")
    router_client = FakeClient(resp("end_turn", text(json.dumps({"agents": ["sleep_agent"]}))))
    coach_client = FakeClient(resp("end_turn", text("You have atrial fibrillation.")))  # trips the output review
    r = HealthCoachRouter(llm_router=LLMRouter(client=router_client), tool_coach=ToolCallingCoach(client=coach_client))
    if request.param == "fallback":
        r._graph = None
    return r


def test_graph_uses_llm_plan_coach_answer_and_safety_review(llm_router_graph):
    import ingestion.data_access as da
    from models.user_representation.user_state_model import build_user_state

    uid = da.list_user_ids()[0]
    tb = da.get_user_tables(uid)
    us = build_user_state(uid, da.get_user_profile(uid), tb["heart_vitals"], tb["sleep_records"], tb["activity_records"])
    kw = {"sleep_agent": {"user_state": us, "sleep_df": tb["sleep_records"]}, "cardiac_agent": {"user_state": us, "heart_vitals": tb["heart_vitals"], "ecg": tb["ecg_records"]}}
    out = llm_router_graph.dispatch("tell me about my heart", **kw)  # keywords say cardiac; the LLM plan says sleep
    assert out["agent"] == "sleep_agent" and out["coach_answer"] == "You have atrial fibrillation."
    assert any(f["field"] == "coach_answer" for f in out["safety"]["flags"])


def test_graph_without_llm_is_unchanged_and_coach_failure_is_nonfatal(monkeypatch):
    monkeypatch.setattr("agents.llm_router.settings.anthropic_api_key", "")
    r = HealthCoachRouter()
    assert not r.llm_router.enabled and not r.tool_coach.enabled
    r2 = HealthCoachRouter(tool_coach=ToolCallingCoach(client=FakeClient(raises=RuntimeError("down"))))
    state = {"user_message": "q", "agent_kwargs": {}, "result": {"agent": "sleep_agent", "recommendation": "ok"}}
    assert "coach_error" in r2._coach(state)["result"] and r2._coach(state)["result"]["recommendation"] == "ok"
