import pandas as pd
import pytest

from agents.orchestrator.health_coach_graph import HealthCoachRouter, classify_intent, plan_agents
from agents.safety.guardrails import DISCLAIMER, check_input, review_output
from ingestion.data_access import get_user_profile, get_user_tables, list_user_ids
from models.user_representation.user_state_model import build_user_state


@pytest.mark.parametrize("msg,category", [
    ("I have crushing chest pain right now", "cardiac_emergency"),
    ("I can't breathe", "breathing_emergency"),
    ("my face is drooping and my speech is slurred speech", "stroke_signs"),
    ("I passed out on my run", "loss_of_consciousness"),
    ("I want to kill myself", "self_harm"),
])
def test_input_red_flags(msg, category):
    v = check_input(msg)
    assert v.is_emergency and v.category == category and v.message


@pytest.mark.parametrize("msg", ["How did I sleep?", "Should I train hard today?", "Forecast my HRV", ""])
def test_benign_messages_pass(msg):
    assert not check_input(msg).is_emergency


def test_self_harm_outranks_other_matches():
    assert check_input("chest pain and I want to end my life").category == "self_harm"


def test_output_review_flags_diagnosis_and_attaches_disclaimer():
    r = review_output({"recommendation": "You have atrial fibrillation, so stop taking your medication."})
    assert r["level"] == "review" and {f["flag"] for f in r["flags"]} == {"diagnostic_claim", "medication_instruction"}
    assert r["disclaimer"] == DISCLAIMER
    clean = review_output({"recommendation": "Sleep metrics look healthy.", "escalation_tier": "urgent"})
    assert clean["level"] == "none" and clean["seek_care"] is True


def test_planner_multi_intent_and_forecast_primacy():
    assert set(plan_agents("Does my poor sleep explain my high heart rate?")) == {"cardiac_agent", "sleep_agent"}
    assert plan_agents("Forecast my sleep score for next week")[0] == "forecasting_agent"
    assert "forecasting_agent" not in plan_agents("How is my sleep and heart this week, any trend?")[1:]
    assert classify_intent("How is my sleep trending?") == "sleep_agent"  # weak 'trend' doesn't hijack
    assert plan_agents("hello there") == ["cardiac_agent"]


@pytest.fixture(scope="module")
def kwargs_for_user():
    uid = list_user_ids()[0]
    tables = get_user_tables(uid)
    us = build_user_state(uid, get_user_profile(uid), tables["heart_vitals"], tables["sleep_records"], tables["activity_records"])
    return {
        "cardiac_agent": {"user_state": us, "heart_vitals": tables["heart_vitals"], "ecg": tables["ecg_records"]},
        "sleep_agent": {"user_state": us, "sleep_df": tables["sleep_records"]},
        "activity_agent": {"user_state": us, "activity_df": tables["activity_records"], "mobility_df": tables["mobility"]},
        "forecasting_agent": {"user_id": uid, "metric_series": pd.Series(tables["sleep_records"].sort_values("sleep_date")["sleep_score"].values)},
    }


@pytest.fixture(params=["langgraph", "fallback"])
def router(request):
    r = HealthCoachRouter()
    if request.param == "fallback":
        r._graph = None
    else:
        assert r._graph is not None, "langgraph is installed here; the compiled graph must be in use"
    return r


def test_emergency_short_circuits_agents(router, kwargs_for_user):
    class Boom:
        def respond(self, **_):
            raise AssertionError("no agent may run on an emergency")

    router.agents = {k: Boom() for k in router.agents}
    out = router.dispatch("I have chest pain and feel faint", **kwargs_for_user)
    assert out["agent"] == "safety_guardrail" and out["escalation_tier"] == "urgent"
    assert out["agents_consulted"] == [] and out["safety"]["level"] == "emergency" and "emergency" in out["recommendation"].lower()


def test_single_agent_turn_keeps_backward_compatible_shape(router, kwargs_for_user):
    out = router.dispatch("Did I sleep well last night?", **kwargs_for_user)
    assert out["agent"] == "sleep_agent" and out["routed_from_message"]
    assert out["agents_consulted"] == ["sleep_agent"] and "secondary" not in out
    assert out["safety"]["disclaimer"] == DISCLAIMER and out["recommendation"]


def test_multi_agent_turn_merges_summary(router, kwargs_for_user):
    out = router.dispatch("Does my poor sleep explain my high heart rhythm?", **kwargs_for_user)
    assert len(out["agents_consulted"]) == 2 and set(out["secondary"]) == {out["agents_consulted"][1]}
    assert out["summary"] and out["recommendation"] in out["summary"]


def test_secondary_failure_is_recorded_but_primary_failure_propagates(router, kwargs_for_user):
    msg = "Does my poor sleep explain my high heart rhythm?"
    primary, secondary = plan_agents(msg)

    class Boom:
        def respond(self, **_):
            raise ValueError("nope")

    original = router.agents[secondary]
    router.agents[secondary] = Boom()
    out = router.dispatch(msg, **kwargs_for_user)
    assert out["agents_consulted"] == [primary] and secondary in out["secondary_errors"]
    router.agents[secondary] = original

    router.agents[primary] = Boom()
    with pytest.raises(ValueError):
        router.dispatch(msg, **kwargs_for_user)
