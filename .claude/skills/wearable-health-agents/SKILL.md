---
name: wearable-health-agents
description: Work on the Wearable Health Agents repo (Apple Watch health analytics, LangGraph coach with safety guardrails, optional Claude router/tool-calling, Streamlit + FastAPI + Spring Boot front doors). Use when adding features, running or verifying the app, touching agents/, the Java app, or updating docs.
---

# Wearable Health Agents — working guide

Read `CLAUDE.md` (conventions, intentional design choices) and `README.md` (architecture,
run instructions) first. `CHANGELOG.md` is the running log of what changed and why.

## Run it
```bash
source .venv/bin/activate
python main.py data        # synthetic data (gitignored)
python main.py api         # FastAPI :8000
python main.py dashboard   # Streamlit :8501
python main.py java        # Spring Boot :8080 (needs `api` running, JDK 21 + Maven)
pytest -q                  # 78 tests
PYTHONPATH=. python scripts/run_stress_test.py   # ~2.5 min, expect 0 failures
cd java_app && mvn test    # 6 tests
```

## Architecture in one screen
`HealthCoachRouter.dispatch(message, **{agent_name: kwargs})` runs a LangGraph:
`safety_in -> (emergency_response | plan -> run_agents -> synthesize -> coach -> safety_out)`.
- Plan: Claude (`agents/llm_router.py`) if `ANTHROPIC_API_KEY`, else keyword scoring.
- Coach node: Claude tool loop (`agents/tool_coach.py`), key-only, never fatal.
- Result shape (back-compatible): primary agent dict + `agents_consulted`, `secondary`,
  `summary`, `safety`, and optionally `coach_answer` / `tool_trace` / `coach_error`.
- Every node is a method on the router; a plain-Python loop runs them if LangGraph is missing.

## Rules that must keep holding
1. Emergency red flags short-circuit **before** any agent or LLM call (tested).
2. All LLM features degrade to the offline path on any failure; the app runs with no keys.
3. Specialist agent failure: primary raises, secondary is recorded in `secondary_errors`.
4. Claude code follows the `claude-api` skill: model `claude-opus-5-5`, no forced
   `tool_choice`, `strict` tools, pass `response.content` back unchanged, all tool results in
   one user message, check `stop_reason` (refusal / max_tokens).
5. Streamlit HTML snippets: single-line or `flatten_html` (see CLAUDE.md gotcha).
6. Use current APIs (`width="stretch"`, not `use_container_width`).

## Verification checklist (don't claim done without it)
- `pytest -q` all green (graph tests run on both LangGraph and fallback paths).
- Streamlit `AppTest`: send chat turns (normal, multi-agent, emergency) -> no exceptions, and
  no markdown line indented 4+ spaces.
- FastAPI via `TestClient` for `/api/v1/chat`.
- Stress test: 0 failures, p95 latency not worse.
- LLM code paths are tested with a fake client only; say so unless a real key was used.

## Keeping docs in sync (do this in the same change)
1. `CHANGELOG.md`: new dated entry at the top (what, why, what was NOT done).
2. `README.md`: architecture tree, run commands, test counts, feature sections.
3. `CLAUDE.md`: commands block, test count, any new gotcha or intentional design choice.
4. This file: commands, rules, result shape, test counts.
5. `.env.example` when a new setting is added.
