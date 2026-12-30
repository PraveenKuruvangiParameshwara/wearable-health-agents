# Changelog

Newest first. Every change that alters behavior, commands, endpoints or tests gets an entry
here, and the README / CLAUDE.md / `.claude/skills/wearable-health-agents/SKILL.md` are
updated in the same change (see the "Keeping docs in sync" checklist in CLAUDE.md).

## 2026-12-29 — LLM router + tool-calling coach
- `agents/llm_router.py`: Claude plans which specialist agents a message needs (JSON-schema
  structured output). Any failure -> `None` -> keyword planner. Off without `ANTHROPIC_API_KEY`.
- `agents/tool_coach.py`: manual tool-use loop (max 6 steps) over 4 read-only, strict tools
  (`get_metric_history`, `forecast_metric`, `check_cardiac_anomaly`, `search_guidance`).
  New graph node `coach` between `synthesize` and `safety_out`; adds `coach_answer` /
  `tool_trace` or `coach_error` to results. Specialist output always stands.
- `config.settings.coach_model` (default `claude-opus-5-5`), `COACH_MODEL` in `.env.example`.
- Safety output review now also scans `coach_answer`.
- Streamlit shows the coach answer + which tools it used. Tests: 78 total (+18, fake client).
- Not done on purpose: server-side refusal `fallbacks` (the offline specialist path is the
  fallback) and live verification (no API key in this environment — mocked only).

## 2026-12-29 — Safety guardrails + multi-agent LangGraph
- Graph is now `safety_in -> plan -> run_agents -> synthesize -> safety_out` (+ emergency
  short-circuit). New `agents/safety/guardrails.py`. Multi-agent planning (primary + 1
  secondary; forecasting only as primary). Results gain `agents_consulted`, `secondary`,
  `summary`, `safety`. Streamlit: agent badges, emergency banner, disclaimer. Tests: 60.

## 2026-12-29 — Java front door
- `java_app/`: Spring Boot 3.3 / Java 21 UI + REST gateway over FastAPI (validation, 400/502
  mapping). `python main.py java`. `mvn test` = 6 tests. Needs JDK 21 + Maven.

## Earlier
- Apple HIG redesign, evaluation/stress-test tab, project rename (see `git log`).
