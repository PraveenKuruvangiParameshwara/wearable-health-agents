# Wearable Health Agents (Apple Watch first) — project notes for Claude

Full architecture + requirement mapping: see `README.md` and `docs/JD_COVERAGE.md`.
Don't re-scaffold from scratch — the repo is complete, Apple-HIG-styled, and
tested; extend it.

## Start the web app

```bash
source .venv/bin/activate   # already created; torch is capped at 2.2.2 in this
                             # sandbox's pip index (latest available here, not a bug) —
                             # transformers therefore falls back to keyword/gazetteer
                             # NLP paths by design. A newer torch wheel elsewhere
                             # activates the real BERT pipelines with no code change.
pip install -r requirements.txt   # if the venv needs recreating
python main.py data         # generate data/sample/*.{parquet,csv,json,xml} (gitignored)
python main.py dashboard     # Streamlit UI -> localhost:8501 (the main deliverable, 11 tabs)
python main.py api           # FastAPI      -> localhost:8000/docs
python main.py java          # Spring Boot UI -> localhost:8080 (needs `main.py api` running + JDK 21/Maven)
pytest -q                    # 78 tests, all passing as of the last commit
python scripts/run_stress_test.py   # full user x metric x agent sweep, ~2.5 min
```

## Java app (`java_app/`)

Spring Boot 3.3 / Java 21 front door that proxies to FastAPI; no business logic
lives in Java. `cd java_app && mvn test` for its tests. Static UI is in
`src/main/resources/static`; the JS uses `textContent` only (no innerHTML) so
backend text is never parsed as HTML. Keep the FastAPI endpoints and
`HealthApiClient` in sync.

## Agent graph + safety + LLM paths

`agents/orchestrator/health_coach_graph.py` is a real multi-node LangGraph
(safety_in -> plan -> run_agents -> synthesize -> coach -> safety_out, plus an
emergency short-circuit) with a pure-Python fallback running the same node methods.
- Emergency red flags in `agents/safety/guardrails.py` must keep short-circuiting
  before any specialist agent **or LLM call** runs (tested).
- `agents/llm_router.py` (Claude plans agents, JSON-schema output) and
  `agents/tool_coach.py` (Claude tool loop, 4 read-only strict tools) are **key-gated**
  (`ANTHROPIC_API_KEY`) and must degrade to the keyword planner / specialist output on
  any failure. They are tested only with a fake client — no live-API run has been done.
- Claude code rules (from the `claude-api` skill): `claude-opus-5-5` via
  `settings.coach_model`, no forced `tool_choice` (400s on this model), `strict` tools,
  append `response.content` unchanged, all tool results in one user message, check
  `stop_reason`. Server-side refusal `fallbacks` were deliberately not added — the
  offline specialist output is the fallback.
- Tests parametrize over both the LangGraph and fallback paths.

## Keeping docs in sync (required for every behavior change)

1. `CHANGELOG.md` — new dated entry on top: what, why, what was NOT done.
2. `README.md` — architecture tree, commands, test counts, feature sections.
3. `CLAUDE.md` (this file) — commands block, test count, new gotchas / design choices.
4. `.claude/skills/wearable-health-agents/SKILL.md` — commands, rules, result shape, counts.
5. `.env.example` — when a setting is added.
Re-run `pytest -q` and update the counts everywhere (README x2, CLAUDE.md, SKILL.md).

## Verification habit for this repo

Don't claim something works without running it:
- Backend logic: `pytest -q`.
- FastAPI: hit it with `fastapi.testclient.TestClient`, not just `python -c "import ..."`.
- Streamlit: use `streamlit.testing.v1.AppTest` — `.run()`, then iterate `at.button`
  and `.click().run()` each one, check `at.exception` is empty. **This alone is not
  enough** — `AppTest` only catches Python exceptions, not silent rendering bugs.
  Also scan every `at.markdown` element's `.value` for a line indented 4+ spaces
  (see the gotcha below) — that bug produced zero exceptions while visibly broken.
  A plain `curl` to the root only proves the shell page loads, not that the script
  logic runs or renders correctly.

## Streamlit + Markdown gotcha (already fixed everywhere — keep it fixed)

Any multi-line HTML/CSS/SVG f-string passed to `st.markdown(..., unsafe_allow_html=True)`
that's indented to match Python's own source code, or that has a blank line
in the middle, gets parsed as a **literal Markdown code block** instead of
rendered HTML — CommonMark treats a 4+-space-indented line as an indented
code block, and a blank line ends raw-HTML-block parsing early. This is
exactly what happened on the Snapshot/Cardiac/Knowledge Graph tabs earlier
in this project's history: the user saw literal `<div class="...">` / `</div>`
text instead of rendered cards.

Fix in place: `streamlit_app/icons.py::flatten_html()` strips every line and
drops blank lines before any multi-line template reaches `st.markdown`. Used
by `theme.py::inject_global_css()` and `watch_catalog.py::watch_svg()`. Every
other HTML snippet in `theme.py`/`app.py` is written as a single concatenated
line specifically to avoid re-introducing this bug — keep new HTML snippets
either single-line or routed through `flatten_html`.

## Known, intentional design choices (don't "fix" these)

- Every optional heavy dependency (transformers model weights, LangGraph,
  ChromaDB, AWS credentials, an LLM API key) has a graceful fallback so the
  app runs fully offline. This is deliberate MLOps/responsible-AI design, not
  an unfinished feature.
- Watch-model art in `streamlit_app/watch_catalog.py` is original schematic
  SVG, not real Apple product photography — intentional, to avoid
  trademark/copyright issues.
- No `.env` is populated with real keys; RAG/agents run on the offline
  extractive fallback path until one is added.
- `models/forecasting/forecaster.py::_walk_forward_split` caps walk-forward
  validation to 15 evenly-sampled windows instead of one per day of history.
  This is deliberate: refitting Holt-Winters once per day over 180 days of
  history (~160 refits) is what made the full stress test hang past a 10-minute
  timeout before this cap was added. Don't remove the cap without re-checking
  the stress test's latency.

## Design system

`streamlit_app/theme.py` implements an Apple HIG-inspired system (grounded
by fetching apple.com's actual design conventions): the system font stack
(`-apple-system, BlinkMacSystemFont, "SF Pro Display", ...`), Apple's
documented semantic colors (`theme.COLORS`), an 8pt spacing grid, segmented-
control-style tabs, and card/badge components (`metric_card`, `metric_row`,
`badge`, `section_header`). Icons come from `streamlit_app/icons.py` — a
hand-authored, SF-Symbols-style line-icon set (original geometry, not traced
from Apple's proprietary glyphs) — not emoji. Charts come from
`streamlit_app/charts.py` — Altair-based, gradient-fill area + smooth line,
matching Apple Health's chart look (no extra dependency; Altair ships with
Streamlit).

## Style

Use current, non-deprecated library APIs (e.g. Streamlit's `width=` not
`use_container_width=`) — this was an explicit ask ("modern methods").
