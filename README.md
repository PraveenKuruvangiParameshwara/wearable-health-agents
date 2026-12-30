# ⌚ Wearable Health Agents

> ML/DL forecasting, NLP, RAG, a knowledge graph, and agentic AI over
> multi-format wearable health data (Apple Watch first) — with AWS-based MLOps underneath.

---

## 🏗️ Architecture Overview

```
wearable-health-agents/
├── main.py                        # Unified entry point (bot / api / dashboard / data)
│
├── ingestion/                     # Multi-format ingestion
│   ├── loaders.py                 # CSV, JSON, Apple Health XML, Parquet, SQL -> DataFrame
│   ├── schema_validation.py       # Pydantic contracts for every health domain
│   ├── sample_data_generator.py   # Synthetic multi-user, multi-domain dataset
│   └── data_access.py             # Cached load/query bridge used by app/bot/dashboard
│
├── pipelines/
│   ├── feature_engineering/       # Rolling features, baselines, supervised frame builder
│   └── evaluation/statistics.py   # Hypothesis testing, OLS, PSM, uplift
│
├── models/
│   ├── ml/health_models.py        # GBM forecaster, IsolationForest, RandomForest, KMeans, KNN
│   ├── deep_learning/             # PyTorch (BiLSTM+Attn, Transformer) + TensorFlow (AE, CNN)
│   ├── forecasting/forecaster.py  # Holt-Winters + GBM-autoregressive + naive, walk-forward eval
│   └── user_representation/       # 4-layer longitudinal user state (grounds every LLM prompt)
│
├── nlp/                           # BERT zero-shot classification, NER, LDA topics, semantic search
├── rag/                           # ChromaDB retrieval + prompts + LLM orchestration (OpenAI/Anthropic/Bedrock)
├── knowledge_graph/               # NetworkX entity graph: devices, features, users, docs, impact analysis
├── agents/                        # LangGraph coach: safety screen -> plan -> multi-agent fan-out -> synthesize -> safety review
│   ├── safety/guardrails.py       # Emergency red-flag screening + diagnostic-language review + disclaimer
│   ├── llm_router.py              # Claude intent planner (JSON-schema output), keyword fallback
│   └── tool_coach.py              # Claude tool-calling loop over 4 read-only data tools
├── mlops/                         # SageMaker pipeline def, model registry, drift monitoring, CI/CD
├── aws/                           # S3 / Glue / Redshift / DynamoDB connectors + DDL + Glue ETL job
│
├── app/                           # FastAPI backend
├── bot/                           # Terminal conversational bot
├── java_app/                      # Spring Boot (Java 21) web UI + REST gateway over FastAPI
├── streamlit_app/                 # ★ Dashboard — see "Start the web app" below
│   ├── app.py                     # All 11 tabs
│   ├── how_it_works.py            # Beginner guide tab (diagrams, models, metrics)
│   ├── theme.py                   # Apple HIG design system (fonts, colors, CSS, cards, badges)
│   ├── charts.py                  # Apple Health-style gradient-fill Altair charts
│   ├── icons.py                   # Hand-authored SF-Symbols-style line icons
│   └── watch_catalog.py           # Watch-model SVGs + feature catalog
│
├── evaluation/                    # Shadow testing, A/B testing, LLM-as-judge, model evaluation, stress test
├── tests/                         # pytest across every module (78 tests)
├── .claude/skills/wearable-health-agents/SKILL.md   # project skill: how to run, verify, keep docs in sync
├── CHANGELOG.md                   # running log of every change (update with each one)
└── docs/JD_COVERAGE.md            # Requirement -> implementation map
```

See [`docs/JD_COVERAGE.md`](docs/JD_COVERAGE.md) for how every responsibility maps to code.

---

## 🚀 Start the web app

The dashboard is a Streamlit app. First time on a machine:

```bash
cd wearable-health-agents
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional: add OPENAI/ANTHROPIC/AWS keys for live LLM + AWS calls
python main.py data             # generates data/sample/*.{parquet,csv,json,xml}
```

Then, every time you want to open it:

```bash
source .venv/bin/activate       # if not already active
python main.py dashboard        # -> opens http://localhost:8501 in your browser
# equivalent to: streamlit run streamlit_app/app.py
```

Leave that terminal running while you use the app; press `Ctrl+C` in it to
stop the server. If port 8501 is already in use, add `-- --server.port 8502`
(Streamlit CLI flags go after a `--`).

Other front doors, same underlying data/models:

```bash
python main.py api              # FastAPI      -> http://localhost:8000/docs
python main.py bot --list-users # CLI chatbot
python main.py bot --user user_002
```

### Java front door (Spring Boot)

A second web UI written in Java 21 / Spring Boot 3. It serves a dashboard
(Snapshot, Forecast, AI Coach, Ask/RAG) and proxies every call to the FastAPI
backend, adding request validation and clean error mapping (backend down ->
502, bad input -> 400). Needs JDK 21+ and Maven.

```bash
python main.py api              # terminal 1: FastAPI backend on :8000
python main.py java             # terminal 2: Java app -> http://localhost:8080
cd java_app && mvn test         # 6 controller tests
```

Config: `WHA_BACKEND_BASE_URL` (default `http://localhost:8000`), `WHA_PORT`
(default `8080`).

Every module gracefully degrades when an optional dependency (transformers
model weights, ChromaDB, LangGraph, an LLM API key, AWS credentials) isn't
available — a classical fallback keeps the feature working offline, which
is itself part of responsible, production-grade MLOps design.

---

## ⌚ The Dashboard

Styled to Apple's own design language: the system font stack (San
Francisco on macOS), Apple's documented semantic colors, an 8pt spacing
grid, a hand-authored SF-Symbols-style icon set in place of emoji, and
Apple Health-style gradient-fill charts.

0. **How It Works** — beginner guide: quick start, architecture diagram,
   flowcharts, models and methods, metrics, glossary.
1. **Watch Models** — click Series 12 / Ultra 4 / SE 3 to see its feature
   grid (SE 3 greys out ECG, Blood Oxygen, hypertension alerts, satellite);
   click any feature to read what it senses and how it's computed.
2. **Snapshot** — the selected user's live readiness/sleep/HR/HRV/steps as
   Apple Health-style cards, with gradient-fill trend charts.
3. **Forecasting** — classical + ML ensemble forecast per metric, plus an
   on-the-fly PyTorch Transformer training run on that user's HR/HRV history.
4. **Cardiac & Anomalies** — the cardiac agent's escalation tier, an
   IsolationForest anomaly scan, and the RAG passages backing the call.
5. **NLP Journal** — BERT-zero-shot classification, NER, and LDA topics
   over the user's free-text entries.
6. **RAG Q&A** — a real chat interface, grounded in that user's real numbers.
7. **AI Agents** — a real chat interface with the LangGraph-routed,
   icon-badged multi-agent health coach.
8. **Knowledge Graph** — entity counts, impact analysis, keyword search.
9. **MLOps** — data-quality profiling (completeness/outliers/duplicates),
   model registry contents, and a PSI/KS drift report.
10. **Evaluation & Stress Test** — a 14-check model evaluation suite (ML,
    DL, forecasting, NLP, RAG, knowledge graph, statistics — each against
    an explicit pass/fail threshold) and a full stress test sweeping every
    user × every forecastable metric × every agent message, both rendered
    as pass/fail scorecards with latency metrics.

---

## 🛡️ How a coach turn works

```
safety_in ──emergency──▶ emergency_response ──▶ END
    │
    └─ok─▶ plan ─▶ run_agents ─▶ synthesize ─▶ coach ─▶ safety_out ─▶ END
```

The same node methods run through a plain-Python loop when LangGraph isn't installed.

| Node | What it does | Needs a key? |
|---|---|---|
| `safety_in` | Regex red-flag screen: chest pain, trouble breathing, stroke signs, fainting, overdose/bleeding, self-harm. A hit skips every agent and LLM call and returns escalation guidance (`agent: "safety_guardrail"`). | no |
| `plan` | Picks a primary specialist plus at most one secondary (e.g. "does poor sleep explain my high heart rate?" -> cardiac + sleep). Forecasting is only ever primary. Uses **Claude with a JSON-schema answer** when a key is set; otherwise (or on any failure) keyword scoring. | optional |
| `run_agents` | Runs the plan. A failing *secondary* agent is recorded in `secondary_errors`; a failing primary raises. | no |
| `synthesize` | Primary result stays the top-level payload (back-compatible); adds `agents_consulted`, `secondary`, merged `summary`. | no |
| `coach` | **Claude tool-calling loop** (max 6 steps). Tools: `get_metric_history`, `forecast_metric`, `check_cardiac_anomaly`, `search_guidance` — read-only, strict schemas, closed over the user's own data. Adds `coach_answer` + `tool_trace`, or `coach_error`. Never fatal. | **yes** |
| `safety_out` | Flags diagnostic / medication-instruction wording in `recommendation`, `summary`, `coach_answer`...; attaches the disclaimer in `safety`. | no |

### Turning on the LLM features

```bash
cp .env.example .env
# set ANTHROPIC_API_KEY=sk-ant-...   (COACH_MODEL defaults to claude-opus-5-5)
python main.py dashboard             # AI Agents tab now shows "AI coach looked up: ..." under replies
```

Without a key nothing changes: keyword planner, no `coach` node output, full offline operation.
The LLM paths are covered by tests with a scripted fake client; they have **not** been run
against the live API in this repo's CI/sandbox, so try a real key before relying on them.
Refusals, truncation, network errors and tool failures all fall back to the specialist output.

### Result shape (what API/bot/dashboard consume)

```jsonc
{
  "agent": "sleep_agent",                  // primary specialist, or "safety_guardrail" on an emergency
  "recommendation": "...",                 // + the specialist's own fields
  "agents_consulted": ["sleep_agent", "cardiac_agent"],
  "secondary": {"cardiac_agent": {...}},   // only when >1 agent ran
  "summary": "...",                        // merged recommendations, only when >1 agent ran
  "coach_answer": "...", "tool_trace": [{"tool": "get_metric_history", "input": {...}, "error": false}],
  "coach_error": "...",                    // instead of the two above when the LLM path failed
  "safety": {"level": "none|review|emergency", "flags": [], "disclaimer": "...", "seek_care": false}
}
```

Limits: emergency patterns are deliberately conservative keyword rules (a first line of defence,
not clinical triage), so "what causes chest pain?" also triggers the emergency reply.

---

## 🧠 Data Domains Covered

Heart & vitals (resting HR, HRV/SDNN, high/low-HR alerts, irregular-rhythm
notifications) · ECG & AFib classification · Blood Oxygen · hypertension
notifications · sleep stages, sleep score, sleep apnea notifications,
0-10 readiness score · cycle tracking (wrist temperature) · activity rings,
workouts · mobility metrics & VO2 max · safety events (fall/crash/SOS/Check
In) · noise exposure · mindfulness · free-text journal entries · Health Age.
All gated by device tier (SE 3 vs. Series 12 vs. Ultra 4) via
`config/settings.DEVICE_FEATURES`. 180 days of history across 10 synthetic
users, with real cross-domain coupling (poor sleep raises next-day resting
HR and lowers HRV; exercise load has an acute-fatigue vs. chronic-fitness
effect on HRV) rather than independent per-table noise.

---

## 🧪 Tests & quality checks

```bash
pytest -q                               # 78 tests, all passing
python scripts/run_stress_test.py       # CLI: every user x metric x agent, ~2.5 min
```

The same two checks are also available live in the dashboard's
**Evaluation & Stress Test** tab (model evaluation suite + stress test
buttons), rendered as scorecards instead of terminal output.

---

## 🔁 Keeping the docs current

Every behavior change updates, in the same commit: `CHANGELOG.md` (dated entry, including what
was *not* done), this README, `CLAUDE.md`, `.claude/skills/wearable-health-agents/SKILL.md`, and
`.env.example` if a setting was added. The checklist lives in CLAUDE.md.
