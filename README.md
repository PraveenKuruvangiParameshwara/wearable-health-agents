# ⌚ Apple Watch Health Intelligence Platform

> ML/DL forecasting, NLP, RAG, a knowledge graph, and agentic AI over
> multi-format Apple Watch health data — with AWS-based MLOps underneath.

---

## 🏗️ Architecture Overview

```
Apple_watch/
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
├── agents/                        # LangGraph-routed specialist agents (cardiac, sleep, activity, forecasting)
├── mlops/                         # SageMaker pipeline def, model registry, drift monitoring, CI/CD
├── aws/                           # S3 / Glue / Redshift / DynamoDB connectors + DDL + Glue ETL job
│
├── app/                           # FastAPI backend
├── bot/                           # Terminal conversational bot
├── streamlit_app/                 # ★ Dashboard: watch-model gallery, forecasts, RAG, agents, KG, MLOps
│
├── evaluation/                    # Shadow testing, A/B testing, model/LLM-as-judge metrics
├── tests/                         # pytest across every module
└── docs/JD_COVERAGE.md            # Requirement -> implementation map
```

See [`docs/JD_COVERAGE.md`](docs/JD_COVERAGE.md) for how every responsibility maps to code.

---

## 🚀 Quick Start

```bash
cd Apple_watch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add OPENAI/ANTHROPIC/AWS keys for live LLM + AWS calls

python main.py data        # generates data/sample/*.{parquet,csv,json,xml}
python main.py dashboard   # Streamlit UI  -> http://localhost:8501
python main.py api         # FastAPI       -> http://localhost:8000/docs
python main.py bot --list-users
python main.py bot --user user_002
```

Every module gracefully degrades when an optional dependency (transformers
model weights, ChromaDB, LangGraph, an LLM API key, AWS credentials) isn't
available — a classical fallback keeps the feature working offline, which
is itself part of responsible, production-grade MLOps design.

---

## ⌚ The Dashboard

1. **Watch Models** — click Series 12 / Ultra 4 / SE 3 to see its feature
   grid (SE 3 greys out ECG, Blood Oxygen, hypertension alerts, satellite);
   click any feature to read what it senses and how it's computed.
2. **Snapshot** — the selected user's live readiness/sleep/HR/HRV/steps.
3. **Forecasting** — classical + ML ensemble forecast per metric, plus an
   on-the-fly PyTorch Transformer training run on that user's HR/HRV history.
4. **Cardiac & Anomalies** — the cardiac agent's escalation tier, an
   IsolationForest anomaly scan, and the RAG passages backing the call.
5. **NLP Journal** — BERT-zero-shot classification, NER, and LDA topics
   over the user's free-text entries.
6. **RAG Q&A** — ask a question, grounded in that user's real numbers.
7. **AI Agents** — the LangGraph-routed multi-agent health coach.
8. **Knowledge Graph** — entity counts, impact analysis, keyword search.
9. **MLOps** — model registry contents and a PSI/KS drift report.

---

## 🧠 Data Domains Covered

Heart & vitals (resting HR, HRV/SDNN, high/low-HR alerts, irregular-rhythm
notifications) · ECG & AFib classification · Blood Oxygen · hypertension
notifications · sleep stages, sleep score, sleep apnea notifications,
0-10 readiness score · cycle tracking (wrist temperature) · activity rings,
workouts · mobility metrics & VO2 max · safety events (fall/crash/SOS/Check
In) · noise exposure · mindfulness · free-text journal entries · Health Age.
All gated by device tier (SE 3 vs. Series 12 vs. Ultra 4) via
`config/settings.DEVICE_FEATURES`.

---

## 🧪 Tests

```bash
pytest -q
```
