"""The "How it works" tab: a beginner-friendly tour of the platform.

Every description here mirrors what the code actually does, including the
limits. If you change a model, threshold or rule elsewhere, update it here.

Markdown blocks are written flush-left on purpose: Markdown renders lines
indented by 4+ spaces as literal code.
"""
from __future__ import annotations

import streamlit as st

SECTIONS = ["Start here", "Architecture", "Flowcharts", "Models and methods", "Metrics", "Glossary"]

# Shared Graphviz styling. Nodes carry their own fill and text color so the
# diagrams stay readable on light and dark themes.
_STYLE = """
bgcolor="transparent";
node [shape=box, style="rounded,filled", fillcolor="#E8F1FD", color="#0A84FF", fontcolor="#1D1D1F", fontname="Helvetica", fontsize=13, margin="0.18,0.08"];
edge [color="#8E8E93", fontcolor="#8E8E93", fontname="Helvetica", fontsize=12];
"""


def _dot(body: str, rankdir: str = "TB") -> str:
    return f'digraph {{ rankdir={rankdir}; {_STYLE} {body} }}'


ARCHITECTURE = _dot("""
data [label="1. Data\\nSynthetic watch data: 10 users, 180 days\\n(Parquet, CSV, JSON, XML)"];
load [label="2. Ingestion\\nLoad, validate, quality checks"];
state [label="3. User state\\nOne summary of each user:\\nbaselines, trends, goal, device", fillcolor="#FFF2DF", color="#FF9500"];
ml [label="Models\\nForecasting, anomaly detection,\\ndeep learning"];
nlp [label="Language\\nJournal labels, entities, topics"];
rag [label="Retrieval (RAG)\\nSearch health guidance notes"];
kg [label="Knowledge graph\\nDevices, features, users, documents"];
agents [label="4. Agents\\nCardiac, sleep, activity, forecasting"];
ui [label="5. What you use\\nDashboard, REST API, terminal bot", fillcolor="#E6F6EA", color="#2FA84F"];
ops [label="Quality and operations\\nEvaluation, stress test, drift checks", fillcolor="#F2F2F7", color="#8E8E93"];
data -> load -> state;
load -> ml; load -> nlp; load -> kg;
state -> agents; state -> rag;
ml -> agents; rag -> agents;
agents -> ui; ml -> ui; nlp -> ui; rag -> ui; kg -> ui;
ml -> ops [style=dashed];
""")

USER_FLOW = _dot("""
a [label="Pick a user\\n(sidebar)"];
b [label="The app loads that\\nuser's tables"];
c [label="Builds the user state\\n(baselines and trends)"];
d [label="You open a tab"];
e [label="A model, search or agent\\nruns on that user's data"];
f [label="Result: card, chart,\\ntable or chat reply", fillcolor="#E6F6EA", color="#2FA84F"];
a -> b -> c -> d -> e -> f;
""", rankdir="LR")

AGENT_FLOW = _dot("""
q [label="Your message"];
r [label="Router counts keyword matches\\nfor each agent", fillcolor="#FFF2DF", color="#FF9500"];
c [label="Cardiac agent\\nheart, ecg, rhythm, chest"];
s [label="Sleep agent\\nsleep, apnea, readiness"];
a [label="Activity agent\\nworkout, steps, training"];
f [label="Forecasting agent\\nforecast, predict, tomorrow"];
o [label="Recommendation + the numbers behind it", fillcolor="#E6F6EA", color="#2FA84F"];
q -> r;
r -> c [label="heart words\\nor no match"]; r -> s; r -> a; r -> f;
c -> o; s -> o; a -> o; f -> o;
""")

CARDIAC_FLOW = _dot("""
start [label="Read the latest 14 days of heart data\\nand the latest 10 ECGs (if the watch has ECG)"];
u [label="2+ AFib results,\\nor 1 AFib + arrhythmia history?", shape=diamond, style=filled];
f [label="2+ irregular rhythm alerts,\\nor anomaly + arrhythmia history?", shape=diamond, style=filled];
m [label="1 irregular rhythm alert,\\nor an anomaly?", shape=diamond, style=filled];
U [label="URGENT", fillcolor="#FFE5E3", color="#FF3B30"];
F [label="CLINICAL FOLLOW-UP", fillcolor="#FFF2DF", color="#FF9500"];
M [label="MONITOR"];
N [label="NONE", fillcolor="#E6F6EA", color="#2FA84F"];
start -> u;
u -> U [label="yes"]; u -> f [label="no"];
f -> F [label="yes"]; f -> m [label="no"];
m -> M [label="yes"]; m -> N [label="no"];
""")

RAG_FLOW = _dot("""
docs [label="6 health guidance notes\\nsplit into chunks"];
q [label="Your question"];
s [label="Find the 3 closest chunks"];
u [label="Your user state\\n(real numbers)", fillcolor="#FFF2DF", color="#FF9500"];
a [label="Answer = your numbers\\n+ the best matching chunk", fillcolor="#E6F6EA", color="#2FA84F"];
docs -> s; q -> s; s -> a; u -> a;
""", rankdir="LR")

FORECAST_FLOW = _dot("""
h [label="Daily history of one metric"];
a [label="Holt-Winters\\n(trend + weekly pattern)"];
b [label="Gradient boosting\\n(learns from last 7 days)"];
c [label="Naive seasonal\\n(repeat last week)"];
e [label="Compare error (MAE)", fillcolor="#FFF2DF", color="#FF9500"];
w [label="Show the method with the lowest error", fillcolor="#E6F6EA", color="#2FA84F"];
h -> a; h -> b; h -> c;
a -> e; b -> e; c -> e [style=dashed, label="fallback only"];
e -> w;
""")


START_STEPS = """
**1. Install and create the data** (first time only)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py data
```

**2. Open the app**

```bash
source .venv/bin/activate
python main.py dashboard   # http://localhost:8501
```

No API keys or cloud account are needed.
"""

TAB_GUIDE = """
Follow this order the first time. Pick a user in the sidebar, then:

| Step | Tab | Try this | What you learn |
|---|---|---|---|
| 1 | Watch Models | Choose a watch, click a feature | What the watch senses |
| 2 | Snapshot | Look at the five cards | How one user is doing today |
| 3 | Forecasting | Forecast "Sleep score" | How methods are compared |
| 4 | Cardiac & Anomalies | Read the escalation tier | Rules plus anomaly detection |
| 5 | NLP Journal | Read the labels and topics | Turning text into data |
| 6 | RAG Q&A | Ask why your HRV is dropping | Search before answering |
| 7 | AI Agents | Ask "Should I train hard today?" | Routing to a specialist |
| 8 | Knowledge Graph | Search "hrv" | How things are connected |
| 9 | MLOps | Check the drift report | Watching data over time |
| 10 | Evaluation & Stress Test | Run both checks | Whether it all still works |
"""

LAYERS = """
| Layer | Folder | Job |
|---|---|---|
| Data and ingestion | `ingestion/`, `data/` | Create, load and validate the data |
| Features and statistics | `pipelines/` | Rolling averages, baselines, statistical tests |
| Models | `models/` | Machine learning, deep learning, forecasting, user state |
| Language | `nlp/` | Classify text, find entities, discover topics |
| Retrieval | `rag/` | Search the guidance notes |
| Knowledge graph | `knowledge_graph/` | Connect devices, features, users and documents |
| Agents | `agents/` | Route a message and recommend an action |
| Front ends | `streamlit_app/`, `app/`, `bot/` | Dashboard, REST API, terminal bot |
| Operations | `mlops/`, `aws/`, `evaluation/` | Model registry, drift, AWS connectors, tests |

The AWS connectors and SageMaker pipeline are included as code. The dashboard runs locally and does not call them.
"""

MODELS = """
**Forecasting and machine learning**

| Model or method | In simple words | Used for | Where you see it |
|---|---|---|---|
| Holt-Winters smoothing | Follows the trend and weekly rhythm | Forecasts | Forecasting |
| Gradient boosting | Many small decision trees, each fixing earlier mistakes | Forecasts, next-day sleep score | Forecasting, Evaluation |
| Naive seasonal | Next week looks like last week | Simple baseline | Forecasting |
| Isolation Forest | Unusual points are easy to separate from the rest | Odd heart readings | Cardiac & Anomalies |
| Random Forest | Many decision trees vote | Irregular rhythm risk | Evaluation only |
| Readiness score | Weighted sum: sleep 35%, HRV 25%, resting HR 20%, training load 20% | 0-10 readiness | Snapshot |
| K-Means, nearest neighbors | Group or match similar users | Segmentation | In code, not shown in the app |

**Deep learning**

| Model | In simple words | Used for | Where you see it |
|---|---|---|---|
| Transformer (PyTorch) | Looks at all of the last 14 days together | Next 3 days of HRV | Forecasting (training loss only) |
| BiLSTM with attention (PyTorch) | Reads a sequence both ways and focuses on key moments | Sleep stages | Evaluation, synthetic data |
| Autoencoder (TensorFlow) | Fails to rebuild unusual days | Anomaly detection | Evaluation, synthetic data |
| 1D-CNN (TensorFlow) | Slides small filters over a waveform | ECG-like signal classes | Evaluation, synthetic data |

**Language, retrieval and graph**

| Method | In simple words | Used for |
|---|---|---|
| Zero-shot classification (BART), or keyword rules | Give a journal entry a label without training | NLP Journal |
| Named entity recognition (BERT), plus a word list | Pull out symptoms, body parts and times | NLP Journal |
| LDA | Group words that appear together into topics | NLP Journal |
| Embedding search, or TF-IDF | Find text closest to your question | RAG Q&A |
| Knowledge graph (NetworkX) | Dots (things) joined by lines (relationships) | Knowledge Graph |
| Keyword router (LangGraph when installed) | Choose the agent from the words you used | AI Agents |

**Statistics** (`pipelines/evaluation/`): t-test, ANOVA, correlation, linear regression, propensity score matching and uplift. The Evaluation tab checks the t-test.
"""

METRICS = """
**Health metrics**

| Metric | Meaning | How to read it |
|---|---|---|
| Resting HR (bpm) | Heartbeats per minute at rest | A rise above your normal can mean stress or poor recovery |
| HRV, SDNN (ms) | Variation in time between beats | Higher than your own baseline usually means better recovery |
| Sleep score (0-100) | Overall quality of a night | Higher is better |
| Readiness (0-10) | How ready you are to train | 6.5 or more is high, 4 to 6.5 moderate, below 4 low |
| VO2 max | Oxygen your body can use during exercise | Higher means better fitness |
| Sleep debt (min) | Shortfall against 8 hours a night, last 7 days | Lower is better |

**Model quality metrics**

| Metric | Meaning | Good value |
|---|---|---|
| MAE | Average size of the error | Lower |
| RMSE | Like MAE, but big errors count more | Lower |
| MAPE | Error as a fraction of the real value (0.10 means 10%) | Lower |
| Accuracy | Share of correct answers | Higher |
| AUC | How well risky and normal cases are ranked (0.5 is guessing) | Higher |
| MSE loss | What a neural network minimizes while training | Falling over epochs |
| PSI | How much data has shifted | Below 0.1 low, above 0.25 high |
| KS test p-value | Whether two sets of values differ | Below 0.05 flags drift |
| p50 / p95 latency | Time within which 50% / 95% of operations finish | Lower |
"""

GLOSSARY = """
| Term | Plain meaning |
|---|---|
| Model | A program that learns a pattern from data or applies a fixed formula |
| Feature | An input a model uses, such as the 7-day average of steps |
| Training / testing | Learning from one part of the data, checking on another |
| Walk-forward validation | Train on the past, predict the next days, move forward, repeat |
| Baseline | Your own normal level, or a simple method that others must beat |
| Anomaly | A reading that does not fit the usual pattern |
| NLP | Getting a computer to work with human language |
| RAG | Retrieval-augmented generation: search for facts, then answer using them |
| LLM | Large language model, such as the ones behind chat assistants |
| Agent | Code that takes a request, gathers data, follows steps and recommends |
| MLOps | Keeping models versioned, tested and monitored |
| Drift | New data no longer looks like the old data |
"""


def _diagram(title: str, dot: str, explanation: str) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.graphviz_chart(dot, width="content")
        st.caption(explanation)


def render_how_it_works(backends: dict[str, str]) -> None:
    """Draws the tab. `backends` maps a component name to what is running."""
    st.markdown("### How it works")
    st.caption("A short guide for students and first-time users. Pick a section.")
    section = st.segmented_control("Section", SECTIONS, default=SECTIONS[0], key="how_section", label_visibility="collapsed") or SECTIONS[0]

    if section == "Start here":
        st.markdown(
            "This app takes Apple Watch style health data (heart, sleep, activity, journal notes) and shows "
            "how it can be **forecast**, **checked for unusual signals**, **searched** and **turned into advice**."
        )
        st.info("All data is synthetic (computer generated). This is a learning project, not a medical device. Do not use it for health decisions.")
        st.markdown("#### Run it")
        st.markdown(START_STEPS)
        st.markdown("#### Explore it")
        st.markdown(TAB_GUIDE)

    elif section == "Architecture":
        _diagram("The big picture", ARCHITECTURE, "Data flows from top to bottom: load it, summarize each user, run models and search, then show the results.")
        st.markdown(LAYERS)

    elif section == "Flowcharts":
        _diagram("What happens when you use the app", USER_FLOW, "Every tab works on the user chosen in the sidebar.")
        _diagram("Forecasting", FORECAST_FLOW, "The three methods are not scored identically: Holt-Winters uses walk-forward validation, gradient boosting uses the last 15% of history one day at a time, and the naive method is not scored.")
        _diagram("AI agents", AGENT_FLOW, "The agents follow written rules. They do not use a language model.")
        _diagram("Cardiac escalation rules", CARDIAC_FLOW, "Rules are checked from most to least serious. The anomaly flag comes from an Isolation Forest.")
        _diagram("RAG question answering", RAG_FLOW, "The app copies the best matching passage. It does not call a language model, even if an API key is set.")

    elif section == "Models and methods":
        st.markdown("#### What is running on this computer")
        st.caption("Heavy libraries are optional. If one is missing, a simpler method takes over so the app still works.")
        st.markdown("\n".join(["| Component | Active method |", "|---|---|"] + [f"| {name} | `{value}` |" for name, value in backends.items()]))
        st.markdown(MODELS)

    elif section == "Metrics":
        st.markdown(METRICS)

    else:
        st.markdown(GLOSSARY)
