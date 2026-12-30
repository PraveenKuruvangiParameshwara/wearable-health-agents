"""Wearable Health Agents — Streamlit dashboard.

Flow: pick a watch model (clickable card) -> browse its features (click
one for a plain-language explanation of its "nature") -> pick a user ->
every other tab (forecasting, anomaly detection, NLP, RAG, agents,
knowledge graph, MLOps) runs live against that user's generated data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.activity_agent.activity_agent import ActivityAgent
from agents.cardiac_agent.cardiac_agent import CardiacAgent
from agents.forecasting_agent.forecasting_agent import ForecastingAgent
from agents.orchestrator.health_coach_graph import HealthCoachRouter
from agents.sleep_agent.sleep_agent import SleepAgent
from config.settings import DEVICE_FEATURES
from ingestion.data_access import get_user_profile, get_user_tables, list_user_ids
from ingestion.data_quality import full_data_quality_report, quality_summary
from knowledge_graph.graph_builder import HealthKnowledgeGraph
from knowledge_graph.queries import find_path_explanation, search_nodes
from mlops.model_registry import ModelRegistry
from mlops.monitoring import drift_report
from models.forecasting.forecaster import ensemble_forecast
from models.ml.health_models import CardiacAnomalyDetector, ReadinessScoringModel
from models.user_representation.user_state_model import build_user_state
from nlp.ner import HealthEntityRecognizer
from nlp.text_classification import JournalTextClassifier
from nlp.topic_modeling import lda_topics
from evaluation.model_evaluation import evaluation_summary, run_full_evaluation
from evaluation.stress_test import run_stress_test
from rag.retrieval.health_rag import HealthRAGEngine
from streamlit_app.charts import apple_area_chart, apple_forecast_chart
from streamlit_app.how_it_works import render_how_it_works
from streamlit_app.icons import icon as render_icon
from streamlit_app.theme import badge, chat_icon_html, inject_global_css, metric_row, section_header
from streamlit_app.watch_catalog import FEATURE_CATALOG, WATCH_TAGLINES, WATCH_VISUALS, features_for_model, watch_svg

st.set_page_config(page_title="Wearable Health Agents", page_icon="⌚", layout="wide")
inject_global_css()


@st.cache_data
def _load_tables_cached(user_id: str):
    return get_user_tables(user_id)


@st.cache_resource
def _rag_engine():
    return HealthRAGEngine()


@st.cache_resource
def _router():
    return HealthCoachRouter()


@st.cache_resource
def _cardiac_agent():
    return CardiacAgent()


@st.cache_resource
def _nlp_classifier():
    return JournalTextClassifier()


@st.cache_resource
def _nlp_recognizer():
    return HealthEntityRecognizer()


@st.cache_resource
def _knowledge_graph():
    kg = HealthKnowledgeGraph().add_device_models()
    kg.add_knowledge_base_docs([p.name for p in Path("rag/knowledge_base").glob("*.md")])
    kg.add_users(pd.read_parquet(Path("data/sample/user_profiles.parquet")))
    return kg


def _build_state(user_id: str):
    profile = get_user_profile(user_id)
    tables = _load_tables_cached(user_id)
    user_state = build_user_state(user_id, profile, tables["heart_vitals"], tables["sleep_records"], tables["activity_records"])
    return profile, tables, user_state


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown('<div class="awhp-eyebrow">PLATFORM</div>', unsafe_allow_html=True)
st.sidebar.markdown("### ⌚ Watch Intelligence")
all_users = list_user_ids()
selected_user = st.sidebar.selectbox("Active user profile", all_users)
profile, tables, user_state = _build_state(selected_user)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**{profile['name']}**  ·  {int(profile['age'])}y  ·  {profile['sex'].capitalize()}")
st.sidebar.markdown(f"{badge(profile['device_model'], 'blue', icon='watch')}", unsafe_allow_html=True)
st.sidebar.markdown(f"**Goal**  ·  {profile['primary_goal'].replace('_', ' ').title()}")
st.sidebar.markdown("---")
st.sidebar.caption("Grounded context (fed to every agent & prompt):")
st.sidebar.caption(user_state.to_grounded_context())

section_header(
    "Wearable Health Agents",
    subtitle="ML/DL forecasting · NLP · RAG · knowledge graph · agentic AI · AWS MLOps — all driven by the selected user in the sidebar.",
    eyebrow="⌚ WEARABLE HEALTH",
)

how_tab, *tabs = st.tabs(["📘 How It Works", "⌚ Watch Models", "📊 Snapshot", "📈 Forecasting", "❤️ Cardiac & Anomalies", "📝 NLP Journal", "🔎 RAG Q&A", "🤖 AI Agents", "🕸️ Knowledge Graph", "⚙️ MLOps", "🧪 Evaluation & Stress Test"])

# ----------------------------------------------------------- How It Works
with how_tab:
    rag = _rag_engine()
    fallback_index = getattr(rag, "_fallback_index", None)
    render_how_it_works({
        "Document search (RAG)": rag.backend + (f" ({fallback_index.backend})" if fallback_index else ""),
        "Journal classifier": _nlp_classifier().backend,
        "Entity recognition": _nlp_recognizer().backend,
        "Agent router": "LangGraph" if _router()._graph is not None else "plain Python",
        "Answer writing": "extractive (no language model)",
    })

# ----------------------------------------------------------- Watch Models
with tabs[0]:
    section_header("Choose a model", "Click a card, then click a feature to see what it senses and how it works.")
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = "Apple Watch Series 12"
    if "selected_feature" not in st.session_state:
        st.session_state.selected_feature = None

    cols = st.columns(3)
    for col, model in zip(cols, WATCH_VISUALS.keys()):
        v = WATCH_VISUALS[model]
        is_chosen = st.session_state.selected_model == model
        with col:
            st.markdown(watch_svg(model), unsafe_allow_html=True)
            st.markdown(f"**{model}**")
            st.markdown(f"{badge(v['price'], 'green')} {badge(v['material'], 'gray')}", unsafe_allow_html=True)
            st.caption(WATCH_TAGLINES[model])
            if st.button("Selected ✓" if is_chosen else "View features", key=f"select_{model}", width="stretch", type="primary" if is_chosen else "secondary"):
                st.session_state.selected_model = model
                st.session_state.selected_feature = None

    chosen = st.session_state.selected_model
    st.divider()
    section_header(f"Features on {chosen}", eyebrow="FEATURE EXPLORER")
    available = features_for_model(chosen)
    all_feature_keys = list(FEATURE_CATALOG.keys())

    n_cols = 4
    grid = st.columns(n_cols)
    for i, fkey in enumerate(all_feature_keys):
        meta = FEATURE_CATALOG[fkey]
        is_available = fkey in available
        with grid[i % n_cols]:
            label = f"{meta['icon']} {meta['label']}" + ("" if is_available else " 🚫")
            is_active = st.session_state.selected_feature == fkey
            if st.button(label, key=f"feat_{chosen}_{fkey}", width="stretch", disabled=not is_available, type="primary" if is_active else "secondary"):
                st.session_state.selected_feature = fkey

    if st.session_state.selected_feature:
        meta = FEATURE_CATALOG[st.session_state.selected_feature]
        # Single line, deliberately: Markdown treats 4+ leading spaces as a
        # literal code block, which would print this HTML as text.
        st.markdown(
            f'<div class="awhp-card" style="--tone:#0A84FF;max-width:720px;">'
            f'<div style="font-size:1rem;font-weight:700;margin-bottom:2px;">{meta["icon"]} {meta["label"]}</div>'
            f'<div class="awhp-card-sub" style="margin-bottom:10px;">{meta["category"]}</div>'
            f'<div style="color:var(--awhp-label);font-size:0.92rem;line-height:1.5;">{meta["nature"]}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.caption("Click any feature above (dimmed with 🚫 = not supported on this model) to see what it senses and how it works.")

# ----------------------------------------------------------------- Snapshot
with tabs[1]:
    section_header(f"{profile['name']} — today", "Live readiness composite plus the vitals it's built from.", eyebrow="SNAPSHOT")
    scorer = ReadinessScoringModel()
    sl, hv, ac = tables["sleep_records"].sort_values("sleep_date"), tables["heart_vitals"].sort_values("timestamp"), tables["activity_records"].sort_values("activity_date")

    readiness = scorer.score(
        sleep_score=float(sl["sleep_score"].iloc[-1]), hrv_today=float(hv["hrv_sdnn_ms"].iloc[-1]),
        hrv_baseline=float(hv["hrv_sdnn_ms"].tail(30).mean()), rhr_today=float(hv["resting_hr_bpm"].iloc[-1]),
        rhr_baseline=float(hv["resting_hr_bpm"].tail(30).mean()), exercise_minutes_yesterday=float(ac["exercise_minutes"].iloc[-1]),
    )
    readiness_tone = "green" if readiness["readiness_score"] >= 6.5 else "orange" if readiness["readiness_score"] >= 4 else "red"
    metric_row([
        {"icon": "bolt", "value": f"{readiness['readiness_score']}/10", "label": "Readiness", "tone": readiness_tone},
        {"icon": "moon", "value": f"{sl['sleep_score'].iloc[-1]:.0f}", "label": "Sleep score", "tone": "indigo"},
        {"icon": "heart", "value": f"{hv['resting_hr_bpm'].iloc[-1]:.0f}", "label": "Resting HR (bpm)", "tone": "red"},
        {"icon": "waveform", "value": f"{hv['hrv_sdnn_ms'].iloc[-1]:.0f}", "label": "HRV · SDNN (ms)", "tone": "teal"},
        {"icon": "footprints", "value": f"{int(ac['steps'].iloc[-1]):,}", "label": "Steps today", "tone": "green"},
    ])

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Sleep & readiness — 30 days**")
        sleep_df = sl.tail(30)[["sleep_date", "sleep_score", "readiness_score"]].assign(readiness_score=lambda d: d["readiness_score"] * 10)
        st.altair_chart(
            apple_area_chart(sleep_df, "sleep_date", [
                {"col": "sleep_score", "color": "#5856D6", "label": "Sleep score"},
                {"col": "readiness_score", "color": "#2FA84F", "label": "Readiness ×10"},
            ]),
            width="stretch",
        )
    with col_b:
        st.markdown("**Resting HR & HRV — 60 days**")
        hr_df = hv.tail(60)[["timestamp", "resting_hr_bpm", "hrv_sdnn_ms"]]
        st.altair_chart(
            apple_area_chart(hr_df, "timestamp", [
                {"col": "resting_hr_bpm", "color": "#FF3B30", "label": "Resting HR (bpm)"},
                {"col": "hrv_sdnn_ms", "color": "#30B0C7", "label": "HRV · SDNN (ms)"},
            ]),
            width="stretch",
        )

    if not tables["safety_events"].empty:
        st.warning(f"⚠️ {len(tables['safety_events'])} safety event(s) on record: {tables['safety_events']['event_type'].value_counts().to_dict()}")

# --------------------------------------------------------------- Forecasting
with tabs[2]:
    section_header("Predictions & forecasting", "Classical, ML, and deep-learning methods — walk-forward evaluated.", eyebrow="MODELING")
    metric_map = {
        "Sleep score": (tables["sleep_records"].sort_values("sleep_date"), "sleep_date", "sleep_score"),
        "Readiness score": (tables["sleep_records"].sort_values("sleep_date"), "sleep_date", "readiness_score"),
        "Resting heart rate": (tables["heart_vitals"].sort_values("timestamp"), "timestamp", "resting_hr_bpm"),
        "HRV (SDNN)": (tables["heart_vitals"].sort_values("timestamp"), "timestamp", "hrv_sdnn_ms"),
        "Daily steps": (tables["activity_records"].sort_values("activity_date"), "activity_date", "steps"),
    }
    metric_choice = st.selectbox("Metric to forecast", list(metric_map.keys()))
    horizon = st.slider("Forecast horizon (days)", 3, 14, 7)

    df, date_col, value_col = metric_map[metric_choice]
    series = pd.Series(df[value_col].values, index=pd.to_datetime(df[date_col]))

    if st.button("Run forecast ensemble (Holt-Winters + GBM + naive seasonal)", type="primary"):
        result = ensemble_forecast(series, horizon=horizon)
        st.markdown(badge(f"Best method · {result['best_method'].replace('_', ' ').title()}", "green", icon="shield_check"), unsafe_allow_html=True)
        st.altair_chart(apple_forecast_chart(series.tail(30), result["forecasts"], result["best_method"]), width="stretch")
        st.json(result["metrics"])

    st.divider()
    st.markdown("**Deep learning: HRV multi-step forecast (PyTorch Transformer)**")
    if st.button("Train a quick PyTorch Transformer on this user's HR/HRV history", type="primary"):
        from models.deep_learning.pytorch_models import HRVTransformerForecaster, train_regression_model

        feat_df = pd.DataFrame({
            "rhr": hv["resting_hr_bpm"].values, "hrv": hv["hrv_sdnn_ms"].values,
            "sleep": np.interp(np.arange(len(hv)), np.arange(len(sl)), sl["sleep_score"].values) if len(sl) else np.zeros(len(hv)),
            "ex_min": 20.0,
        })
        seq_len, horizon_dl = 14, 3
        X, y = [], []
        vals = feat_df.values
        for i in range(seq_len, len(vals) - horizon_dl):
            X.append(vals[i - seq_len : i])
            y.append(vals[i : i + horizon_dl, 1])
        if len(X) < 5:
            st.warning("Not enough history for this user to train the sequence model yet.")
        else:
            model = HRVTransformerForecaster(input_dim=feat_df.shape[1], horizon=horizon_dl)
            history = train_regression_model(model, np.array(X), np.array(y), epochs=15)
            st.markdown(badge(f"Trained · final MSE loss {history['final_loss']:.3f}", "blue", icon="sparkles"), unsafe_allow_html=True)
            loss_df = pd.DataFrame({"epoch": range(1, len(history["history"]) + 1), "loss": history["history"]})
            st.altair_chart(
                apple_area_chart(loss_df, "epoch", [{"col": "loss", "color": "#0066CC", "label": "Training loss"}], height=200, temporal=False),
                width="stretch",
            )

# --------------------------------------------------------- Cardiac & Anomalies
with tabs[3]:
    section_header("Cardiac agent", "ECG, irregular rhythm, and ML/DL anomaly detection, reasoned through step by step.", eyebrow="HEART & VITALS")
    agent = _cardiac_agent()
    result = agent.respond(user_state, tables["heart_vitals"], tables["ecg_records"])
    tier_tone = {"none": "green", "monitor": "blue", "clinical_follow_up": "orange", "urgent": "red"}[result["escalation_tier"]]
    tier_icon = "shield_check" if result["escalation_tier"] == "none" else "triangle_alert"
    st.markdown(badge(f"Escalation tier · {result['escalation_tier'].upper()}", tier_tone, icon=tier_icon), unsafe_allow_html=True)
    st.write(result["recommendation"])
    metric_row([
        {"icon": "waveform", "value": str(result["irregular_rhythm_notifications_14d"]), "label": "Irregular rhythm alerts (14d)", "tone": "orange"},
        {"icon": "heart", "value": str(result["afib_classifications_recent"]), "label": "AFib classifications (recent)", "tone": "red"},
        {"icon": "robot", "value": f"{result['anomaly_score']:.2f}", "label": "ML anomaly score", "tone": "purple"},
    ])

    with st.expander("Retrieved clinical guidance (RAG)"):
        for g in result["guidance"]:
            st.markdown(f"- *{g.get('source','kb')}*: {g['text'][:300]}...")

    st.divider()
    st.markdown("**IsolationForest anomaly scan over recent HR/HRV history**")
    hv_feats = tables["heart_vitals"].sort_values("timestamp")[["resting_hr_bpm", "hrv_sdnn_ms", "walking_hr_avg_bpm"]].dropna()
    if len(hv_feats) >= 15:
        detector = CardiacAnomalyDetector().fit(hv_feats.iloc[:-10])
        scored = detector.score(hv_feats.tail(10))
        st.dataframe(pd.concat([hv_feats.tail(10).reset_index(drop=True), scored.reset_index(drop=True)], axis=1))

# ------------------------------------------------------------------- NLP
with tabs[4]:
    section_header("NLP over journal entries", "Text classification, named-entity recognition, and topic modeling.", eyebrow="LANGUAGE")
    journal = tables["journal_entries"]
    if journal.empty:
        st.info("No journal entries logged for this user yet.")
    else:
        classifier, recognizer = _nlp_classifier(), _nlp_recognizer()
        rows = []
        for _, r in journal.tail(15).iterrows():
            cls = classifier.classify(r["text"])
            ents = recognizer.extract(r["text"])
            rows.append({"text": r["text"], "label": cls.label, "confidence": round(cls.score, 2), "entities": ", ".join(f"{e.text}[{e.label}]" for e in ents[:4])})
        st.dataframe(pd.DataFrame(rows), width="stretch")
        st.caption(f"Classifier backend: {classifier.backend} · NER backend: {recognizer.backend}")

        if len(journal) >= 4:
            topics = lda_topics(journal["text"].tolist(), n_topics=min(3, len(journal)))
            st.markdown("**Topics discovered (LDA):**")
            for name, words in topics["topics"].items():
                st.write(f"- **{name}**: {', '.join(words)}")

# ------------------------------------------------------------------- RAG
with tabs[5]:
    section_header("Ask a question", "Retrieval-augmented, grounded in this user's own data.", eyebrow="RAG")
    engine = _rag_engine()

    if "rag_chat" not in st.session_state:
        st.session_state.rag_chat = []

    for turn in st.session_state.rag_chat:
        with st.chat_message(turn["role"], avatar=turn["avatar"]):
            if turn["role"] == "assistant":
                st.caption(f"backend · {turn['backend']}")
            st.markdown(turn["content"])
            if turn.get("retrieved"):
                with st.expander(f"Retrieved passages ({len(turn['retrieved'])})"):
                    for r in turn["retrieved"]:
                        st.markdown(f"- *{r.get('source')}*: {r['text'][:400]}")

    if not st.session_state.rag_chat:
        st.caption("Try: “Why might my HRV be dropping and what should I do?”")

    rag_prompt = st.chat_input("Ask about your sleep, heart, or activity data…", key="rag_chat_input")
    if rag_prompt:
        st.session_state.rag_chat.append({"role": "user", "content": rag_prompt, "avatar": "🙂"})
        with st.chat_message("user", avatar="🙂"):
            st.markdown(rag_prompt)

        result = engine.answer(rag_prompt, user_state.to_grounded_context())
        with st.chat_message("assistant", avatar="🔎"):
            st.caption(f"backend · {result['backend']}")
            st.markdown(result["answer"])
            if result["retrieved"]:
                with st.expander(f"Retrieved passages ({len(result['retrieved'])})"):
                    for r in result["retrieved"]:
                        st.markdown(f"- *{r.get('source')}*: {r['text'][:400]}")

        st.session_state.rag_chat.append(
            {"role": "assistant", "content": result["answer"], "avatar": "🔎", "backend": result["backend"], "retrieved": result["retrieved"]}
        )

# ---------------------------------------------------------------- AI Agents
AGENT_META = {
    "cardiac_agent": {"avatar": "🫀", "label": "Cardiac Agent", "tone": "red", "icon": "stethoscope"},
    "sleep_agent": {"avatar": "🌙", "label": "Sleep Agent", "tone": "indigo", "icon": "moon"},
    "activity_agent": {"avatar": "🏃", "label": "Activity Agent", "tone": "green", "icon": "footprints"},
    "forecasting_agent": {"avatar": "📈", "label": "Forecasting Agent", "tone": "blue", "icon": "waveform"},
    "safety_guardrail": {"avatar": "🚨", "label": "Safety Guardrail", "tone": "red", "icon": "triangle_alert"},
}


def _render_agent_turn(result: dict) -> None:
    meta = AGENT_META.get(result.get("agent"), AGENT_META["cardiac_agent"])
    consulted = result.get("agents_consulted") or []
    badges = [badge(meta["label"], meta["tone"], icon=meta["icon"])] + [
        badge(AGENT_META[a]["label"], AGENT_META[a]["tone"], icon=AGENT_META[a]["icon"]) for a in consulted[1:] if a in AGENT_META
    ]
    st.markdown(" ".join(badges), unsafe_allow_html=True)
    if result.get("agent") == "safety_guardrail":
        st.error(result["recommendation"])
    elif result.get("error"):
        st.warning(result["error"])
    elif result.get("summary"):
        st.markdown(f"**{result['summary']}**")
    elif result.get("recommendation"):
        st.markdown(f"**{result['recommendation']}**")
    elif result.get("explanation"):
        st.markdown(f"**{result.get('best_method', '').replace('_', ' ').title()}** {result['explanation']}")

    if result.get("coach_answer"):
        st.info(result["coach_answer"])
        used = [t["tool"] for t in result.get("tool_trace", [])]
        if used:
            st.caption("AI coach looked up: " + ", ".join(used))
    elif result.get("coach_error"):
        st.caption("AI coach unavailable this turn — showing specialist-agent output only.")

    hidden = {"agent", "recommendation", "routed_from_message", "guidance", "coach_answer", "coach_error", "tool_trace", "agents_consulted", "secondary_errors", "forecast", "all_forecasts", "metrics", "error", "explanation"}
    simple_fields = {k: v for k, v in result.items() if k not in hidden and not isinstance(v, (list, dict))}
    if simple_fields:
        st.caption("  ·  ".join(f"{k.replace('_', ' ')}: {v}" for k, v in simple_fields.items()))
    if (result.get("safety") or {}).get("flags"):
        st.warning("Wording flagged for review: " + ", ".join(sorted({f["flag"].replace("_", " ") for f in result["safety"]["flags"]})))
    if (result.get("safety") or {}).get("disclaimer"):
        st.caption(result["safety"]["disclaimer"])
    with st.expander("Full agent output"):
        st.json(result)


with tabs[6]:
    section_header("Agentic AI health coach", "Multi-step reasoning, routed to the right specialist agent.", eyebrow="AGENTS")
    router = _router()

    if "agent_chat" not in st.session_state:
        st.session_state.agent_chat = []

    for turn in st.session_state.agent_chat:
        with st.chat_message(turn["role"], avatar=turn["avatar"]):
            if turn["role"] == "user":
                st.markdown(turn["content"])
            else:
                _render_agent_turn(turn["result"])

    if not st.session_state.agent_chat:
        st.caption("Try: “Should I train hard today or take it easy?”, “How's my heart rhythm looking?”, “Forecast my sleep score”.")

    agent_prompt = st.chat_input("Message the health coach…", key="agent_chat_input")
    if agent_prompt:
        st.session_state.agent_chat.append({"role": "user", "content": agent_prompt, "avatar": "🙂"})
        with st.chat_message("user", avatar="🙂"):
            st.markdown(agent_prompt)

        kwargs = {
            "cardiac_agent": {"user_state": user_state, "heart_vitals": tables["heart_vitals"], "ecg": tables["ecg_records"]},
            "sleep_agent": {"user_state": user_state, "sleep_df": tables["sleep_records"]},
            "activity_agent": {"user_state": user_state, "activity_df": tables["activity_records"], "mobility_df": tables["mobility"]},
            "forecasting_agent": {"user_id": selected_user, "metric_series": pd.Series(tables["sleep_records"].sort_values("sleep_date")["sleep_score"].values)},
        }
        result = router.dispatch(agent_prompt, **kwargs)
        meta = AGENT_META.get(result.get("agent"), AGENT_META["cardiac_agent"])
        with st.chat_message("assistant", avatar=meta["avatar"]):
            _render_agent_turn(result)
        st.session_state.agent_chat.append({"role": "assistant", "result": result, "avatar": meta["avatar"]})

# ------------------------------------------------------------- Knowledge Graph
with tabs[7]:
    section_header("Health knowledge graph", "Entities, relationships, and impact analysis across the platform.", eyebrow="GRAPH")
    kg = _knowledge_graph()

    kind_tones = {"Device": "blue", "Feature": "teal", "User": "green", "Goal": "orange", "Condition": "red", "KnowledgeDoc": "indigo"}
    metric_row([
        {"icon": "graph", "value": str(count), "label": kind, "tone": kind_tones.get(kind, "gray")}
        for kind, count in kg.node_counts_by_kind().items()
    ])
    node_query = st.text_input("Impact analysis: start node", value="ecg")
    if st.button("Run impact analysis"):
        st.write(kg.impact_analysis(node_query, max_depth=2))

    search_term = st.text_input("Search nodes by keyword", value="hrv")
    if search_term:
        st.dataframe(pd.DataFrame(search_nodes(kg, search_term)))

# --------------------------------------------------------------------- MLOps
with tabs[8]:
    section_header("MLOps", "Data quality, model registry, and data/model drift monitoring.", eyebrow="OPERATIONS")

    st.markdown("**Data quality — profiled across every table for this user**")
    user_tables = {name: df for name, df in tables.items()}
    quality_report = full_data_quality_report(user_tables)
    q_summary = quality_summary(quality_report)
    metric_row([
        {"icon": "shield_check", "value": f"{q_summary['avg_completeness_pct']}%" if q_summary["avg_completeness_pct"] is not None else "—", "label": "Avg. completeness", "tone": "green"},
        {"icon": "box", "value": f"{q_summary['total_rows']:,}", "label": "Total rows profiled", "tone": "blue"},
        {"icon": "triangle_alert", "value": str(q_summary["total_numeric_outliers"]), "label": "Numeric outliers (IQR)", "tone": "orange"},
        {"icon": "layers", "value": str(q_summary["total_duplicate_rows"]), "label": "Duplicate rows", "tone": "gray"},
    ])
    st.dataframe(quality_report, width="stretch", hide_index=True)

    st.divider()
    st.markdown("**Model registry**")
    registry = ModelRegistry()
    registered = list(registry._read_manifest()["models"].keys())
    st.write(registered or "none yet — train a model in the Forecasting tab's pipeline run.")

    st.markdown("**Drift report: resting HR, reference window vs. most recent window**")
    hv_sorted = tables["heart_vitals"].sort_values("timestamp")["resting_hr_bpm"].values
    if len(hv_sorted) >= 20:
        split = len(hv_sorted) // 2
        report = drift_report({"resting_hr_bpm": hv_sorted[:split]}, {"resting_hr_bpm": hv_sorted[split:]})
        st.json(report)
    else:
        st.caption("Not enough history yet for a drift comparison.")

# ------------------------------------------------------ Evaluation & Stress Test
EVAL_CATEGORY_META = {
    "ML": {"icon": "gear", "label": "Classical ML"},
    "DL": {"icon": "robot", "label": "Deep Learning"},
    "Forecasting": {"icon": "waveform", "label": "Forecasting"},
    "NLP": {"icon": "search", "label": "NLP"},
    "RAG": {"icon": "layers", "label": "RAG"},
    "Graph": {"icon": "graph", "label": "Knowledge Graph"},
    "Statistics": {"icon": "box", "label": "Statistics"},
}

with tabs[9]:
    section_header(
        "Evaluation & stress test",
        "Every ML/DL/forecasting/NLP/RAG/graph component checked against an explicit pass/fail threshold, plus a full user × metric × agent sweep.",
        eyebrow="QUALITY ASSURANCE",
    )

    st.markdown("**Model evaluation suite**")
    st.caption(f"Runs against {profile['name']}'s data — every model gets a concrete metric and threshold, not just a smoke test.")
    if st.button("Run model evaluation suite", type="primary", key="run_eval_suite"):
        with st.spinner("Training, scoring, and checking every model…"):
            eval_results = run_full_evaluation(tables)
        st.session_state["eval_results"] = eval_results

    if "eval_results" in st.session_state:
        eval_results = st.session_state["eval_results"]
        summary = evaluation_summary(eval_results)
        overall_tone = "green" if summary["pass_rate"] >= 0.8 else "orange" if summary["pass_rate"] >= 0.5 else "red"
        metric_row([
            {"icon": "shield_check", "value": f"{summary['pass_rate']:.0%}", "label": "Overall pass rate", "tone": overall_tone},
            {"icon": "box", "value": str(summary["total"]), "label": "Checks run", "tone": "blue"},
            {"icon": "shield_check", "value": str(summary["passed"]), "label": "Passed", "tone": "green"},
            {"icon": "triangle_alert", "value": str(summary["failed"]), "label": "Failed / inconclusive", "tone": "red"},
        ])

        by_category: dict[str, list] = {}
        for r in eval_results:
            by_category.setdefault(r.category, []).append(r)

        for category, items in by_category.items():
            meta = EVAL_CATEGORY_META.get(category, {"icon": "box", "label": category})
            st.markdown(f"**{meta['label']}**")
            metric_row([
                {
                    "icon": meta["icon"],
                    "value": str(r.value),
                    "label": f"{r.model} · {r.metric}",
                    "tone": "green" if r.passed else "red",
                    "sub": f"{r.threshold} · {'PASS' if r.passed else 'FAIL'}" + (f" — {r.note}" if r.note else ""),
                }
                for r in items
            ])
    else:
        st.caption("No evaluation run yet this session — click the button above.")

    st.divider()
    st.markdown("**Stress test — every user × every forecastable metric × every agent message**")
    st.caption("Correctness and latency under the full real-data matrix (10 users × 5 metrics × 1 cardiac check × 4 agent prompts × 1 RAG query = 110 operations).")
    if st.button("Run stress test (all users)", type="primary", key="run_stress_test"):
        with st.spinner("Sweeping every user, metric, and agent…"):
            stress_outcome = run_stress_test(router=_router(), rag_engine=_rag_engine())
        st.session_state["stress_outcome"] = stress_outcome

    if "stress_outcome" in st.session_state:
        stress_summary = st.session_state["stress_outcome"]["summary"]
        stress_tone = "green" if stress_summary["success_rate"] == 1.0 else "red"
        metric_row([
            {"icon": "box", "value": str(stress_summary["total_ops"]), "label": "Operations run", "tone": "blue"},
            {"icon": "shield_check", "value": f"{stress_summary['success_rate']:.0%}", "label": "Success rate", "tone": stress_tone},
            {"icon": "waveform", "value": f"{stress_summary['p50_latency_ms']:.0f} ms", "label": "p50 latency", "tone": "teal"},
            {"icon": "triangle_alert", "value": f"{stress_summary['p95_latency_ms']:.0f} ms", "label": "p95 latency", "tone": "orange"},
        ])
        failures = st.session_state["stress_outcome"]["results"]
        failures = failures[~failures["ok"]]
        if len(failures):
            st.error(f"{len(failures)} operation(s) failed:")
            st.dataframe(failures, width="stretch", hide_index=True)
        else:
            st.markdown(badge("No failures across the full matrix", "green", icon="shield_check"), unsafe_allow_html=True)
    else:
        st.caption("No stress test run yet this session — click the button above (takes roughly a minute).")
