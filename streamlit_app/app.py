"""Apple Watch Health Intelligence Platform — Streamlit dashboard.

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
from rag.retrieval.health_rag import HealthRAGEngine
from streamlit_app.watch_catalog import FEATURE_CATALOG, WATCH_TAGLINES, WATCH_VISUALS, features_for_model, watch_svg

st.set_page_config(page_title="Apple Watch Health Intelligence Platform", page_icon="⌚", layout="wide")


@st.cache_data
def _load_tables_cached(user_id: str):
    return get_user_tables(user_id)


@st.cache_resource
def _rag_engine():
    return HealthRAGEngine()


@st.cache_resource
def _router():
    return HealthCoachRouter()


def _build_state(user_id: str):
    profile = get_user_profile(user_id)
    tables = _load_tables_cached(user_id)
    user_state = build_user_state(user_id, profile, tables["heart_vitals"], tables["sleep_records"], tables["activity_records"])
    return profile, tables, user_state


# ---------------------------------------------------------------- sidebar
st.sidebar.title("⌚ Apple Watch Intelligence")
all_users = list_user_ids()
selected_user = st.sidebar.selectbox("Active user profile", all_users)
profile, tables, user_state = _build_state(selected_user)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**{profile['name']}** · {int(profile['age'])}y · {profile['sex']}")
st.sidebar.markdown(f"Device: **{profile['device_model']}**")
st.sidebar.markdown(f"Goal: `{profile['primary_goal']}`")
st.sidebar.caption(user_state.to_grounded_context())

st.title("Apple Watch Health Intelligence Platform")
st.caption("ML/DL forecasting · NLP · RAG · knowledge graph · agentic AI · AWS MLOps — all driven by the selected user above.")

tabs = st.tabs(["⌚ Watch Models", "📊 Snapshot", "📈 Forecasting", "❤️ Cardiac & Anomalies", "📝 NLP Journal", "🔎 RAG Q&A", "🤖 AI Agents", "🕸️ Knowledge Graph", "⚙️ MLOps"])

# ----------------------------------------------------------- Watch Models
with tabs[0]:
    st.subheader("Choose a model to explore its features")
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = "Apple Watch Series 12"
    if "selected_feature" not in st.session_state:
        st.session_state.selected_feature = None

    cols = st.columns(3)
    for col, model in zip(cols, WATCH_VISUALS.keys()):
        with col:
            st.markdown(watch_svg(model), unsafe_allow_html=True)
            st.markdown(f"**{model}**  \n{WATCH_VISUALS[model]['price']}")
            st.caption(WATCH_TAGLINES[model])
            if st.button("View features", key=f"select_{model}", width="stretch"):
                st.session_state.selected_model = model
                st.session_state.selected_feature = None

    chosen = st.session_state.selected_model
    st.markdown("---")
    st.markdown(f"### Features on **{chosen}**")
    available = features_for_model(chosen)
    all_feature_keys = list(FEATURE_CATALOG.keys())

    n_cols = 4
    grid = st.columns(n_cols)
    for i, fkey in enumerate(all_feature_keys):
        meta = FEATURE_CATALOG[fkey]
        is_available = fkey in available
        with grid[i % n_cols]:
            label = f"{meta['icon']} {meta['label']}" + ("" if is_available else " 🚫")
            if st.button(label, key=f"feat_{chosen}_{fkey}", width="stretch", disabled=not is_available):
                st.session_state.selected_feature = fkey

    if st.session_state.selected_feature:
        meta = FEATURE_CATALOG[st.session_state.selected_feature]
        st.info(f"**{meta['icon']} {meta['label']}**  ·  *{meta['category']}*\n\n{meta['nature']}")
    else:
        st.caption("Click any feature above (grey with 🚫 = not supported on this model) to see what it senses and how it works.")

# ----------------------------------------------------------------- Snapshot
with tabs[1]:
    st.subheader(f"{selected_user} — current snapshot")
    scorer = ReadinessScoringModel()
    sl, hv, ac = tables["sleep_records"].sort_values("sleep_date"), tables["heart_vitals"].sort_values("timestamp"), tables["activity_records"].sort_values("activity_date")

    readiness = scorer.score(
        sleep_score=float(sl["sleep_score"].iloc[-1]), hrv_today=float(hv["hrv_sdnn_ms"].iloc[-1]),
        hrv_baseline=float(hv["hrv_sdnn_ms"].tail(30).mean()), rhr_today=float(hv["resting_hr_bpm"].iloc[-1]),
        rhr_baseline=float(hv["resting_hr_bpm"].tail(30).mean()), exercise_minutes_yesterday=float(ac["exercise_minutes"].iloc[-1]),
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Readiness", f"{readiness['readiness_score']}/10")
    c2.metric("Sleep score", f"{sl['sleep_score'].iloc[-1]:.0f}/100")
    c3.metric("Resting HR", f"{hv['resting_hr_bpm'].iloc[-1]:.0f} bpm")
    c4.metric("HRV (SDNN)", f"{hv['hrv_sdnn_ms'].iloc[-1]:.0f} ms")
    c5.metric("Steps today", f"{int(ac['steps'].iloc[-1]):,}")

    col_a, col_b = st.columns(2)
    col_a.line_chart(sl.set_index("sleep_date")[["sleep_score", "readiness_score"]].tail(30))
    col_b.line_chart(hv.set_index("timestamp")[["resting_hr_bpm", "hrv_sdnn_ms"]].tail(60))

    if not tables["safety_events"].empty:
        st.warning(f"⚠️ {len(tables['safety_events'])} safety event(s) on record: {tables['safety_events']['event_type'].value_counts().to_dict()}")

# --------------------------------------------------------------- Forecasting
with tabs[2]:
    st.subheader("Predictions & forecasting (classical + ML + deep learning)")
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

    if st.button("Run forecast ensemble (Holt-Winters + GBM + naive seasonal)"):
        result = ensemble_forecast(series, horizon=horizon)
        st.success(f"Best method: **{result['best_method']}**")
        future_idx = pd.date_range(series.index.max(), periods=horizon + 1, freq="D")[1:]
        plot_df = pd.DataFrame({name: pd.Series(vals, index=future_idx) for name, vals in result["forecasts"].items()})
        combined = pd.concat([series.rename("history").to_frame(), plot_df])
        st.line_chart(combined.tail(45))
        st.json(result["metrics"])

    st.markdown("---")
    st.markdown("**Deep learning: HRV multi-step forecast (PyTorch Transformer)**")
    if st.button("Train a quick PyTorch Transformer on this user's HR/HRV history"):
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
            st.success(f"Trained. Final MSE loss: {history['final_loss']:.3f}")
            st.line_chart(pd.Series(history["history"], name="training_loss"))

# --------------------------------------------------------- Cardiac & Anomalies
with tabs[3]:
    st.subheader("Cardiac agent: ECG, irregular rhythm, and ML/DL anomaly detection")
    agent = CardiacAgent()
    result = agent.respond(user_state, tables["heart_vitals"], tables["ecg_records"])
    tier_color = {"none": "green", "monitor": "blue", "clinical_follow_up": "orange", "urgent": "red"}[result["escalation_tier"]]
    st.markdown(f"**Escalation tier:** :{tier_color}[{result['escalation_tier'].upper()}]")
    st.write(result["recommendation"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Irregular rhythm alerts (14d)", result["irregular_rhythm_notifications_14d"])
    c2.metric("AFib classifications (recent)", result["afib_classifications_recent"])
    c3.metric("ML anomaly score", f"{result['anomaly_score']:.2f}")

    with st.expander("Retrieved clinical guidance (RAG)"):
        for g in result["guidance"]:
            st.markdown(f"- *{g.get('source','kb')}*: {g['text'][:300]}...")

    st.markdown("---")
    st.markdown("**IsolationForest anomaly scan over recent HR/HRV history**")
    hv_feats = tables["heart_vitals"].sort_values("timestamp")[["resting_hr_bpm", "hrv_sdnn_ms", "walking_hr_avg_bpm"]].dropna()
    if len(hv_feats) >= 15:
        detector = CardiacAnomalyDetector().fit(hv_feats.iloc[:-10])
        scored = detector.score(hv_feats.tail(10))
        st.dataframe(pd.concat([hv_feats.tail(10).reset_index(drop=True), scored.reset_index(drop=True)], axis=1))

# ------------------------------------------------------------------- NLP
with tabs[4]:
    st.subheader("NLP over journal entries: classification, NER, topic modeling")
    journal = tables["journal_entries"]
    if journal.empty:
        st.info("No journal entries logged for this user yet.")
    else:
        classifier, recognizer = JournalTextClassifier(), HealthEntityRecognizer()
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
    st.subheader("Ask a question — retrieval-augmented, grounded in this user's data")
    engine = _rag_engine()
    query = st.text_input("Your question", value="Why might my HRV be dropping and what should I do?")
    if st.button("Ask"):
        result = engine.answer(query, user_state.to_grounded_context())
        st.markdown(f"**Answer** _(backend: {result['backend']})_")
        st.write(result["answer"])
        with st.expander("Retrieved passages"):
            for r in result["retrieved"]:
                st.markdown(f"- *{r.get('source')}*: {r['text'][:400]}")

# ---------------------------------------------------------------- AI Agents
with tabs[6]:
    st.subheader("Agentic AI health coach — multi-step reasoning over the specialist agents")
    router = _router()
    message = st.text_input("Message the health coach", value="Should I train hard today or take it easy?")
    if st.button("Send"):
        route = router.route(message)
        st.caption(f"Router selected: **{route}**")
        kwargs = {
            "cardiac_agent": {"user_state": user_state, "heart_vitals": tables["heart_vitals"], "ecg": tables["ecg_records"]},
            "sleep_agent": {"user_state": user_state, "sleep_df": tables["sleep_records"]},
            "activity_agent": {"user_state": user_state, "activity_df": tables["activity_records"], "mobility_df": tables["mobility"]},
            "forecasting_agent": {"user_id": selected_user, "metric_series": pd.Series(tables["sleep_records"].sort_values("sleep_date")["sleep_score"].values)},
        }
        result = router.dispatch(message, **kwargs)
        st.json(result)

# ------------------------------------------------------------- Knowledge Graph
with tabs[7]:
    st.subheader("Health knowledge graph: entities, relationships, impact analysis")
    kg = HealthKnowledgeGraph().add_device_models()
    kg.add_knowledge_base_docs([p.name for p in Path("rag/knowledge_base").glob("*.md")])
    kg.add_users(pd.read_parquet(Path("data/sample/user_profiles.parquet")))

    st.write("Node counts by type:", kg.node_counts_by_kind())
    node_query = st.text_input("Impact analysis: start node", value="ecg")
    if st.button("Run impact analysis"):
        st.write(kg.impact_analysis(node_query, max_depth=2))

    search_term = st.text_input("Search nodes by keyword", value="hrv")
    if search_term:
        st.dataframe(pd.DataFrame(search_nodes(kg, search_term)))

# --------------------------------------------------------------------- MLOps
with tabs[8]:
    st.subheader("MLOps: model registry and data/model drift monitoring")
    registry = ModelRegistry()
    st.write("Registered model families:", list(registry._read_manifest()["models"].keys()) or "none yet — train a model in the Forecasting tab's pipeline run.")

    st.markdown("**Drift report: resting HR, reference window vs. most recent window**")
    hv_sorted = tables["heart_vitals"].sort_values("timestamp")["resting_hr_bpm"].values
    if len(hv_sorted) >= 20:
        split = len(hv_sorted) // 2
        report = drift_report({"resting_hr_bpm": hv_sorted[:split]}, {"resting_hr_bpm": hv_sorted[split:]})
        st.json(report)
    else:
        st.caption("Not enough history yet for a drift comparison.")
