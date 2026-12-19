"""Full model evaluation suite: every ML, DL, forecasting, NLP, RAG, and
knowledge-graph component in the platform, each checked against an
explicit pass/fail threshold — so "are the models still performing as
expected" is a single function call instead of reading logs by hand.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from knowledge_graph.graph_builder import HealthKnowledgeGraph
from models.forecasting.forecaster import ensemble_forecast
from models.ml.health_models import ArrhythmiaRiskClassifier, CardiacAnomalyDetector, ReadinessScoringModel, SleepScoreForecaster
from nlp.ner import HealthEntityRecognizer
from nlp.text_classification import JournalTextClassifier
from pipelines.evaluation.statistics import welch_t_test
from pipelines.feature_engineering.feature_engineer import build_training_frame
from rag.retrieval.health_rag import HealthRAGEngine


@dataclass
class EvalResult:
    category: str
    model: str
    metric: str
    value: float | str
    threshold: str
    passed: bool
    note: str = ""


def _check(category: str, model: str, metric: str, value: float, threshold: float, comparison: str, note: str = "") -> EvalResult:
    if isinstance(value, float) and np.isnan(value):
        return EvalResult(category, model, metric, "n/a", f"{comparison} {threshold}", False, note or "insufficient data")
    passed = value <= threshold if comparison == "<=" else value >= threshold
    return EvalResult(category, model, metric, round(float(value), 4), f"{comparison} {threshold}", bool(passed), note)


# ----------------------------------------------------------------- ML
def eval_sleep_forecaster(tables: dict[str, pd.DataFrame]) -> EvalResult:
    X, y = build_training_frame(tables["heart_vitals"], tables["sleep_records"], tables["activity_records"], target_col="sleep_score")
    model = SleepScoreForecaster()
    metrics = model.fit(X.drop(columns=["user_id", "day"]), y)
    return _check("ML", "SleepScoreForecaster (GBM)", "MAE", metrics["mae"], 15.0, "<=", "sleep_score is 0-100 scale")


def eval_arrhythmia_classifier(heart_vitals: pd.DataFrame) -> EvalResult:
    feats = heart_vitals[["resting_hr_bpm", "hrv_sdnn_ms", "walking_hr_avg_bpm"]].dropna()
    y = heart_vitals.loc[feats.index, "irregular_rhythm_notification"].astype(int)
    if y.sum() < 5:
        return EvalResult("ML", "ArrhythmiaRiskClassifier (RandomForest)", "AUC", "n/a", ">= 0.55", False, "too few positive examples in this slice")
    model = ArrhythmiaRiskClassifier()
    metrics = model.fit(feats, y)
    return _check("ML", "ArrhythmiaRiskClassifier (RandomForest)", "AUC", metrics["auc"], 0.55, ">=")


def eval_cardiac_anomaly_detector(heart_vitals: pd.DataFrame) -> EvalResult:
    feats = heart_vitals[["resting_hr_bpm", "hrv_sdnn_ms", "walking_hr_avg_bpm"]].dropna()
    detector = CardiacAnomalyDetector(contamination=0.05).fit(feats)
    rate = float(detector.score(feats)["is_anomaly"].mean())
    passed = 0.0 <= rate <= 0.15
    return EvalResult("ML", "CardiacAnomalyDetector (IsolationForest)", "detected anomaly rate", round(rate, 4), "<= 0.15 (contamination=0.05)", passed)


def eval_readiness_scoring_model() -> EvalResult:
    scorer = ReadinessScoringModel()
    rng = np.random.default_rng(0)
    scores = [
        scorer.score(
            sleep_score=float(rng.uniform(20, 100)), hrv_today=float(rng.uniform(15, 70)), hrv_baseline=float(rng.uniform(15, 70)),
            rhr_today=float(rng.uniform(45, 90)), rhr_baseline=float(rng.uniform(45, 90)), exercise_minutes_yesterday=float(rng.uniform(0, 90)),
        )["readiness_score"]
        for _ in range(200)
    ]
    in_bounds = all(0 <= s <= 10 for s in scores)
    return EvalResult("ML", "ReadinessScoringModel", "scores within [0,10] over 200 samples", "pass" if in_bounds else "fail", "all in [0,10]", in_bounds)


# ----------------------------------------------------------------- DL
def _synthetic_sleep_stage_sequences(n_samples: int = 160, seq_len: int = 20, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Four separable synthetic classes (Awake/REM/Core/Deep) purely so
    the BiLSTM below has a learnable signal to evaluate against — the
    production model trains on real per-epoch HealthKit features.
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i in range(n_samples):
        label = i % 4
        t = np.linspace(0, 4 * np.pi, seq_len)
        if label == 0:  # Awake: high variance, no pattern
            seq = rng.normal(0, 1.8, size=(seq_len, 4))
        elif label == 1:  # REM: mid-frequency oscillation
            seq = np.stack([np.sin(t * 1.5 + c) for c in range(4)], axis=1) + rng.normal(0, 0.2, size=(seq_len, 4))
        elif label == 2:  # Core: low-amplitude steady
            seq = 0.3 * np.stack([np.sin(t * 0.4 + c) for c in range(4)], axis=1) + rng.normal(0, 0.15, size=(seq_len, 4))
        else:  # Deep: near-flat, very low amplitude
            seq = rng.normal(0, 0.08, size=(seq_len, 4))
        X.append(seq)
        y.append(label)
    return np.array(X), np.array(y)


def eval_sleep_stage_bilstm() -> EvalResult:
    from models.deep_learning.pytorch_models import SleepStageBiLSTM, train_classification_model

    X, y = _synthetic_sleep_stage_sequences()
    model = SleepStageBiLSTM(input_dim=4, n_classes=4)
    history = train_classification_model(model, X, y, epochs=12, lr=2e-3)
    return _check("DL", "SleepStageBiLSTM (PyTorch, BiLSTM+Attention)", "train accuracy", history["final"]["acc"], 0.6, ">=", "4-class separable synthetic sequences")


def eval_hrv_transformer_forecaster(heart_vitals: pd.DataFrame, sleep_records: pd.DataFrame) -> EvalResult:
    from models.deep_learning.pytorch_models import HRVTransformerForecaster, train_regression_model

    hv = heart_vitals.sort_values("timestamp")
    sl = sleep_records.sort_values("sleep_date")
    if len(hv) < 40:
        return EvalResult("DL", "HRVTransformerForecaster (PyTorch Transformer)", "loss improved", "n/a", "final <= initial", False, "insufficient history")

    feat_df = pd.DataFrame({
        "rhr": hv["resting_hr_bpm"].values, "hrv": hv["hrv_sdnn_ms"].values,
        "sleep": np.interp(np.arange(len(hv)), np.arange(len(sl)), sl["sleep_score"].values) if len(sl) else np.zeros(len(hv)),
        "ex_min": 20.0,
    })
    seq_len, horizon = 14, 3
    vals = feat_df.values
    X = [vals[i - seq_len : i] for i in range(seq_len, len(vals) - horizon)]
    y = [vals[i : i + horizon, 1] for i in range(seq_len, len(vals) - horizon)]
    model = HRVTransformerForecaster(input_dim=feat_df.shape[1], horizon=horizon)
    history = train_regression_model(model, np.array(X), np.array(y), epochs=15)
    improved = history["history"][-1] <= history["history"][0]
    return EvalResult("DL", "HRVTransformerForecaster (PyTorch Transformer)", "loss improved over training", f"{history['history'][0]:.2f} -> {history['history'][-1]:.2f}", "final <= initial", improved)


def eval_vitals_autoencoder() -> EvalResult:
    from models.deep_learning.tensorflow_models import VitalsAnomalyAutoencoder

    rng = np.random.default_rng(3)
    X = rng.normal(0, 1, size=(150, 3))
    ae = VitalsAnomalyAutoencoder(input_dim=3)
    ae.fit(X, epochs=8)
    anomalous = np.array([[60, -60, 120]])
    flagged = bool(ae.is_anomaly(anomalous)[0])
    return EvalResult("DL", "VitalsAnomalyAutoencoder (TensorFlow)", "flags extreme synthetic outlier", "flagged" if flagged else "missed", "flagged", flagged)


def eval_ecg_waveform_cnn() -> EvalResult:
    from models.deep_learning.tensorflow_models import build_ecg_waveform_cnn, synthesize_ecg_waveforms

    X, y = synthesize_ecg_waveforms(n_samples=180, sequence_length=80)
    model = build_ecg_waveform_cnn(sequence_length=80, n_classes=3)
    history = model.fit(X, y, epochs=6, batch_size=16, verbose=0)
    acc = float(history.history["accuracy"][-1])
    return _check("DL", "ECG waveform CNN (TensorFlow, 1D-CNN)", "train accuracy", acc, 0.6, ">=")


# -------------------------------------------------------------- Forecasting
def eval_forecast_ensemble(sleep_records: pd.DataFrame) -> EvalResult:
    sl = sleep_records.sort_values("sleep_date")
    series = pd.Series(sl["sleep_score"].values, index=pd.to_datetime(sl["sleep_date"]))
    result = ensemble_forecast(series, horizon=7)
    mae = result["metrics"].get(result["best_method"], {}).get("mae")
    if mae is None:
        return EvalResult("Forecasting", "ensemble_forecast (Holt-Winters/GBM/naive)", "best-method MAE", "n/a", "<= 15.0", False, "no walk-forward metric available")
    return _check("Forecasting", "ensemble_forecast (Holt-Winters/GBM/naive)", "best-method MAE", mae, 15.0, "<=", f"winner: {result['best_method']}")


# ----------------------------------------------------------------- NLP
def eval_journal_classifier() -> EvalResult:
    classifier = JournalTextClassifier()
    result = classifier.classify("Noticed my chest felt fluttery for a few seconds while sitting at my desk.")
    passed = result.label == "cardiac_concern"
    return EvalResult("NLP", f"JournalTextClassifier ({classifier.backend})", "known cardiac-cue text -> cardiac_concern", result.label, "== cardiac_concern", passed)


def eval_ner_recognizer() -> EvalResult:
    recognizer = HealthEntityRecognizer()
    entities = recognizer.extract("Shortness of breath climbing the stairs, might need to check with my doctor.")
    n_symptoms = sum(1 for e in entities if e.label == "SYMPTOM")
    return _check("NLP", f"HealthEntityRecognizer ({recognizer.backend})", "symptom entities extracted", n_symptoms, 1, ">=")


# ----------------------------------------------------------------- RAG / KG
def eval_rag_retrieval() -> EvalResult:
    engine = HealthRAGEngine()
    hits = engine.retrieve("irregular rhythm AFib ECG escalation", top_k=3)
    passed = len(hits) > 0 and any("afib" in h.get("source", "").lower() for h in hits)
    return EvalResult("RAG", f"HealthRAGEngine ({engine.backend})", "relevant AFib doc retrieved for cardiac query", "yes" if passed else "no", "yes", passed)


def eval_knowledge_graph() -> EvalResult:
    kg = HealthKnowledgeGraph().add_device_models()
    n_devices = kg.node_counts_by_kind().get("Device", 0)
    return _check("Graph", "HealthKnowledgeGraph (NetworkX)", "device nodes", n_devices, 3, ">=")


# ----------------------------------------------------------- Statistics
def eval_statistical_power() -> EvalResult:
    rng = np.random.default_rng(5)
    group_a = pd.Series(rng.normal(60, 8, 120))
    group_b = pd.Series(rng.normal(68, 8, 120))
    result = welch_t_test(group_a, group_b)
    return EvalResult("Statistics", "welch_t_test", "detects a known 8-point mean shift (p<0.05)", round(result["p_value"], 5), "< 0.05", result["significant_at_0.05"])


def run_full_evaluation(tables: dict[str, pd.DataFrame]) -> list[EvalResult]:
    hv, sl = tables["heart_vitals"], tables["sleep_records"]
    checks = [
        eval_sleep_forecaster(tables),
        eval_arrhythmia_classifier(hv),
        eval_cardiac_anomaly_detector(hv),
        eval_readiness_scoring_model(),
        eval_sleep_stage_bilstm(),
        eval_hrv_transformer_forecaster(hv, sl),
        eval_vitals_autoencoder(),
        eval_ecg_waveform_cnn(),
        eval_forecast_ensemble(sl),
        eval_journal_classifier(),
        eval_ner_recognizer(),
        eval_rag_retrieval(),
        eval_knowledge_graph(),
        eval_statistical_power(),
    ]
    return checks


def evaluation_summary(results: list[EvalResult]) -> dict:
    return {
        "total": len(results),
        "passed": sum(1 for r in results if r.passed),
        "failed": sum(1 for r in results if not r.passed),
        "pass_rate": round(sum(1 for r in results if r.passed) / len(results), 3) if results else 0.0,
    }


def results_to_frame(results: list[EvalResult]) -> pd.DataFrame:
    return pd.DataFrame([asdict(r) for r in results])
