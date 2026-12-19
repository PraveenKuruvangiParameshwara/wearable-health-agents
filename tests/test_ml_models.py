import numpy as np
import pandas as pd

from models.ml.health_models import (
    ArrhythmiaRiskClassifier, CardiacAnomalyDetector, ReadinessScoringModel, SleepScoreForecaster, UserSegmenter,
)


def _toy_frame(n=100, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n), "f3": rng.normal(size=n)})


def test_sleep_score_forecaster_fits_and_predicts():
    X = _toy_frame()
    y = X["f1"] * 5 + X["f2"] * 2 + np.random.default_rng(1).normal(scale=0.1, size=len(X)) + 70
    model = SleepScoreForecaster()
    metrics = model.fit(X, y)
    assert metrics["mae"] >= 0
    preds = model.predict(X)
    assert len(preds) == len(X)


def test_cardiac_anomaly_detector_flags_outliers():
    X = _toy_frame(n=200)
    detector = CardiacAnomalyDetector(contamination=0.05).fit(X)
    scored = detector.score(X)
    assert "is_anomaly" in scored.columns
    assert scored["is_anomaly"].sum() > 0


def test_arrhythmia_classifier_auc_computed():
    X = _toy_frame(n=200)
    y = (X["f1"] > 0).astype(int)
    model = ArrhythmiaRiskClassifier()
    metrics = model.fit(X, y)
    assert 0 <= metrics["auc"] <= 1


def test_user_segmenter_returns_labels():
    X = _toy_frame(n=50)
    segmenter = UserSegmenter(n_clusters=3)
    labels = segmenter.fit_predict(X)
    assert labels.nunique() <= 3


def test_readiness_scoring_model_bounds():
    scorer = ReadinessScoringModel()
    result = scorer.score(sleep_score=80, hrv_today=40, hrv_baseline=35, rhr_today=58, rhr_baseline=60, exercise_minutes_yesterday=30)
    assert 0 <= result["readiness_score"] <= 10
