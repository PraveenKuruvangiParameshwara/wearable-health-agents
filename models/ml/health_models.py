"""Classical ML: gradient-boosted forecasting, anomaly detection on
cardiac signals, unsupervised user segmentation, and a composite
readiness scorer — the scikit-learn / xgboost layer of the platform.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


class SleepScoreForecaster:
    """GradientBoostingRegressor: predicts tomorrow's sleep_score (or any
    numeric target) from today's heart-vitals / sleep / activity features.
    """

    def __init__(self, n_estimators: int = 200, learning_rate: float = 0.05, max_depth: int = 3):
        self.model = GradientBoostingRegressor(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, random_state=42)
        self.feature_names_: list[str] = []
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> dict:
        self.feature_names_ = list(X.columns)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)
        self.is_fitted = True
        return {"mae": float(mean_absolute_error(y_test, preds)), "n_train": len(X_train), "n_test": len(X_test)}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.feature_names_])

    def feature_importances(self, top_k: int = 10) -> list[tuple[str, float]]:
        pairs = sorted(zip(self.feature_names_, self.model.feature_importances_), key=lambda p: -p[1])
        return pairs[:top_k]


class CardiacAnomalyDetector:
    """IsolationForest over HR / HRV signals to flag physiologically
    unusual readings worth an ECG / AFib follow-up — an unsupervised
    complement to the on-device irregular-rhythm notification.
    """

    def __init__(self, contamination: float = 0.04):
        self.scaler = StandardScaler()
        self.model = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame) -> "CardiacAnomalyDetector":
        self.feature_names_ = list(X.columns)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        return self

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        X_scaled = self.scaler.transform(X[self.feature_names_])
        anomaly_flag = self.model.predict(X_scaled)  # -1 anomaly, 1 normal
        anomaly_score = self.model.decision_function(X_scaled)
        return pd.DataFrame({"is_anomaly": anomaly_flag == -1, "anomaly_score": anomaly_score})


class ArrhythmiaRiskClassifier:
    """RandomForestClassifier: binary risk score for an irregular-rhythm
    event given recent HR/HRV/activity signals. AUC-evaluated per the JD's
    "accuracy, AUC, precision/recall" requirement.
    """

    def __init__(self, n_estimators: int = 300, max_depth: int = 6):
        self.model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, class_weight="balanced", random_state=42)
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> dict:
        self.feature_names_ = list(X.columns)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y if y.nunique() > 1 else None, random_state=42)
        self.model.fit(X_train, y_train)
        proba = self.model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba) if y_test.nunique() > 1 else float("nan")
        return {"auc": float(auc), "n_train": len(X_train), "n_test": len(X_test), "positive_rate": float(y.mean())}

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.feature_names_])[:, 1]


class UserSegmenter:
    """KMeans over longitudinal summary features to group users into
    behavioral/physiological cohorts (e.g. "high performer", "poor
    recovery", "sedentary-but-healthy") for targeted coaching.
    """

    def __init__(self, n_clusters: int = 4):
        self.scaler = StandardScaler()
        self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.feature_names_: list[str] = []

    def fit_predict(self, X: pd.DataFrame) -> pd.Series:
        self.feature_names_ = list(X.columns)
        X_scaled = self.scaler.fit_transform(X)
        labels = self.model.fit_predict(X_scaled)
        return pd.Series(labels, index=X.index, name="cluster")

    def nearest_cluster_profile(self, cluster_id: int, X: pd.DataFrame, labels: pd.Series) -> pd.Series:
        return X[labels == cluster_id].mean()


class ReadinessScoringModel:
    """Composite 0-10 readiness score blending sleep, HRV-vs-baseline,
    resting HR-vs-baseline, and prior-day training load — mirrors the
    watchOS "0-10 readiness score built from activity, overnight vitals,
    and sleep data".
    """

    WEIGHTS = {"sleep": 0.35, "hrv_deviation": 0.25, "rhr_deviation": 0.20, "training_load": 0.20}

    def score(self, sleep_score: float, hrv_today: float, hrv_baseline: float, rhr_today: float, rhr_baseline: float, exercise_minutes_yesterday: float) -> dict:
        sleep_component = sleep_score / 10
        hrv_component = float(np.clip(5 + (hrv_today - hrv_baseline) / max(hrv_baseline, 1) * 20, 0, 10))
        rhr_component = float(np.clip(5 - (rhr_today - rhr_baseline) / max(rhr_baseline, 1) * 20, 0, 10))
        load_component = float(np.clip(10 - exercise_minutes_yesterday / 12, 0, 10))

        composite = (
            self.WEIGHTS["sleep"] * sleep_component
            + self.WEIGHTS["hrv_deviation"] * hrv_component
            + self.WEIGHTS["rhr_deviation"] * rhr_component
            + self.WEIGHTS["training_load"] * load_component
        )
        return {
            "readiness_score": round(float(np.clip(composite, 0, 10)), 1),
            "components": {
                "sleep": round(sleep_component, 2),
                "hrv_deviation": round(hrv_component, 2),
                "rhr_deviation": round(rhr_component, 2),
                "training_load": round(load_component, 2),
            },
        }


class SimilarUserFinder:
    """KNN over profile + summary features: "users like this one" for
    cohort-based benchmarking in the dashboard.
    """

    def __init__(self, n_neighbors: int = 5):
        self.scaler = StandardScaler()
        self.model = NearestNeighbors(n_neighbors=n_neighbors)
        self.index_: pd.Index | None = None

    def fit(self, X: pd.DataFrame) -> "SimilarUserFinder":
        self.index_ = X.index
        self.model.fit(self.scaler.fit_transform(X))
        return self

    def neighbors(self, X_query: pd.DataFrame) -> list[list]:
        distances, indices = self.model.kneighbors(self.scaler.transform(X_query))
        return [list(self.index_[row]) for row in indices]
