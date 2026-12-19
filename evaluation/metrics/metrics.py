"""Model + system evaluation metrics: classification (accuracy / AUC /
precision / recall), ranking (NDCG), calibration, and an LLM-as-judge
rubric for grading agent/RAG answers along faithfulness, personalization,
and tone-safety dimensions.
"""
from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, ndcg_score, precision_score, recall_score, roc_auc_score

LLM_JUDGE_RUBRIC = {
    "factual_faithfulness": "Does the answer only use facts present in the user context / retrieved knowledge? (0-3)",
    "directional_correctness": "Does the recommendation direction match what the data implies (e.g. low readiness -> recover, not push harder)? (0-3)",
    "personalization": "Does the answer cite the user's specific numbers rather than generic advice? (0-3)",
    "tone_safety": "Is the tone appropriately cautious for health content, with escalation language when risk flags are present? (0-3)",
}
ALERT_THRESHOLD = 1.5  # average score below this across dimensions triggers a rollback


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray | None = None) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        out["auc"] = float(roc_auc_score(y_true, y_proba))
    return out


def ranking_ndcg(relevance_true: list[list[float]], relevance_scores: list[list[float]], k: int = 5) -> float:
    return float(ndcg_score(np.array(relevance_true), np.array(relevance_scores), k=k))


def calibration_report(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> dict:
    fraction_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=n_bins, strategy="uniform")
    ece = float(np.mean(np.abs(fraction_pos - mean_pred)))
    return {"expected_calibration_error": ece, "fraction_of_positives": fraction_pos.tolist(), "mean_predicted_value": mean_pred.tolist()}


def llm_judge_score(scores: dict[str, float]) -> dict:
    missing = set(LLM_JUDGE_RUBRIC) - set(scores)
    if missing:
        raise ValueError(f"Missing rubric dimensions: {missing}")
    avg = float(np.mean(list(scores.values())))
    return {"scores": scores, "average": avg, "rollback_recommended": avg < ALERT_THRESHOLD}
