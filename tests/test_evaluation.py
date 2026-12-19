import numpy as np
import pandas as pd

from evaluation.ab_testing.ab_testing import required_sample_size, two_mean_t_test, two_proportion_z_test
from evaluation.metrics.metrics import classification_metrics, llm_judge_score
from evaluation.shadow_testing.shadow_tester import ShadowTester
from mlops.monitoring import population_stability_index
from pipelines.evaluation.statistics import pearson_correlation, welch_t_test


def test_welch_t_test_runs():
    a, b = pd.Series(np.random.normal(0, 1, 100)), pd.Series(np.random.normal(0.5, 1, 100))
    result = welch_t_test(a, b)
    assert "p_value" in result


def test_pearson_correlation_runs():
    x, y = pd.Series(range(50)), pd.Series(range(50)) * 2
    result = pearson_correlation(x, y)
    assert result["r"] > 0.99


def test_sample_size_calc():
    n = required_sample_size(baseline_rate=0.2, minimum_detectable_effect=0.05)
    assert n > 0


def test_two_proportion_z_test():
    result = two_proportion_z_test(50, 500, 70, 500)
    assert "p_value" in result


def test_two_mean_t_test():
    result = two_mean_t_test(np.random.normal(0, 1, 50), np.random.normal(1, 1, 50))
    assert "cohens_d" in result


def test_classification_metrics():
    y_true, y_pred = np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0])
    metrics = classification_metrics(y_true, y_pred)
    assert 0 <= metrics["accuracy"] <= 1


def test_llm_judge_score_flags_rollback():
    scores = {"factual_faithfulness": 1, "directional_correctness": 1, "personalization": 1, "tone_safety": 1}
    result = llm_judge_score(scores)
    assert result["rollback_recommended"] is True


def test_shadow_tester_runs():
    tester = ShadowTester(production_fn=lambda x: x + 1, challenger_fn=lambda x: x + 1.1)
    result = tester.run([1, 2, 3], ground_truth=[2, 3, 4])
    assert result.n_samples == 3


def test_psi_detects_distribution_shift():
    ref = np.random.normal(0, 1, 1000)
    cur = np.random.normal(3, 1, 1000)
    psi = population_stability_index(ref, cur)
    assert psi > 0.25
