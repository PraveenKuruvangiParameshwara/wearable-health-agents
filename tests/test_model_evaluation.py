import pytest

from evaluation.model_evaluation import evaluation_summary, results_to_frame, run_full_evaluation
from ingestion.data_access import get_user_tables, list_user_ids


@pytest.fixture(scope="module")
def eval_results(sample_tables):
    user_id = list_user_ids()[0]
    tables = get_user_tables(user_id)
    return run_full_evaluation(tables)


def test_run_full_evaluation_covers_every_category(eval_results):
    categories = {r.category for r in eval_results}
    assert {"ML", "DL", "Forecasting", "NLP", "RAG", "Graph", "Statistics"}.issubset(categories)
    assert len(eval_results) >= 12


def test_evaluation_summary_counts_pass_fail(eval_results):
    summary = evaluation_summary(eval_results)
    assert summary["total"] == len(eval_results)
    assert summary["passed"] + summary["failed"] == summary["total"]
    assert 0.0 <= summary["pass_rate"] <= 1.0


def test_results_to_frame_has_expected_columns(eval_results):
    df = results_to_frame(eval_results)
    assert {"category", "model", "metric", "value", "threshold", "passed"}.issubset(df.columns)
