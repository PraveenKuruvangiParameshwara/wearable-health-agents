from evaluation.stress_test import run_stress_test
from ingestion.data_access import list_user_ids


def test_stress_test_runs_clean_over_a_small_user_slice(sample_tables):
    users = list_user_ids()[:2]
    outcome = run_stress_test(user_ids=users)

    summary = outcome["summary"]
    assert summary["total_ops"] == len(users) * (5 + 1 + 4 + 1)
    assert summary["success_rate"] == 1.0
    assert summary["n_failures"] == 0
    assert summary["p95_latency_ms"] >= summary["p50_latency_ms"]
