"""CLI entry point: `python scripts/run_stress_test.py` — sweeps every
user x metric x agent and prints a pass/fail summary plus any failures.
"""
from __future__ import annotations

from evaluation.stress_test import run_stress_test


def main() -> None:
    outcome = run_stress_test()
    print("Stress test summary:")
    for k, v in outcome["summary"].items():
        print(f"  {k}: {v}")

    failures = outcome["results"][~outcome["results"]["ok"]]
    if len(failures):
        print("\nFailures:")
        print(failures.to_string(index=False))
    else:
        print("\nNo failures across the full user x metric x agent matrix.")


if __name__ == "__main__":
    main()
