"""Terminal conversational bot: a thin CLI front door over the same
agents/RAG/forecasting services the FastAPI app and Streamlit dashboard
use, for quick local testing without a browser.
"""
from __future__ import annotations

import argparse

import pandas as pd

from agents.orchestrator.health_coach_graph import HealthCoachRouter
from ingestion.data_access import get_user_profile, get_user_tables, list_user_ids
from models.user_representation.user_state_model import build_user_state
from rag.retrieval.health_rag import HealthRAGEngine


def run(user_id: str) -> None:
    profile = get_user_profile(user_id)
    tables = get_user_tables(user_id)
    user_state = build_user_state(user_id, profile, tables["heart_vitals"], tables["sleep_records"], tables["activity_records"])
    router = HealthCoachRouter()
    rag_engine = HealthRAGEngine()

    print("Apple Watch Health Intelligence — terminal bot")
    print(user_state.to_grounded_context())
    print("Type a question (heart/sleep/activity/forecast), or 'exit'.\n")

    while True:
        message = input("you > ").strip()
        if message.lower() in {"exit", "quit"}:
            break
        if message.lower().startswith("ask:"):
            query = message.split(":", 1)[1].strip()
            result = rag_engine.answer(query, user_state.to_grounded_context())
            print(f"rag > {result['answer']}\n")
            continue

        kwargs = {
            "cardiac_agent": {"user_state": user_state, "heart_vitals": tables["heart_vitals"], "ecg": tables["ecg_records"]},
            "sleep_agent": {"user_state": user_state, "sleep_df": tables["sleep_records"]},
            "activity_agent": {"user_state": user_state, "activity_df": tables["activity_records"], "mobility_df": tables["mobility"]},
            "forecasting_agent": {"user_id": user_id, "metric_series": pd.Series(tables["sleep_records"].sort_values("sleep_date")["sleep_score"].values)},
        }
        result = router.dispatch(message, **kwargs)
        print(f"{result.get('agent')} > {result.get('summary') or result.get('recommendation', result)}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default=None)
    parser.add_argument("--list-users", action="store_true")
    args = parser.parse_args()

    if args.list_users:
        print("\n".join(list_user_ids()))
        return
    run(args.user or list_user_ids()[0])


if __name__ == "__main__":
    main()
