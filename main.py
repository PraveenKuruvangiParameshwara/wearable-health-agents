"""Unified entry point: `python main.py bot|api|dashboard|data`."""
from __future__ import annotations

import subprocess
import sys


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python main.py [bot|api|dashboard|data] [...extra args]")
        sys.exit(1)

    command, extra_args = sys.argv[1], sys.argv[2:]

    if command == "bot":
        from bot.watch_bot import main as bot_main

        sys.argv = ["watch_bot"] + extra_args
        bot_main()
    elif command == "api":
        subprocess.run(["uvicorn", "app.main:app", "--reload", "--port", "8000"])
    elif command == "dashboard":
        subprocess.run(["streamlit", "run", "streamlit_app/app.py"])
    elif command == "data":
        from ingestion.sample_data_generator import generate_all

        for name, df in generate_all().items():
            print(f"{name}: {len(df)} rows")
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
