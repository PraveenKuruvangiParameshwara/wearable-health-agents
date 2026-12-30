"""Unified entry point: `python main.py bot|api|dashboard|java|data`."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python main.py [bot|api|dashboard|java|data] [...extra args]")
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
    elif command == "java":
        # Spring Boot web app (needs JDK 21+ and Maven); talks to the FastAPI backend
        # at WHA_BACKEND_BASE_URL (default http://localhost:8000) -> http://localhost:8080
        if not shutil.which("mvn"):
            print("Maven (and JDK 21+) not found. Install them, then re-run.")
            sys.exit(1)
        subprocess.run(["mvn", "-q", "spring-boot:run"], cwd=Path(__file__).parent / "java_app")
    elif command == "data":
        from ingestion.sample_data_generator import generate_all

        for name, df in generate_all().items():
            print(f"{name}: {len(df)} rows")
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
