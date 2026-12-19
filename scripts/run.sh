#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m venv .venv 2>/dev/null || true
source .venv/bin/activate
pip install -q -r requirements.txt

python main.py data
echo "Launching Streamlit dashboard on http://localhost:8501 ..."
python main.py dashboard
