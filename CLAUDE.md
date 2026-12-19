# Apple Watch Health Intelligence Platform — project notes for Claude

Full architecture + requirement mapping: see `README.md` and `docs/JD_COVERAGE.md`.
Don't re-scaffold from scratch — the repo is complete and tested; extend it.

## Environment

```bash
source .venv/bin/activate   # already created; torch is capped at 2.2.2 in this
                             # sandbox's pip index (latest available here, not a bug) —
                             # transformers therefore falls back to keyword/gazetteer
                             # NLP paths by design. A newer torch wheel elsewhere
                             # activates the real BERT pipelines with no code change.
pip install -r requirements.txt   # if the venv needs recreating
python main.py data         # generate data/sample/*.{parquet,csv,json,xml} (gitignored)
python main.py dashboard    # Streamlit UI  -> localhost:8501 (the main deliverable)
python main.py api          # FastAPI       -> localhost:8000/docs
pytest -q                   # 36 tests, all passing as of the last commit
```

## Verification habit for this repo

Don't claim something works without running it:
- Backend logic: `pytest -q`.
- FastAPI: hit it with `fastapi.testclient.TestClient`, not just `python -c "import ..."`.
- Streamlit: use `streamlit.testing.v1.AppTest` — `.run()`, then iterate `at.button`
  and `.click().run()` each one, check `at.exception` is empty. A plain `curl` to
  the root only proves the shell page loads, not that the script logic runs.

## Known, intentional design choices (don't "fix" these)

- Every optional heavy dependency (transformers model weights, LangGraph,
  ChromaDB, AWS credentials, an LLM API key) has a graceful fallback so the
  app runs fully offline. This is deliberate MLOps/responsible-AI design, not
  an unfinished feature.
- Watch-model art in `streamlit_app/watch_catalog.py` is original schematic
  SVG, not real Apple product photography — intentional, to avoid
  trademark/copyright issues.
- No `.env` is populated with real keys; RAG/agents run on the offline
  extractive fallback path until one is added.

## Style

Use current, non-deprecated library APIs (e.g. Streamlit's `width=` not
`use_container_width=`) — this was an explicit ask ("modern methods").
