# Requirement → implementation map

Every responsibility/qualification from the target role, mapped to the module that implements it in this repo (health-domain scope: Apple Watch, not Medicaid/CHIP).

| Requirement | Implementation |
|---|---|
| MLOps best practices, model versioning, monitoring, reproducibility, responsible AI | `mlops/model_registry.py`, `mlops/monitoring.py`, `mlops/ci_cd/train_deploy.yml` |
| End-to-end ML pipelines on AWS (SageMaker, S3, Glue) | `mlops/sagemaker_pipeline.py`, `aws/connector.py`, `aws/glue_jobs/etl_job.py` |
| NLP: text classification, NER, topic modeling, semantic search, BERT/transformers | `nlp/text_classification.py`, `nlp/ner.py`, `nlp/topic_modeling.py`, `nlp/semantic_search.py` |
| RAG: ingestion, embeddings, vector search, LLM orchestration | `rag/retrieval/health_rag.py`, `rag/llm_client.py`, `rag/knowledge_base/*.md` |
| Knowledge graph / semantic data model, impact analysis, discovery | `knowledge_graph/graph_builder.py`, `knowledge_graph/queries.py` |
| LLM-powered apps, prompt engineering, evaluation, cost/accuracy optimization | `rag/prompts/health_prompts.py`, `evaluation/metrics/metrics.py` (LLM-as-judge) |
| Agentic AI: multi-step reasoning, tool use, agent orchestration | `agents/orchestrator/health_coach_graph.py`, `agents/tools.py`, `agents/*_agent/` |
| Predictive analytics & statistical modeling | `models/forecasting/forecaster.py`, `pipelines/evaluation/statistics.py` |
| Evaluate emerging AI technologies / recommend application | `docs/JD_COVERAGE.md` roadmap below + provider-agnostic `rag/llm_client.py` |
| Data mining / EDA across structured & unstructured data | `pipelines/feature_engineering/feature_engineer.py`, `nlp/topic_modeling.py` |
| Dashboards & visualizations for technical/non-technical stakeholders | `streamlit_app/app.py` |
| Model evaluation metrics (accuracy, AUC, precision/recall) | `evaluation/metrics/metrics.py`, `models/ml/health_models.py` |
| Agile, cross-functional collaboration artifacts | this coverage doc + modular, independently testable packages |
| Multi-format data ingestion | `ingestion/loaders.py` (CSV, JSON, Apple Health XML, Parquet, SQL) |
| Python ML/DL stack: pandas, NumPy, scikit-learn, PyTorch, TensorFlow | `models/ml/`, `models/deep_learning/` (both PyTorch and TensorFlow) |
| AWS data stores: Redshift, DynamoDB; version control; CI/CD | `aws/schema/redshift_ddl.sql`, `aws/connector.py` (DynamoDB), `mlops/ci_cd/train_deploy.yml` |
| Backend systems, data integration, APIs | `app/main.py` (FastAPI), `ingestion/data_access.py` |

## Roadmap (emerging AI evaluation)

- Swap the local ChromaDB vector store for a managed option (e.g. Bedrock Knowledge Bases) when moving beyond a single-node demo.
- Replace the zero-shot NLP fallbacks with fine-tuned, domain-specific BERT checkpoints once enough labeled journal data accumulates.
- Extend the LangGraph orchestrator with a planning node for true multi-agent delegation (today's router is single-hop intent classification).
- Promote `knowledge_graph/graph_builder.py` from NetworkX to Neo4j/Amazon Neptune for production-scale graph queries.
