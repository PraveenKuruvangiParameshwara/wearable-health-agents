"""RAG engine: document ingestion + chunking -> embedding -> ChromaDB
vector store -> retrieval -> LLM orchestration (OpenAI / Anthropic /
AWS Bedrock), with a fully offline extractive fallback when no API key
is configured, so the platform degrades gracefully rather than failing.
"""
from __future__ import annotations

from pathlib import Path

from config.settings import settings
from nlp.semantic_search import SemanticSearchIndex
from rag.prompts.health_prompts import build_rag_prompt


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


def load_knowledge_base(kb_dir: str | Path | None = None) -> list[dict]:
    kb_dir = Path(kb_dir or settings.knowledge_base_dir)
    documents = []
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(_chunk_text(text)):
            documents.append({"id": f"{path.stem}_{i}", "source": path.name, "text": chunk})
    return documents


class HealthRAGEngine:
    def __init__(self, kb_dir: str | Path | None = None, persist_dir: str | None = None):
        self.documents = load_knowledge_base(kb_dir)
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self._collection = None
        self.backend = "chromadb"
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            client = chromadb.PersistentClient(path=self.persist_dir)
            embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
            self._collection = client.get_or_create_collection("health_knowledge_base", embedding_function=embed_fn)
            if self._collection.count() == 0 and self.documents:
                self._collection.add(
                    ids=[d["id"] for d in self.documents],
                    documents=[d["text"] for d in self.documents],
                    metadatas=[{"source": d["source"]} for d in self.documents],
                )
        except Exception:
            self.backend = "semantic_search_fallback"
            self._fallback_index = SemanticSearchIndex().build([d["text"] for d in self.documents]) if self.documents else None

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if self._collection is not None:
            result = self._collection.query(query_texts=[query], n_results=top_k)
            docs = result.get("documents", [[]])[0]
            metas = result.get("metadatas", [[]])[0]
            return [{"text": d, "source": m.get("source", "unknown")} for d, m in zip(docs, metas)]
        if getattr(self, "_fallback_index", None) is not None:
            hits = self._fallback_index.search(query, top_k=top_k)
            return [{"text": h["document"], "source": "knowledge_base", "score": h["score"]} for h in hits]
        return []

    def build_prompt(self, query: str, user_context: str, top_k: int = 3) -> str:
        retrieved = self.retrieve(query, top_k=top_k)
        retrieved_text = "\n---\n".join(f"[{r['source']}] {r['text']}" for r in retrieved) or "No relevant knowledge found."
        return build_rag_prompt(user_context=user_context, retrieved_context=retrieved_text, question=query)

    def answer(self, query: str, user_context: str, llm_client=None, top_k: int = 3) -> dict:
        retrieved = self.retrieve(query, top_k=top_k)
        prompt = self.build_prompt(query, user_context, top_k=top_k)

        if llm_client is not None:
            try:
                text = llm_client.complete(prompt)
                return {"answer": text, "retrieved": retrieved, "backend": f"{self.backend}+llm"}
            except Exception as exc:
                return {"answer": f"LLM call failed ({exc}); showing extractive context instead.", "retrieved": retrieved, "backend": self.backend}

        extractive = self._extractive_answer(query, user_context, retrieved)
        return {"answer": extractive, "retrieved": retrieved, "backend": f"{self.backend}+extractive"}

    @staticmethod
    def _extractive_answer(query: str, user_context: str, retrieved: list[dict]) -> str:
        if not retrieved:
            return f"Based on your data: {user_context}\n\nNo specific guidance document matched '{query}'."
        best = retrieved[0]["text"]
        return f"Based on your data: {user_context}\n\nRelevant guidance: {best}"
