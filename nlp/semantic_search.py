"""Semantic search over journal entries / knowledge-base documents:
sentence-transformer embeddings + cosine similarity, with a TF-IDF
fallback. This is the retrieval primitive the RAG engine in
`rag/retrieval/health_rag.py` builds on.
"""
from __future__ import annotations

import numpy as np


class SemanticSearchIndex:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.documents: list[str] = []
        self.embeddings: np.ndarray | None = None
        self._encoder = None
        self._vectorizer = None
        self.backend = "sentence_transformers"
        try:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(model_name.split("/")[-1])
        except Exception:
            self.backend = "tfidf_fallback"

    def _embed(self, texts: list[str]) -> np.ndarray:
        if self._encoder is not None:
            return np.array(self._encoder.encode(texts))
        from sklearn.feature_extraction.text import TfidfVectorizer

        if self._vectorizer is None:
            self._vectorizer = TfidfVectorizer(stop_words="english", max_df=0.95)
            return self._vectorizer.fit_transform(texts).toarray()
        return self._vectorizer.transform(texts).toarray()

    def build(self, documents: list[str]) -> "SemanticSearchIndex":
        self.documents = documents
        self.embeddings = self._embed(documents)
        return self

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if self.embeddings is None or len(self.documents) == 0:
            return []
        if self._encoder is not None:
            q_emb = np.array(self._encoder.encode([query]))
        else:
            q_emb = self._vectorizer.transform([query]).toarray()

        sims = _cosine_sim(q_emb, self.embeddings)[0]
        top_idx = np.argsort(-sims)[:top_k]
        return [{"document": self.documents[i], "score": float(sims[i])} for i in top_idx]


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return a_norm @ b_norm.T
