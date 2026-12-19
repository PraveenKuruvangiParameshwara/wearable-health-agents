"""Topic modeling over a corpus of journal entries: Latent Dirichlet
Allocation (classical, always available) with an optional embedding +
clustering ("BERTopic-style") path when sentence-transformers is present.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


def lda_topics(texts: list[str], n_topics: int = 4, n_top_words: int = 6) -> dict:
    vectorizer = CountVectorizer(stop_words="english", max_df=0.9, min_df=1)
    doc_term_matrix = vectorizer.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=20)
    doc_topic = lda.fit_transform(doc_term_matrix)

    feature_names = vectorizer.get_feature_names_out()
    topics = {}
    for topic_idx, topic in enumerate(lda.components_):
        top_words = [feature_names[i] for i in topic.argsort()[: -n_top_words - 1 : -1]]
        topics[f"topic_{topic_idx}"] = top_words

    dominant_topic = doc_topic.argmax(axis=1)
    return {"topics": topics, "doc_topic_matrix": doc_topic.tolist(), "dominant_topic_per_doc": dominant_topic.tolist()}


def embedding_cluster_topics(texts: list[str], n_clusters: int = 4) -> dict:
    """Embeds each document (sentence-transformers if available, else a
    TF-IDF SVD projection) then clusters -- a lightweight BERTopic-style
    alternative to LDA that groups by semantic similarity, not just
    co-occurring words.
    """
    from sklearn.cluster import KMeans

    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(texts)
        backend = "sentence_transformers"
    except Exception:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        X = TfidfVectorizer(stop_words="english", max_df=0.9).fit_transform(texts)
        n_comp = max(1, min(20, X.shape[1] - 1, X.shape[0] - 1))
        embeddings = TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(X)
        backend = "tfidf_svd_fallback"

    n_clusters = max(1, min(n_clusters, len(texts)))
    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(np.array(embeddings))
    return {"backend": backend, "cluster_labels": labels.tolist(), "n_clusters": int(n_clusters)}
