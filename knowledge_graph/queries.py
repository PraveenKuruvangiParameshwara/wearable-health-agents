"""Higher-level discovery/search queries over the HealthKnowledgeGraph,
the "AI-assisted knowledge retrieval" surface the JD calls out.
"""
from __future__ import annotations

from knowledge_graph.graph_builder import HealthKnowledgeGraph


def find_path_explanation(kg: HealthKnowledgeGraph, source: str, target: str) -> str:
    import networkx as nx

    try:
        path = nx.shortest_path(kg.graph.to_undirected(), source, target)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return f"No connection found between '{source}' and '{target}' in the knowledge graph."
    return " -> ".join(path)


def recommend_knowledge_docs_for_feature(kg: HealthKnowledgeGraph, feature: str) -> list[str]:
    if feature not in kg.graph:
        return []
    return [u for u, v in kg.graph.in_edges(feature) if kg.graph.nodes[u].get("kind") == "KnowledgeDoc"]


def search_nodes(kg: HealthKnowledgeGraph, keyword: str) -> list[dict]:
    keyword = keyword.lower()
    return [
        {"node": n, "kind": d.get("kind")}
        for n, d in kg.graph.nodes(data=True)
        if keyword in str(n).lower()
    ]
