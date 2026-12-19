import pandas as pd

from knowledge_graph.graph_builder import HealthKnowledgeGraph
from knowledge_graph.queries import search_nodes


def test_device_feature_graph_built():
    kg = HealthKnowledgeGraph().add_device_models()
    counts = kg.node_counts_by_kind()
    assert counts.get("Device", 0) == 3


def test_impact_analysis_returns_connected_nodes():
    kg = HealthKnowledgeGraph().add_device_models()
    result = kg.impact_analysis("ecg", max_depth=1)
    assert "Apple Watch Series 12" in result


def test_search_nodes_keyword_match():
    kg = HealthKnowledgeGraph().add_device_models()
    hits = search_nodes(kg, "ecg")
    assert any(h["node"] == "ecg" for h in hits)


def test_add_users_creates_user_nodes():
    kg = HealthKnowledgeGraph().add_device_models()
    profiles = pd.DataFrame([{"user_id": "u1", "device_model": "Apple Watch SE 3", "primary_goal": "sleep_quality", "conditions": []}])
    kg.add_users(profiles)
    assert "u1" in kg.graph
