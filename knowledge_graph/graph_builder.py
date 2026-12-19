"""Scalable semantic knowledge graph over the platform's entities:
Users, Devices (watch models), Metrics, Conditions, Features, Safety
Events, Recommendations, and Knowledge-Base documents. Captures the
relationships the JD calls out — policies/guidelines, analytic use
cases, data domains, information assets, and institutional knowledge —
re-scoped from Medicaid/CHIP policy entities to Apple Watch health
entities, as a NetworkX graph (swap-in-ready for Neo4j in production).
"""
from __future__ import annotations

import networkx as nx
import pandas as pd

from config.settings import DEVICE_FEATURES


class HealthKnowledgeGraph:
    def __init__(self):
        self.graph = nx.MultiDiGraph()

    def add_device_models(self) -> "HealthKnowledgeGraph":
        for model, features in DEVICE_FEATURES.items():
            self.graph.add_node(model, kind="Device")
            for feature, supported in features.items():
                if isinstance(supported, bool):
                    self.graph.add_node(feature, kind="Feature")
                    if supported:
                        self.graph.add_edge(model, feature, relation="SUPPORTS")
                    else:
                        self.graph.add_edge(model, feature, relation="DOES_NOT_SUPPORT")
        return self

    def add_knowledge_base_docs(self, kb_sources: list[str]) -> "HealthKnowledgeGraph":
        topic_feature_map = {
            "hrv_and_recovery.md": ["hrv_tracking"],
            "afib_and_ecg.md": ["ecg", "irregular_rhythm_notification"],
            "sleep_and_readiness.md": ["sleep_stages", "readiness_score"],
            "vo2max_and_fitness.md": ["vo2_max", "mobility_metrics"],
            "hypertension_and_vitals.md": ["hypertension_notifications"],
            "safety_features.md": ["fall_detection", "crash_detection", "sos", "check_in"],
        }
        for source in kb_sources:
            self.graph.add_node(source, kind="KnowledgeDoc")
            for feature in topic_feature_map.get(source, []):
                self.graph.add_node(feature, kind="Feature")
                self.graph.add_edge(source, feature, relation="DOCUMENTS")
        return self

    def add_users(self, profiles: pd.DataFrame) -> "HealthKnowledgeGraph":
        for _, row in profiles.iterrows():
            uid = row["user_id"]
            self.graph.add_node(uid, kind="User")
            self.graph.add_edge(uid, row["device_model"], relation="OWNS")
            self.graph.add_node(row["primary_goal"], kind="Goal")
            self.graph.add_edge(uid, row["primary_goal"], relation="HAS_GOAL")
            conditions = row.get("conditions", [])
            conditions = conditions.split(",") if isinstance(conditions, str) and conditions else conditions
            for cond in conditions or []:
                self.graph.add_node(cond, kind="Condition")
                self.graph.add_edge(uid, cond, relation="HAS_CONDITION")
        return self

    def add_recommendation(self, user_id: str, recommendation: str, triggered_by_feature: str) -> None:
        rec_node = f"rec::{user_id}::{recommendation[:40]}"
        self.graph.add_node(rec_node, kind="Recommendation", text=recommendation)
        self.graph.add_edge(user_id, rec_node, relation="RECEIVED")
        if triggered_by_feature in self.graph:
            self.graph.add_edge(triggered_by_feature, rec_node, relation="TRIGGERED")

    def impact_analysis(self, node: str, max_depth: int = 2) -> list[str]:
        """Discovery query: everything reachable from a node within
        `max_depth` hops — e.g. "if ECG availability changes, what users,
        documents, and recommendations does that ripple into?"
        """
        if node not in self.graph:
            return []
        lengths = nx.single_source_shortest_path_length(self.graph.to_undirected(), node, cutoff=max_depth)
        return [n for n in lengths if n != node]

    def users_affected_by_feature(self, feature: str) -> list[str]:
        if feature not in self.graph:
            return []
        affected = []
        for device, feat, data in self.graph.edges(data=True):
            if feat == feature and data.get("relation") == "SUPPORTS":
                affected.extend([u for u, d in self.graph.edges(device) if self.graph.nodes[u].get("kind") == "User"])
        return list(set(affected))

    def node_counts_by_kind(self) -> dict:
        counts: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            kind = data.get("kind", "unknown")
            counts[kind] = counts.get(kind, 0) + 1
        return counts

    def to_edge_list(self) -> list[dict]:
        return [{"source": u, "target": v, "relation": d.get("relation")} for u, v, d in self.graph.edges(data=True)]
