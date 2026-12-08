"""
StudyPilot AI - Unified Dynamic + Curriculum Prerequisite Graph (NetworkX)
"""

from __future__ import annotations
import networkx as nx

DEFAULT_CONCEPT_GRAPH = {
    "Java Basics": {"prerequisites": []},
    "Variables": {"prerequisites": ["Java Basics"]},
    "If Else": {"prerequisites": ["Variables"]},
    "Loops": {"prerequisites": ["Variables", "If Else"]},
    "Arrays": {"prerequisites": ["Variables", "Loops"]},
    "Strings": {"prerequisites": ["Variables", "Loops"]},
    "Methods": {"prerequisites": ["Variables", "If Else", "Loops"]},
    "Classes": {"prerequisites": ["Java Basics", "Variables"]},
    "Objects": {"prerequisites": ["Classes"]},
    "Inheritance": {"prerequisites": ["Classes", "Objects"]},
    "Method Overriding": {"prerequisites": ["Inheritance", "Methods"]},
    "Polymorphism": {"prerequisites": ["Inheritance", "Method Overriding", "Objects"]},
}


def build_networkx_graph(dynamic_map: dict | None = None) -> nx.DiGraph:
    G = nx.DiGraph()
    combined = dict(DEFAULT_CONCEPT_GRAPH)
    if dynamic_map:
        for concept, meta in dynamic_map.items():
            combined[concept] = {"prerequisites": list(meta.get("prerequisites", []))}

    for concept, meta in combined.items():
        G.add_node(concept)
        for prereq in meta.get("prerequisites", []):
            if prereq != concept:
                G.add_edge(prereq, concept)
                if not nx.is_directed_acyclic_graph(G):
                    G.remove_edge(prereq, concept)
    return G


def get_prerequisites(topic: str, dynamic_map: dict | None = None) -> list[str]:
    G = build_networkx_graph(dynamic_map)
    if topic not in G:
        return []
    return list(G.predecessors(topic))


def get_all_prerequisites(topic: str, dynamic_map: dict | None = None) -> list[str]:
    G = build_networkx_graph(dynamic_map)
    if topic not in G:
        return []
    ancestors = nx.ancestors(G, topic)
    return [node for node in nx.topological_sort(G) if node in ancestors]
