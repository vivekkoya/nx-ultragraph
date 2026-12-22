"""Zero-import NetworkX backend_info provider (per NetworkX 3.4–3.7 plugin spec)."""

from __future__ import annotations

from typing import Any


def get_info() -> dict[str, Any]:
    return {
        "backend_name": "ultragraph",
        "project": "nx-ultragraph",
        "package": "nx_ultragraph",
        "url": "https://github.com/deepcausality-rs/deep_causality",
        "short_summary": "Rust ultragraph + Rayon parallel + hyper-scale 2D-Grid NVMe backend for NetworkX.",
        "default_config": {
            "min_nodes": 250,
            "min_edges": 500,
            "linear_min_edges": 2500,
        },
        "functions": {
            "shortest_path": {
                "extra_docstring": "Accelerated via ultragraph::CsmGraph (unweighted) and off-GIL Rust Dijkstra/Bellman-Ford.",
            },
            "shortest_path_length": {
                "extra_docstring": "Accelerated via ultragraph::CsmGraph::shortest_path_len and off-GIL Rust Dijkstra/Bellman-Ford.",
            },
            "all_pairs_shortest_path_length": {
                "extra_docstring": "Accelerated off-GIL in Rust for unweighted all-pairs path lengths.",
            },
            "all_pairs_dijkstra_path_length": {
                "extra_docstring": "Accelerated off-GIL in Rust for weighted all-pairs Dijkstra path lengths.",
            },
            "betweenness_centrality": {
                "extra_docstring": "Rayon multi-core parallel Brandes betweenness centrality off-GIL with zero pickling.",
            },
            "has_path": {
                "extra_docstring": "Accelerated via ultragraph::CsmGraph reachability with GIL detachment.",
            },
            "topological_sort": {
                "extra_docstring": "Accelerated via ultragraph::CsmGraph::topological_sort with lazy NetworkX generator semantics.",
            },
            "is_directed_acyclic_graph": {
                "extra_docstring": "Accelerated via ultragraph::CsmGraph DAG verification.",
            },
        },
    }
