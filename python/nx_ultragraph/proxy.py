"""Hyper-scale lazy proxy for billion/trillion-edge NetworkX & PyTorch Geometric interop."""

from __future__ import annotations

from typing import Any


class HyperGraphProxy:
    """Zero-copy facade over an out-of-core NVMe 2D-Grid graph.
    Implements `__networkx_backend__ = "ultragraph"` so `nx.pagerank(G)` or
    `nx.shortest_path(G, u, v)` routes directly to Rust without materializing Python dicts.
    """

    __networkx_backend__ = "ultragraph"

    def __init__(self, core_graph: Any, directed: bool = True) -> None:
        self._core = core_graph
        self._directed = directed

    def is_directed(self) -> bool:
        return self._directed

    def is_multigraph(self) -> bool:
        return False

    def number_of_nodes(self) -> int:
        return int(self._core.number_of_nodes())

    def __len__(self) -> int:
        return self.number_of_nodes()
