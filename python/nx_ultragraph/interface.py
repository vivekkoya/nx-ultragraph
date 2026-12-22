"""NetworkX 3.4–3.7 conformant BackendInterface for nx-ultragraph."""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterator
from typing import Any

import networkx as nx

from ._info import get_info


def _parse_nx_version(version_str: str | None = None) -> tuple[int, int]:
    raw = nx.__version__ if version_str is None else version_str
    match = re.match(r"^(\d+)\.(\d+)", raw)
    if match:
        return (int(match.group(1)), int(match.group(2)))
    return (3, 4)


_NX_VERSION = _parse_nx_version()

try:
    from ._core import (
        ColumnarUltraGraph,
        LazyNodeMap,
        MvccUltraGraph,
        SemanticUltraGraph,
        UltraDiGraph,
    )
except ImportError:  # Allows importing metadata/tests before maturin build
    UltraDiGraph = None  # type: ignore[assignment]
    ColumnarUltraGraph = None  # type: ignore[assignment]
    SemanticUltraGraph = None  # type: ignore[assignment]
    MvccUltraGraph = None  # type: ignore[assignment]
    LazyNodeMap = None  # type: ignore[assignment]


_SHORTEST_PATH_SIG = inspect.Signature(
    [
        inspect.Parameter("G", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("source", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None),
        inspect.Parameter("target", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None),
        inspect.Parameter("weight", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None),
        inspect.Parameter("method", inspect.Parameter.POSITIONAL_OR_KEYWORD, default="dijkstra"),
    ]
)

_ALL_PAIRS_BFS_SIG = inspect.Signature(
    [
        inspect.Parameter("G", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("cutoff", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None),
    ]
)

_ALL_PAIRS_DIJ_SIG = inspect.Signature(
    [
        inspect.Parameter("G", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("cutoff", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None),
        inspect.Parameter("weight", inspect.Parameter.POSITIONAL_OR_KEYWORD, default="weight"),
    ]
)

_BETWEENNESS_SIG = inspect.Signature(
    [
        inspect.Parameter("G", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("k", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None),
        inspect.Parameter("normalized", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=True),
        inspect.Parameter("weight", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None),
        inspect.Parameter("endpoints", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=False),
        inspect.Parameter("seed", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None),
    ]
)

_HAS_PATH_SIG = inspect.Signature(
    [
        inspect.Parameter("G", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("source", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter("target", inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ]
)

_SINGLE_GRAPH_SIG = inspect.Signature(
    [inspect.Parameter("G", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
)

_LINEAR_ALGORITHMS = frozenset({"topological_sort", "is_directed_acyclic_graph", "has_path"})
_SUPERLINEAR_ALGORITHMS = frozenset(
    {
        "betweenness_centrality",
        "all_pairs_shortest_path_length",
        "all_pairs_dijkstra_path_length",
    }
)


def _bind_args(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = {
        "shortest_path": _SHORTEST_PATH_SIG,
        "shortest_path_length": _SHORTEST_PATH_SIG,
        "all_pairs_shortest_path_length": _ALL_PAIRS_BFS_SIG,
        "all_pairs_dijkstra_path_length": _ALL_PAIRS_DIJ_SIG,
        "betweenness_centrality": _BETWEENNESS_SIG,
        "has_path": _HAS_PATH_SIG,
        "topological_sort": _SINGLE_GRAPH_SIG,
        "is_directed_acyclic_graph": _SINGLE_GRAPH_SIG,
    }.get(name)
    if sig is None:
        return {"G": args[0] if args else kwargs.get("G"), **kwargs}
    try:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except TypeError:
        return {"G": args[0] if args else kwargs.get("G"), **kwargs}


def _is_backend_graph(obj: Any) -> bool:
    return getattr(obj, "__networkx_backend__", None) == "ultragraph"


def _get_thresholds() -> tuple[int, int, int]:
    try:
        cfg = nx.config.backends.ultragraph
        return int(cfg.min_nodes), int(cfg.min_edges), int(cfg.linear_min_edges)
    except Exception:
        return (
            BackendInterface.DEFAULT_MIN_NODES,
            BackendInterface.DEFAULT_MIN_EDGES,
            BackendInterface.DEFAULT_LINEAR_MIN_EDGES,
        )


class BackendInterface:
    DEFAULT_MIN_NODES = 250
    DEFAULT_MIN_EDGES = 500
    DEFAULT_LINEAR_MIN_EDGES = 2500

    @staticmethod
    def convert_from_nx(
        G: Any,
        edge_attrs: dict[str, Any] | None = None,
        node_attrs: dict[str, Any] | None = None,
        preserve_edge_attrs: bool = False,
        preserve_node_attrs: bool = False,
        preserve_graph_attrs: bool = False,
        preserve_all_attrs: bool = False,
        name: str | None = None,
        graph_name: str | None = None,
    ) -> Any:
        if UltraDiGraph is None:
            raise RuntimeError(
                "nx_ultragraph._core extension not built; run `make build-py`."
            )
        if _is_backend_graph(G):
            return G
        if G.is_multigraph():
            raise NotImplementedError("MultiGraph/MultiDiGraph conversion is delegated to NetworkX")

        directed = bool(G.is_directed())
        ug = UltraDiGraph(capacity=G.number_of_nodes(), directed=directed)
        ug.add_nodes_from(G.nodes())

        weight_key, default_w = next(iter((edge_attrs or {}).items()), (None, 1.0))
        default_val = 1.0 if default_w is None else float(default_w)

        def _extract_w(d: dict[str, Any]) -> float:
            if not weight_key:
                return 1.0
            val = d.get(weight_key, default_val)
            return default_val if val is None else float(val)

        # Iterate G.adj / G.pred directly to preserve exact NetworkX neighbor insertion order
        # (ensures deterministic tie-breaking parity with nx.bidirectional_dijkstra / minimum_cycle_basis).
        ug.add_directed_adj_edges_from(
            (u, v, _extract_w(d))
            for u, nbrs in G.adj.items()
            for v, d in nbrs.items()
        )
        if directed:
            ug.set_in_adj_edges_from(
                (v, u, _extract_w(d))
                for v, nbrs in G.pred.items()
                for u, d in nbrs.items()
            )
        return ug

    @staticmethod
    def convert_to_nx(result: Any, *, name: str | None = None) -> Any:
        if _is_backend_graph(result) and hasattr(result, "nodes") and hasattr(result, "edges_with_weights"):
            G_nx = nx.DiGraph() if result.is_directed() else nx.Graph()
            G_nx.add_nodes_from(result.nodes())
            for u, v, w in result.edges_with_weights():
                G_nx.add_edge(u, v, weight=float(w))
            return G_nx
        return result

    @staticmethod
    def can_run(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool | str:
        if not hasattr(BackendInterface, name):
            return False
        bound = _bind_args(name, args, kwargs)
        G = bound.get("G")
        if G is None:
            return False
        if hasattr(G, "is_multigraph") and G.is_multigraph():
            return "MultiGraph/MultiDiGraph delegated to NetworkX"

        if name in {"shortest_path", "shortest_path_length", "all_pairs_dijkstra_path_length", "betweenness_centrality"}:
            if callable(bound.get("weight")):
                return "Dynamic callable edge weight functions require Python fallback"

        if name in {"all_pairs_shortest_path_length", "all_pairs_dijkstra_path_length"}:
            if bound.get("cutoff") is not None:
                return "All-pairs cutoff filtering delegated to NetworkX"

        if name == "betweenness_centrality":
            if bound.get("k") is not None:
                return "Sampled betweenness centrality (k != None) delegated to NetworkX"
        return True

    @staticmethod
    def should_run(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool | str:
        bound = _bind_args(name, args, kwargs)
        G = bound.get("G")
        if _is_backend_graph(G):
            return True
        if getattr(nx.utils.backends._dispatchable, "_is_testing", False):
            return True
        if G is None:
            return False

        min_nodes, min_edges, linear_min_edges = _get_thresholds()
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()

        is_superlinear = name in _SUPERLINEAR_ALGORITHMS or (
            name in {"shortest_path", "shortest_path_length"}
            and (
                bound.get("source") is None
                or bound.get("target") is None
                or bound.get("weight") is not None
            )
        )

        if name in _LINEAR_ALGORITHMS or not is_superlinear:
            if n_nodes < min_nodes and n_edges < linear_min_edges:
                return (
                    f"Linear algorithm '{name}' below conversion break-even "
                    f"({min_nodes} nodes / {linear_min_edges} edges)"
                )
            return True

        if n_nodes < min_nodes and n_edges < min_edges:
            return (
                f"Graph below conversion break-even threshold "
                f"({min_nodes} nodes / {min_edges} edges)"
            )
        return True

    @staticmethod
    def on_start_tests(items: list[Any]) -> None:
        """Marks intentionally unsupported upstream NetworkX tests during conformance runs."""
        import pytest

        xfail_reasons = {
            "test_topological_sort6": (
                "Backend converts input graph to an immutable snapshot; mid-iteration mutation of "
                "the original NetworkX graph is intentionally isolated."
            ),
        }
        xfail_prefixes = (
            "test_callable_weight",
            "test_multigraph_edge_keys",
        )
        for item in items:
            if item.name in xfail_reasons:
                item.add_marker(pytest.mark.xfail(reason=xfail_reasons[item.name]))
            elif any(item.name.startswith(p) for p in xfail_prefixes):
                item.add_marker(pytest.mark.xfail(reason="Delegated to NetworkX fallback by design"))

    @staticmethod
    def topological_sort(G: Any) -> Iterator[Any]:
        if not G.is_directed():
            raise nx.NetworkXError("Topological sort not defined on undirected graphs.")
        order = G.topological_sort()
        if order is None:
            raise nx.NetworkXUnfeasible("Graph contains a cycle or graph changed during iteration")
        yield from order

    @staticmethod
    def is_directed_acyclic_graph(G: Any) -> bool:
        if not G.is_directed():
            return False
        return bool(G.topological_sort() is not None)

    @staticmethod
    def has_path(G: Any, source: Any, target: Any) -> bool:
        try:
            return bool(G.shortest_path_len(source, target) is not None)
        except KeyError as exc:
            raise nx.NodeNotFound(str(exc)) from exc

    @staticmethod
    def all_pairs_shortest_path_length(G: Any, cutoff: Any = None) -> Iterator[tuple[Any, dict[Any, int]]]:
        if cutoff is not None:
            raise NotImplementedError("cutoff is delegated to NetworkX")
        for node in G.nodes():
            yield (
                node,
                G.single_source_shortest_path_lengths(
                    node, weighted=False, method="dijkstra", reverse=False
                ),
            )

    @staticmethod
    def all_pairs_dijkstra_path_length(
        G: Any, cutoff: Any = None, weight: Any = "weight"
    ) -> Iterator[tuple[Any, dict[Any, float]]]:
        if cutoff is not None:
            raise NotImplementedError("cutoff is delegated to NetworkX")
        weighted = weight is not None
        for node in G.nodes():
            yield (
                node,
                G.single_source_shortest_path_lengths(
                    node, weighted=weighted, method="dijkstra", reverse=False
                ),
            )

    @staticmethod
    def betweenness_centrality(
        G: Any,
        k: int | None = None,
        normalized: bool = True,
        weight: Any = None,
        endpoints: bool = False,
        seed: Any = None,
    ) -> dict[Any, float]:
        if k is not None:
            raise NotImplementedError("Sampled k betweenness_centrality is delegated to NetworkX")
        return G.betweenness_centrality_parallel(
            normalized=bool(normalized),
            weighted=(weight is not None),
            endpoints=bool(endpoints),
        )

    @staticmethod
    def shortest_path(
        G: Any,
        source: Any = None,
        target: Any = None,
        weight: Any = None,
        method: str = "dijkstra",
    ) -> Any:
        if method not in ("dijkstra", "bellman-ford"):
            raise ValueError(f"method not supported: {method}")

        weighted = weight is not None
        try:
            if source is not None and target is not None:
                if not weighted:
                    path = G.shortest_path(source, target)
                else:
                    res = G.weighted_shortest_path(source, target, method)
                    path = None if res is None else res[1]
                if path is None:
                    raise nx.NetworkXNoPath(f"No path between {source} and {target}.")
                return path

            if source is not None and target is None:
                return G.single_source_shortest_paths(
                    source, weighted=weighted, method=method, reverse=False
                )

            if source is None and target is not None:
                return G.single_source_shortest_paths(
                    target, weighted=weighted, method=method, reverse=True
                )

            if _NX_VERSION >= (3, 5):
                return (
                    (
                        node,
                        G.single_source_shortest_paths(
                            node, weighted=weighted, method=method, reverse=False
                        ),
                    )
                    for node in G.nodes()
                )
            all_paths = {}
            for node in G.nodes():
                all_paths[node] = G.single_source_shortest_paths(
                    node, weighted=weighted, method=method, reverse=False
                )
            return all_paths
        except KeyError as exc:
            raise nx.NodeNotFound(str(exc)) from exc
        except RuntimeError as exc:
            if "NEGATIVE_CYCLE" in str(exc):
                raise nx.NetworkXUnbounded("Negative cycle detected.") from exc
            raise

    @staticmethod
    def shortest_path_length(
        G: Any,
        source: Any = None,
        target: Any = None,
        weight: Any = None,
        method: str = "dijkstra",
    ) -> Any:
        if method not in ("dijkstra", "bellman-ford"):
            raise ValueError(f"method not supported: {method}")

        weighted = weight is not None
        try:
            if source is not None and target is not None:
                if not weighted:
                    dist = G.shortest_path_len(source, target)
                    if dist is None:
                        raise nx.NetworkXNoPath(f"No path between {source} and {target}.")
                    return int(dist)
                res = G.weighted_shortest_path(source, target, method)
                if res is None:
                    raise nx.NetworkXNoPath(f"No path between {source} and {target}.")
                return float(res[0])

            if source is not None and target is None:
                return G.single_source_shortest_path_lengths(
                    source, weighted=weighted, method=method, reverse=False
                )

            if source is None and target is not None:
                return G.single_source_shortest_path_lengths(
                    target, weighted=weighted, method=method, reverse=True
                )

            return (
                (
                    node,
                    G.single_source_shortest_path_lengths(
                        node, weighted=weighted, method=method, reverse=False
                    ),
                )
                for node in G.nodes()
            )
        except KeyError as exc:
            raise nx.NodeNotFound(str(exc)) from exc
        except RuntimeError as exc:
            if "NEGATIVE_CYCLE" in str(exc):
                raise nx.NetworkXUnbounded("Negative cycle detected.") from exc
            raise
