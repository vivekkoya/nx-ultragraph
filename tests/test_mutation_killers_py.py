"""Comprehensive Python mutation-killing suite covering 100% of `interface.py`, `_info.py`, and `proxy.py`."""

from __future__ import annotations

import inspect
import networkx as nx
import pytest

import nx_ultragraph.interface as iface
from nx_ultragraph import BackendInterface, HyperGraphProxy, get_info
from nx_ultragraph.interface import _bind_args, _is_backend_graph, _parse_nx_version


class _MockCoreGraph:
    __networkx_backend__ = "ultragraph"

    def __init__(self, directed: bool = True, cyclic: bool = False):
        self._directed = directed
        self._cyclic = cyclic
        self._nodes = [0, 1, 2]
        self._edges = [(0, 1, 2.0), (1, 2, 3.0)]
        self.calls: list[tuple] = []

    def is_directed(self) -> bool:
        return self._directed

    def is_multigraph(self) -> bool:
        return False

    def number_of_nodes(self) -> int:
        return len(self._nodes)

    def number_of_edges(self) -> int:
        return len(self._edges)

    def nodes(self):
        return list(self._nodes)

    def edges_with_weights(self):
        return list(self._edges)

    def topological_sort(self):
        return None if self._cyclic else [0, 1, 2]

    def shortest_path(self, s, t):
        self.calls.append(("shortest_path", s, t))
        if s == 99:
            raise KeyError("missing")
        return None if t == 88 else [0, 1, 2]

    def shortest_path_len(self, s, t):
        self.calls.append(("shortest_path_len", s, t))
        if s == 99:
            raise KeyError("missing")
        return None if t == 88 else 2

    def weighted_shortest_path(self, s, t, method):
        self.calls.append(("weighted_shortest_path", s, t, method))
        if s == 99:
            raise KeyError("missing")
        if method == "bellman-ford" and s == 77:
            raise RuntimeError("NEGATIVE_CYCLE")
        if s == 66:
            raise RuntimeError("OTHER_FAILURE")
        return None if t == 88 else (5.0, [0, 1, 2])

    def single_source_shortest_paths(self, node, weighted=False, method="dijkstra", reverse=False):
        self.calls.append(("ss_paths", node, weighted, method, reverse))
        if node == 99:
            raise KeyError("missing")
        if node == 77:
            raise RuntimeError("NEGATIVE_CYCLE")
        return {node: [node], "meta": (weighted, method, reverse)}

    def single_source_shortest_path_lengths(self, node, weighted=False, method="dijkstra", reverse=False):
        self.calls.append(("ss_lens", node, weighted, method, reverse))
        if node == 99:
            raise KeyError("missing")
        if node == 77:
            raise RuntimeError("NEGATIVE_CYCLE")
        return {node: 0, "meta": (weighted, method, reverse)}

    def betweenness_centrality_parallel(self, normalized=True, weighted=False, endpoints=False):
        self.calls.append(("betweenness", normalized, weighted, endpoints))
        return {"flags": (normalized, weighted, endpoints)}


class _RecordingUltraDiGraph:
    __networkx_backend__ = "ultragraph"

    def __init__(self, capacity=None, directed=True):
        self.capacity = capacity
        self.directed = directed
        self.added_nodes: list = []
        self.adj_edges: list = []
        self.in_edges: list = []

    def add_nodes_from(self, nodes):
        self.added_nodes = list(nodes)

    def add_directed_adj_edges_from(self, edges):
        self.adj_edges = list(edges)

    def set_in_adj_edges_from(self, edges):
        self.in_edges = list(edges)


def test_parse_nx_version_kills_regex_mutants():
    assert _parse_nx_version("3.4.2") == (3, 4)
    assert _parse_nx_version("3.5rc0") == (3, 5)
    assert _parse_nx_version("3.6.0.dev0") == (3, 6)
    assert _parse_nx_version("invalid") == (3, 4)


def test_backend_info_exact_metadata_kills_mutants():
    info = get_info()
    assert info["backend_name"] == "ultragraph"
    assert info["project"] == "nx-ultragraph"
    assert info["package"] == "nx_ultragraph"
    assert info["default_config"] == {
        "min_nodes": 250,
        "min_edges": 500,
        "linear_min_edges": 2500,
    }
    assert set(info["functions"].keys()) == {
        "shortest_path",
        "shortest_path_length",
        "all_pairs_shortest_path_length",
        "all_pairs_dijkstra_path_length",
        "betweenness_centrality",
        "has_path",
        "topological_sort",
        "is_directed_acyclic_graph",
    }


def test_hyper_graph_proxy_kills_all_mutants():
    mock = _MockCoreGraph(directed=True)
    p_default = HyperGraphProxy(mock)
    assert p_default.__networkx_backend__ == "ultragraph"
    assert p_default.is_directed() is True
    assert p_default.is_multigraph() is False
    assert p_default.number_of_nodes() == 3
    assert len(p_default) == 3

    p_undir = HyperGraphProxy(mock, directed=False)
    assert p_undir.is_directed() is False


def test_convert_from_nx_kills_all_mutants():
    orig_cls = iface.UltraDiGraph
    try:
        # 1. Missing compiled extension raises RuntimeError
        iface.UltraDiGraph = None
        with pytest.raises(RuntimeError):
            BackendInterface.convert_from_nx(nx.DiGraph())

        # 2. Installed extension path with recording mock
        iface.UltraDiGraph = _RecordingUltraDiGraph

        # Backend graph passthrough
        existing = _MockCoreGraph()
        assert BackendInterface.convert_from_nx(existing) is existing

        # MultiGraph rejected
        with pytest.raises(NotImplementedError):
            BackendInterface.convert_from_nx(nx.MultiDiGraph([(0, 1)]))

        # Directed graph with explicit weight, None weight, and missing weight
        G = nx.DiGraph()
        G.add_nodes_from(["iso", "a", "b", "c"])
        G.add_edge("a", "b", w=4.5)
        G.add_edge("b", "c", w=None)
        G.add_edge("a", "c")

        ug = BackendInterface.convert_from_nx(G, edge_attrs={"w": 2.5})
        assert ug.directed is True
        assert ug.added_nodes == ["iso", "a", "b", "c"]
        assert ("a", "b", 4.5) in ug.adj_edges
        assert ("b", "c", 2.5) in ug.adj_edges
        assert ("a", "c", 2.5) in ug.adj_edges
        assert ("b", "a", 4.5) in ug.in_edges

        # default_w = None must fall back to 1.0
        ug_none_default = BackendInterface.convert_from_nx(G, edge_attrs={"w": None})
        assert ("a", "c", 1.0) in ug_none_default.adj_edges

        # No edge_attrs -> unit 1.0 weights
        ug_unw = BackendInterface.convert_from_nx(G, edge_attrs=None)
        assert ("a", "b", 1.0) in ug_unw.adj_edges

        # Undirected graph must NOT call set_in_adj_edges_from
        U = nx.Graph([(0, 1)])
        ug_u = BackendInterface.convert_from_nx(U)
        assert ug_u.directed is False
        assert ug_u.in_edges == []
    finally:
        iface.UltraDiGraph = orig_cls


def test_can_run_and_should_run_exact_boundaries():
    assert BackendInterface.can_run("nonexistent_algo", (nx.DiGraph(),), {}) is False
    assert BackendInterface.can_run("topological_sort", (), {}) is False
    assert BackendInterface.should_run("topological_sort", (), {}) is False

    G_dir = nx.DiGraph([(0, 1), (1, 2)])
    # can_run gates for cutoff, k, callable weights, and multigraphs
    assert BackendInterface.can_run("all_pairs_shortest_path_length", (G_dir,), {}) is True
    assert isinstance(BackendInterface.can_run("all_pairs_shortest_path_length", (G_dir, 2), {}), str)
    assert BackendInterface.can_run("all_pairs_dijkstra_path_length", (G_dir,), {}) is True
    assert isinstance(BackendInterface.can_run("all_pairs_dijkstra_path_length", (G_dir, 3), {}), str)
    assert isinstance(
        BackendInterface.can_run("all_pairs_dijkstra_path_length", (G_dir,), {"weight": lambda u, v, d: 1.0}),
        str,
    )
    assert BackendInterface.can_run("betweenness_centrality", (G_dir,), {}) is True
    assert isinstance(BackendInterface.can_run("betweenness_centrality", (G_dir, 2), {}), str)
    assert isinstance(
        BackendInterface.can_run("betweenness_centrality", (G_dir,), {"weight": lambda u, v, d: 1.0}),
        str,
    )
    assert isinstance(BackendInterface.can_run("topological_sort", (nx.MultiGraph(),), {}), str)

    # Backend graph always bypasses threshold
    mock_g = _MockCoreGraph()
    assert _is_backend_graph(mock_g) is True
    assert _is_backend_graph(nx.DiGraph()) is False
    assert BackendInterface.should_run("topological_sort", (mock_g,), {}) is True

    # _is_testing override forces True even on tiny graphs, and missing attr defaults to False
    prev_testing = nx.utils.backends._dispatchable._is_testing
    try:
        nx.utils.backends._dispatchable._is_testing = True
        assert BackendInterface.should_run("topological_sort", (nx.DiGraph(),), {}) is True
    finally:
        nx.utils.backends._dispatchable._is_testing = prev_testing

    orig_disp = nx.utils.backends._dispatchable
    try:
        nx.utils.backends._dispatchable = object()
        assert isinstance(BackendInterface.should_run("topological_sort", (nx.DiGraph(),), {}), str)
    finally:
        nx.utils.backends._dispatchable = orig_disp

    # Exact node boundary: 249 (< 250) rejected, 250 (>= 250) accepted for both linear & superlinear
    g_249 = nx.empty_graph(249, create_using=nx.DiGraph)
    g_250 = nx.empty_graph(250, create_using=nx.DiGraph)
    assert isinstance(BackendInterface.should_run("topological_sort", (g_249,), {}), str)
    assert BackendInterface.should_run("topological_sort", (g_250,), {}) is True
    assert isinstance(BackendInterface.should_run("betweenness_centrality", (g_249,), {}), str)
    assert BackendInterface.should_run("betweenness_centrality", (g_250,), {}) is True

    # Exact superlinear edge boundary: 499 rejected, 500 accepted
    def _graph_with_edges(n_nodes: int, n_edges: int) -> nx.DiGraph:
        g = nx.DiGraph()
        g.add_nodes_from(range(n_nodes))
        count = 0
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i != j and count < n_edges:
                    g.add_edge(i, j, weight=1.0)
                    count += 1
        assert g.number_of_edges() == n_edges
        return g

    g_e499 = _graph_with_edges(60, 499)
    g_e500 = _graph_with_edges(60, 500)
    assert isinstance(BackendInterface.should_run("betweenness_centrality", (g_e499,), {}), str)
    assert BackendInterface.should_run("betweenness_centrality", (g_e500,), {}) is True
    assert BackendInterface.should_run("shortest_path", (g_e500, 0, 1, "weight"), {}) is True
    assert BackendInterface.should_run("shortest_path", (g_e500, 0, None, None), {}) is True
    assert BackendInterface.should_run("shortest_path", (g_e500, None, 1, None), {}) is True
    # Unweighted single-pair shortest_path is linear -> rejected at 500 edges (< 2500)
    assert isinstance(BackendInterface.should_run("shortest_path", (g_e500, 0, 1, None), {}), str)
    assert isinstance(BackendInterface.should_run("topological_sort", (g_e500,), {}), str)

    # Exact linear edge boundary: 2499 rejected, 2500 accepted
    g_e2499 = _graph_with_edges(60, 2499)
    g_e2500 = _graph_with_edges(60, 2500)
    assert isinstance(BackendInterface.should_run("topological_sort", (g_e2499,), {}), str)
    assert BackendInterface.should_run("topological_sort", (g_e2500,), {}) is True


def test_all_interface_methods_on_mock_core_kill_mutants():
    # convert_to_nx guards
    assert BackendInterface.convert_to_nx([1, 2, 3]) == [1, 2, 3]

    class _PartialBackend:
        __networkx_backend__ = "ultragraph"
    pb = _PartialBackend()
    assert BackendInterface.convert_to_nx(pb) is pb

    g_dir = BackendInterface.convert_to_nx(_MockCoreGraph(directed=True))
    assert isinstance(g_dir, nx.DiGraph)
    assert g_dir[0][1]["weight"] == 2.0
    g_undir = BackendInterface.convert_to_nx(_MockCoreGraph(directed=False))
    assert not g_undir.is_directed()

    # topological_sort & is_directed_acyclic_graph
    mock_dag = _MockCoreGraph(directed=True, cyclic=False)
    mock_cyc = _MockCoreGraph(directed=True, cyclic=True)
    mock_und = _MockCoreGraph(directed=False, cyclic=False)

    assert list(BackendInterface.topological_sort(mock_dag)) == [0, 1, 2]
    assert BackendInterface.is_directed_acyclic_graph(mock_dag) is True
    assert BackendInterface.is_directed_acyclic_graph(mock_cyc) is False
    assert BackendInterface.is_directed_acyclic_graph(mock_und) is False

    with pytest.raises(nx.NetworkXUnfeasible):
        list(BackendInterface.topological_sort(mock_cyc))
    with pytest.raises(nx.NetworkXError):
        list(BackendInterface.topological_sort(mock_und))

    # has_path
    assert BackendInterface.has_path(mock_dag, 0, 2) is True
    assert BackendInterface.has_path(mock_dag, 0, 88) is False
    with pytest.raises(nx.NodeNotFound):
        BackendInterface.has_path(mock_dag, 99, 1)

    # all_pairs_shortest_path_length & all_pairs_dijkstra_path_length
    with pytest.raises(NotImplementedError):
        list(BackendInterface.all_pairs_shortest_path_length(mock_dag, cutoff=2))
    ap_bfs = dict(BackendInterface.all_pairs_shortest_path_length(mock_dag))
    assert ap_bfs[0]["meta"] == (False, "dijkstra", False)

    with pytest.raises(NotImplementedError):
        list(BackendInterface.all_pairs_dijkstra_path_length(mock_dag, cutoff=2))
    ap_dij_w = dict(BackendInterface.all_pairs_dijkstra_path_length(mock_dag, weight="weight"))
    assert ap_dij_w[0]["meta"] == (True, "dijkstra", False)
    ap_dij_u = dict(BackendInterface.all_pairs_dijkstra_path_length(mock_dag, weight=None))
    assert ap_dij_u[0]["meta"] == (False, "dijkstra", False)

    # betweenness_centrality
    with pytest.raises(NotImplementedError):
        BackendInterface.betweenness_centrality(mock_dag, k=2)
    assert BackendInterface.betweenness_centrality(mock_dag)["flags"] == (True, False, False)
    assert BackendInterface.betweenness_centrality(
        mock_dag, normalized=False, weight="w", endpoints=True
    )["flags"] == (False, True, True)

    # shortest_path: all 4 modes + errors + NX 3.4 vs 3.5+ boundary
    assert BackendInterface.shortest_path(mock_dag, 0, 2) == [0, 1, 2]
    assert BackendInterface.shortest_path(mock_dag, 0, 2, weight="w") == [0, 1, 2]
    with pytest.raises(nx.NetworkXNoPath):
        BackendInterface.shortest_path(mock_dag, 0, 88)
    with pytest.raises(nx.NetworkXNoPath):
        BackendInterface.shortest_path(mock_dag, 0, 88, weight="w")
    with pytest.raises(nx.NodeNotFound):
        BackendInterface.shortest_path(mock_dag, 99, 2)
    with pytest.raises(nx.NetworkXUnbounded):
        BackendInterface.shortest_path(mock_dag, 77, 1, weight="w", method="bellman-ford")
    with pytest.raises(RuntimeError, match="OTHER_FAILURE"):
        BackendInterface.shortest_path(mock_dag, 66, 1, weight="w", method="bellman-ford")
    with pytest.raises(ValueError):
        BackendInterface.shortest_path(mock_dag, 0, 2, method="invalid")

    ss_out = BackendInterface.shortest_path(mock_dag, source=0, weight="w")
    assert ss_out["meta"] == (True, "dijkstra", False)
    st_out = BackendInterface.shortest_path(mock_dag, target=2, weight=None)
    assert st_out["meta"] == (False, "dijkstra", True)

    orig_ver = iface._NX_VERSION
    try:
        iface._NX_VERSION = (3, 4)
        ap_34 = BackendInterface.shortest_path(mock_dag)
        assert isinstance(ap_34, dict) and ap_34[0]["meta"] == (False, "dijkstra", False)

        iface._NX_VERSION = (3, 5)
        ap_35 = BackendInterface.shortest_path(mock_dag)
        assert inspect.isgenerator(ap_35)
        assert dict(ap_35)[0]["meta"] == (False, "dijkstra", False)

        iface._NX_VERSION = (4, 0)
        assert inspect.isgenerator(BackendInterface.shortest_path(mock_dag))
    finally:
        iface._NX_VERSION = orig_ver

    # shortest_path_length: all 4 modes + scalar types + errors
    d_unw = BackendInterface.shortest_path_length(mock_dag, 0, 2)
    assert type(d_unw) is int and d_unw == 2
    d_w = BackendInterface.shortest_path_length(mock_dag, 0, 2, weight="w")
    assert type(d_w) is float and d_w == 5.0
    with pytest.raises(nx.NetworkXNoPath):
        BackendInterface.shortest_path_length(mock_dag, 0, 88)
    with pytest.raises(nx.NetworkXNoPath):
        BackendInterface.shortest_path_length(mock_dag, 0, 88, weight="w")
    with pytest.raises(nx.NodeNotFound):
        BackendInterface.shortest_path_length(mock_dag, 99, 2)
    with pytest.raises(nx.NetworkXUnbounded):
        BackendInterface.shortest_path_length(mock_dag, 77, 1, weight="w", method="bellman-ford")
    with pytest.raises(RuntimeError, match="OTHER_FAILURE"):
        BackendInterface.shortest_path_length(mock_dag, 66, 1, weight="w", method="bellman-ford")
    with pytest.raises(ValueError):
        BackendInterface.shortest_path_length(mock_dag, 0, 1, method="invalid")

    ssl_out = BackendInterface.shortest_path_length(mock_dag, source=0, weight="w")
    assert ssl_out["meta"] == (True, "dijkstra", False)
    stl_out = BackendInterface.shortest_path_length(mock_dag, target=2, weight=None)
    assert stl_out["meta"] == (False, "dijkstra", True)
    apl_gen = BackendInterface.shortest_path_length(mock_dag)
    assert inspect.isgenerator(apl_gen)
    assert dict(apl_gen)[0]["meta"] == (False, "dijkstra", False)


def test_on_start_tests_marks_exact_targets():
    class FakeItem:
        def __init__(self, name: str):
            self.name = name
            self.markers = []
        def add_marker(self, marker):
            self.markers.append(marker)

    items = [
        FakeItem("test_topological_sort6"),
        FakeItem("test_callable_weight_dijkstra"),
        FakeItem("test_multigraph_edge_keys_path"),
        FakeItem("test_topological_sort1"),
    ]
    BackendInterface.on_start_tests(items)
    assert len(items[0].markers) == 1
    assert len(items[1].markers) == 1
    assert len(items[2].markers) == 1
    assert len(items[3].markers) == 0


def test_bind_args_fallback_on_unknown_function():
    G = nx.DiGraph()
    bound = _bind_args("custom_unknown", (G,), {"alpha": 0.85})
    assert bound["G"] is G and bound["alpha"] == 0.85
