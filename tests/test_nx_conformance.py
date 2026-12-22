"""Comprehensive NetworkX 3.4+ conformance, differential fuzzing, and architecture suite."""

from __future__ import annotations

import concurrent.futures
import inspect
import random
from itertools import combinations

import networkx as nx
import numpy as np
import pytest

from nx_ultragraph import BackendInterface, get_info


def _consume(iterable):
    for _ in iterable:
        pass


def _validate_topological_order(G: nx.DiGraph, order: list) -> None:
    assert len(order) == G.number_of_nodes()
    assert set(order) == set(G.nodes())
    pos = {node: i for i, node in enumerate(order)}
    for u, v in G.edges():
        assert pos[u] < pos[v], f"Topological edge violated: {u}->{v}"


# ============================================================================
# 1. Plugin Contract & Entry-Point Metadata Conformance
# ============================================================================


def test_backend_info_contract():
    info = get_info()
    assert info["backend_name"] == "ultragraph"
    assert info["package"] == "nx_ultragraph"
    assert "default_config" in info
    assert info["default_config"]["min_nodes"] > 0
    assert info["default_config"]["min_edges"] > 0
    for fn_name in (
        "shortest_path",
        "shortest_path_length",
        "all_pairs_shortest_path_length",
        "all_pairs_dijkstra_path_length",
        "betweenness_centrality",
        "has_path",
        "topological_sort",
        "is_directed_acyclic_graph",
    ):
        assert fn_name in info["functions"]
        assert hasattr(BackendInterface, fn_name)


def test_can_run_positional_and_keyword_binding():
    G_dir = nx.DiGraph([(0, 1), (1, 2)])
    G_undir = nx.path_graph(5)
    G_multi = nx.MultiDiGraph([(0, 1), (0, 1)])

    # Positional arguments MUST bind properly (regression test for kwargs-only bug)
    assert BackendInterface.can_run("shortest_path", (G_dir, 0, 2), {}) is True
    assert BackendInterface.can_run("shortest_path", (G_undir, 0, 4), {}) is True
    assert BackendInterface.can_run("shortest_path", (G_dir, 0), {}) is True
    assert BackendInterface.can_run("shortest_path", (G_dir,), {"target": 2}) is True
    assert BackendInterface.can_run("shortest_path", (G_dir,), {}) is True

    # Callable weights & multigraphs cleanly delegate to NetworkX
    assert isinstance(
        BackendInterface.can_run("shortest_path", (G_dir, 0, 2, lambda u, v, d: 1.0), {}),
        str,
    )
    assert isinstance(BackendInterface.can_run("shortest_path", (G_multi, 0, 1), {}), str)
    assert isinstance(BackendInterface.can_run("topological_sort", (G_multi,), {}), str)


def test_should_run_thresholds_and_backend_bypass():
    small = nx.DiGraph([(0, 1), (1, 2)])
    assert isinstance(BackendInterface.should_run("topological_sort", (small,), {}), str)

    large = nx.gnp_random_graph(300, 0.02, directed=True, seed=7)
    assert BackendInterface.should_run("topological_sort", (large,), {}) is True

    core = pytest.importorskip("nx_ultragraph._core")
    ug = core.UltraDiGraph(capacity=4)
    assert BackendInterface.should_run("topological_sort", (ug,), {}) is True


# ============================================================================
# 2. Conversion Round-Trip Conformance (Isolated Nodes, Undirected, Weights)
# ============================================================================


def test_convert_roundtrip_preserves_isolated_nodes_and_weights():
    pytest.importorskip("nx_ultragraph._core")

    G = nx.DiGraph()
    G.add_nodes_from(["iso_1", ("tuple", 2), 99])
    G.add_edge("a", "b", cost=3.5)
    G.add_edge("b", "c")  # Missing 'cost' must default to 1.0

    ug = BackendInterface.convert_from_nx(G, edge_attrs={"cost": 1.0})
    assert ug.number_of_nodes() == G.number_of_nodes()
    assert ug.number_of_edges() == G.number_of_edges()
    assert ug.is_directed() is True

    G_back = BackendInterface.convert_to_nx(ug)
    assert isinstance(G_back, nx.DiGraph)
    assert set(G_back.nodes()) == set(G.nodes())
    assert G_back["a"]["b"]["weight"] == pytest.approx(3.5)
    assert G_back["b"]["c"]["weight"] == pytest.approx(1.0)


def test_convert_roundtrip_undirected_symmetry():
    pytest.importorskip("nx_ultragraph._core")

    G = nx.cycle_graph(7)
    G.add_node(99)  # isolated node
    ug = BackendInterface.convert_from_nx(G)
    assert ug.is_directed() is False
    assert ug.number_of_nodes() == 8
    assert ug.number_of_edges() == 7

    G_back = BackendInterface.convert_to_nx(ug)
    assert not G_back.is_directed()
    assert set(G_back.nodes()) == set(G.nodes())
    assert set(frozenset(e) for e in G_back.edges()) == set(frozenset(e) for e in G.edges())


# ============================================================================
# 3. Upstream NetworkX DAG Conformance (`test_dag.py` Parity)
# ============================================================================


def test_topological_sort_conformance_all_cases():
    pytest.importorskip("nx_ultragraph._core")

    # 3a. Empty, singleton, and isolated nodes
    empty_g = BackendInterface.convert_from_nx(nx.DiGraph())
    gen = BackendInterface.topological_sort(empty_g)
    assert inspect.isgenerator(gen)
    assert list(gen) == []

    iso_nx = nx.DiGraph()
    iso_nx.add_nodes_from(["x", "y", "z"])
    iso_nx.add_edge("x", "z")
    iso_ug = BackendInterface.convert_from_nx(iso_nx)
    _validate_topological_order(iso_nx, list(BackendInterface.topological_sort(iso_ug)))

    # 3b. Lazy generator exception on cyclic graph (upstream `test_topological_sort1/2`)
    cyclic = nx.DiGraph([(1, 2), (2, 3), (3, 1), (10, 11)])
    cyclic_ug = BackendInterface.convert_from_nx(cyclic)
    # Must NOT raise eagerly before iteration!
    lazy_iter = BackendInterface.topological_sort(cyclic_ug)
    assert inspect.isgenerator(lazy_iter)
    with pytest.raises(nx.NetworkXUnfeasible):
        _consume(lazy_iter)
    assert BackendInterface.is_directed_acyclic_graph(cyclic_ug) is False

    # 3c. Self-loop must raise NetworkXUnfeasible
    self_loop = nx.DiGraph([(1, 1)])
    self_loop_ug = BackendInterface.convert_from_nx(self_loop)
    with pytest.raises(nx.NetworkXUnfeasible):
        _consume(BackendInterface.topological_sort(self_loop_ug))
    assert BackendInterface.is_directed_acyclic_graph(self_loop_ug) is False

    # 3d. Undirected graph must raise NetworkXError lazily (upstream `test_topological_sort4`)
    undir = nx.Graph([(1, 2)])
    undir_ug = BackendInterface.convert_from_nx(undir)
    undir_iter = BackendInterface.topological_sort(undir_ug)
    with pytest.raises(nx.NetworkXError):
        _consume(undir_iter)
    assert BackendInterface.is_directed_acyclic_graph(undir_ug) is False

    # 3e. Multi-branch DAG (upstream `test_topological_sort3`)
    DG = nx.DiGraph()
    DG.add_edges_from([(1, i) for i in range(2, 5)])
    DG.add_edges_from([(2, i) for i in range(5, 9)])
    DG.add_edges_from([(6, i) for i in range(9, 12)])
    DG.add_edges_from([(4, i) for i in range(12, 15)])
    ug_dg = BackendInterface.convert_from_nx(DG)
    order = list(BackendInterface.topological_sort(ug_dg))
    _validate_topological_order(DG, order)
    for u, v in combinations(order, 2):
        assert not nx.has_path(DG, v, u)
    assert BackendInterface.is_directed_acyclic_graph(ug_dg) is True


# ============================================================================
# 4. Upstream NetworkX Shortest-Path Conformance (`test_generic.py` Parity)
# ============================================================================


def test_shortest_path_conformance_all_modes():
    pytest.importorskip("nx_ultragraph._core")

    cycle = nx.cycle_graph(7)
    dcycle = nx.cycle_graph(7, create_using=nx.DiGraph())
    grid = nx.convert_node_labels_to_integers(nx.grid_2d_graph(4, 4), first_label=1, ordering="sorted")

    neg_weights = nx.DiGraph()
    neg_weights.add_edge(0, 1, weight=1)
    neg_weights.add_edge(0, 2, weight=3)
    neg_weights.add_edge(1, 3, weight=1)
    neg_weights.add_edge(2, 3, weight=-2)

    neg_cycle = nx.DiGraph([(0, 1, {"weight": 1}), (1, 2, {"weight": -3}), (2, 0, {"weight": 1})])

    ug_cycle = BackendInterface.convert_from_nx(cycle, edge_attrs={"weight": 1.0})
    ug_dcycle = BackendInterface.convert_from_nx(dcycle, edge_attrs={"weight": 1.0})
    ug_grid = BackendInterface.convert_from_nx(grid, edge_attrs={"weight": 1.0})
    ug_neg = BackendInterface.convert_from_nx(neg_weights, edge_attrs={"weight": 1.0})
    ug_neg_cyc = BackendInterface.convert_from_nx(neg_cycle, edge_attrs={"weight": 1.0})

    # Single-pair unweighted & weighted
    assert BackendInterface.shortest_path(ug_cycle, 0, 3) == [0, 1, 2, 3]
    assert BackendInterface.shortest_path(ug_cycle, 0, 4) == [0, 6, 5, 4]
    assert BackendInterface.shortest_path(ug_dcycle, 0, 3) == [0, 1, 2, 3]
    assert BackendInterface.shortest_path(ug_cycle, 0, 4, weight="weight") == [0, 6, 5, 4]
    assert BackendInterface.shortest_path_length(ug_grid, 1, 12) == 5
    assert BackendInterface.shortest_path_length(ug_cycle, 0, 0) == 0
    assert BackendInterface.shortest_path(ug_cycle, 0, 0) == [0]

    # Negative weights: Bellman-Ford succeeds, Dijkstra rejects with ValueError
    assert BackendInterface.shortest_path(ug_neg, 0, 3, weight="weight", method="bellman-ford") == [0, 2, 3]
    assert BackendInterface.shortest_path_length(ug_neg, 0, 3, weight="weight", method="bellman-ford") == pytest.approx(1.0)
    with pytest.raises(ValueError):
        BackendInterface.shortest_path(ug_neg, 0, 3, weight="weight", method="dijkstra")

    # Negative cycle -> NetworkXUnbounded
    with pytest.raises(nx.NetworkXUnbounded):
        BackendInterface.shortest_path(ug_neg_cyc, 0, 2, weight="weight", method="bellman-ford")

    # Bad method, missing node, unreachable node
    with pytest.raises(ValueError):
        BackendInterface.shortest_path(ug_cycle, 0, 3, method="SPAM")
    with pytest.raises(nx.NodeNotFound):
        BackendInterface.shortest_path(ug_cycle, 99, 3)
    with pytest.raises(nx.NodeNotFound):
        BackendInterface.shortest_path(ug_cycle, 0, 99)

    disconn = nx.DiGraph([(0, 1), (2, 3)])
    ug_dis = BackendInterface.convert_from_nx(disconn)
    with pytest.raises(nx.NetworkXNoPath):
        BackendInterface.shortest_path(ug_dis, 0, 3)
    assert BackendInterface.has_path(ug_dis, 0, 1) is True
    assert BackendInterface.has_path(ug_dis, 0, 3) is False

    # Single-source, single-target, and all-pairs parity
    assert BackendInterface.shortest_path_length(ug_cycle, 0) == dict(nx.shortest_path_length(cycle, 0))
    assert BackendInterface.shortest_path(ug_dcycle, target=3) == nx.shortest_path(dcycle, target=3)
    assert dict(BackendInterface.shortest_path_length(ug_cycle)) == dict(nx.shortest_path_length(cycle))
    assert dict(BackendInterface.shortest_path(ug_cycle))[0][4] == [0, 6, 5, 4]


# ============================================================================
# 5. Live End-to-End NetworkX Dispatcher Integration (`backend="ultragraph"`)
# ============================================================================


def test_live_networkx_dispatch_if_installed():
    pytest.importorskip("nx_ultragraph._core")
    if "ultragraph" not in nx.utils.backends.backends:
        pytest.skip("Run `make build-py` to register networkx.backends entry point")

    G = nx.gnp_random_graph(40, 0.15, directed=True, seed=123)
    for u, v in G.edges():
        G[u][v]["weight"] = float((u + v) % 7 + 1)

    assert nx.has_path(G, 0, 5, backend="ultragraph") == nx.has_path(G, 0, 5, backend="networkx")
    if nx.has_path(G, 0, 5):
        d_ultra = nx.shortest_path_length(G, 0, 5, weight="weight", backend="ultragraph")
        d_nx = nx.shortest_path_length(G, 0, 5, weight="weight", backend="networkx")
        assert d_ultra == pytest.approx(d_nx)

    DAG = nx.DiGraph((u, v) for u, v in G.edges() if u < v)
    DAG.add_nodes_from(G.nodes())
    order = list(nx.topological_sort(DAG, backend="ultragraph"))
    _validate_topological_order(DAG, order)


# ============================================================================
# 6. Randomized Property-Based Differential Fuzzing (150 Random Graphs)
# ============================================================================


def test_differential_fuzz_against_networkx_150_graphs():
    pytest.importorskip("nx_ultragraph._core")
    rng = random.Random(20261127)

    for trial in range(150):
        n = rng.randint(1, 25)
        directed = rng.choice([True, False])
        G = nx.DiGraph() if directed else nx.Graph()
        G.add_nodes_from(range(n))

        for _ in range(rng.randint(0, n * 2)):
            u = rng.randrange(n)
            v = rng.randrange(n)
            w = round(rng.uniform(0.5, 10.0), 2)
            G.add_edge(u, v, weight=w)

        ug = BackendInterface.convert_from_nx(G, edge_attrs={"weight": 1.0})

        # 1. DAG & topological_sort equivalence
        if directed:
            nx_dag = nx.is_directed_acyclic_graph(G)
            assert BackendInterface.is_directed_acyclic_graph(ug) == nx_dag
            if nx_dag:
                _validate_topological_order(G, list(BackendInterface.topological_sort(ug)))
            else:
                with pytest.raises(nx.NetworkXUnfeasible):
                    _consume(BackendInterface.topological_sort(ug))

        # 2. Shortest-path & length equivalence (unweighted + Dijkstra + Bellman-Ford)
        s = rng.randrange(n)
        t = rng.randrange(n)
        assert BackendInterface.has_path(ug, s, t) == nx.has_path(G, s, t)

        if nx.has_path(G, s, t):
            assert BackendInterface.shortest_path_length(ug, s, t) == nx.shortest_path_length(G, s, t)
            p_unw = BackendInterface.shortest_path(ug, s, t)
            assert len(p_unw) - 1 == nx.shortest_path_length(G, s, t)
            assert p_unw[0] == s and p_unw[-1] == t

            d_dij = BackendInterface.shortest_path_length(ug, s, t, weight="weight", method="dijkstra")
            d_bf = BackendInterface.shortest_path_length(ug, s, t, weight="weight", method="bellman-ford")
            d_ref = nx.shortest_path_length(G, s, t, weight="weight", method="dijkstra")
            assert d_dij == pytest.approx(d_ref)
            assert d_bf == pytest.approx(d_ref)
        else:
            with pytest.raises(nx.NetworkXNoPath):
                BackendInterface.shortest_path(ug, s, t)


# ============================================================================
# 7. Multi-Architecture & Concurrent MVCC Thread-Safety Stress Test
# ============================================================================


def test_all_four_architectures_and_concurrent_mvcc():
    core = pytest.importorskip("nx_ultragraph._core")

    # Arch 2: Columnar NumPy + Rayon batch shortest-path lengths
    src = np.array([0, 1, 2, 0], dtype=np.uint64)
    dst = np.array([1, 2, 3, 3], dtype=np.uint64)
    w = np.array([1.0, 1.0, 1.0, 5.0], dtype=np.float64)
    col = core.ColumnarUltraGraph.from_numpy_edgelist(5, src, dst, w)
    dists = col.batch_shortest_path_lengths(
        np.array([0, 0, 4], dtype=np.uint64),
        np.array([3, 2, 0], dtype=np.uint64),
    )
    assert dists[0] == 1.0
    assert dists[1] == 2.0
    assert np.isinf(dists[2])

    # Arch 3: SemanticUltraGraph undirected + self-loop accounting
    sem = core.SemanticUltraGraph.from_undirected_edges(4, [(0, 1, 1.0), (2, 2, 3.0)])
    assert sem.is_directed() is False
    assert sem.number_of_nodes() == 4
    assert sem.self_loop_count() == 1

    # Arch 4: Wait-free MVCC under concurrent writer + 8 analytical readers
    mvcc = core.MvccUltraGraph(64)
    errors = []

    def writer():
        for i in range(63):
            mvcc.stage_edge(i, i + 1, 1.0)
            if i % 4 == 0:
                mvcc.commit()
        mvcc.commit()

    def reader():
        last_ep = 0
        for _ in range(200):
            ep, path = mvcc.shortest_path_waitfree(0, 63)
            if ep < last_ep:
                errors.append(f"Non-monotonic epoch: {ep} < {last_ep}")
            last_ep = ep
            if path is not None:
                assert path[0] == 0 and path[-1] == 63

    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
        futs = [pool.submit(writer)] + [pool.submit(reader) for _ in range(8)]
        for f in futs:
            f.result()
    assert not errors


# ============================================================================
# 8. Conversion Caching, Scalar Type Purity, & Hash-Collision Edge Cases
# ============================================================================


def test_python_hash_collision_and_equality_semantics():
    """Verifies UltraDiGraph resolves colliding __hash__ values without merging distinct keys."""
    pytest.importorskip("nx_ultragraph._core")

    class CollidingKey:
        def __init__(self, label: str):
            self.label = label
        def __hash__(self) -> int:
            return 42  # Deliberate 100% hash collision
        def __eq__(self, other: object) -> bool:
            return isinstance(other, CollidingKey) and self.label == other.label

    k1, k2, k3 = CollidingKey("alpha"), CollidingKey("beta"), CollidingKey("gamma")
    G = nx.DiGraph([(k1, k2), (k2, k3)])
    ug = BackendInterface.convert_from_nx(G)

    assert ug.number_of_nodes() == 3
    assert BackendInterface.shortest_path(ug, k1, k3) == [k1, k2, k3]
    assert BackendInterface.shortest_path_length(ug, k1, k3) == 2
    assert list(BackendInterface.topological_sort(ug)) == [k1, k2, k3]


def test_return_scalar_purity_no_numpy_scalars():
    """NetworkX's test harness rejects np.generic scalars; assert native Python int/float/bool."""
    pytest.importorskip("nx_ultragraph._core")

    G = nx.DiGraph([(0, 1, {"weight": 2.5}), (1, 2, {"weight": 1.5})])
    ug = BackendInterface.convert_from_nx(G, edge_attrs={"weight": 1.0})

    hp = BackendInterface.has_path(ug, 0, 2)
    is_dag = BackendInterface.is_directed_acyclic_graph(ug)
    d_unw = BackendInterface.shortest_path_length(ug, 0, 2)
    d_w = BackendInterface.shortest_path_length(ug, 0, 2, weight="weight")

    assert type(hp) is bool
    assert type(is_dag) is bool
    assert type(d_unw) is int
    assert type(d_w) is float
    assert not isinstance(d_unw, np.generic)
    assert not isinstance(d_w, np.generic)


def test_conversion_cache_invalidation_on_mutation():
    """Verifies nx.config.cache_converted_graphs=True invalidates cleanly on graph mutation."""
    pytest.importorskip("nx_ultragraph._core")
    if "ultragraph" not in nx.utils.backends.backends:
        pytest.skip("Run `make build-py` to register networkx.backends entry point")

    prev_cache = nx.config.cache_converted_graphs
    try:
        nx.config.cache_converted_graphs = True
        G = nx.DiGraph([(0, 1), (1, 2)])
        assert nx.is_directed_acyclic_graph(G, backend="ultragraph") is True
        assert nx.shortest_path_length(G, 0, 2, backend="ultragraph") == 2

        # Mutate G to introduce a shortcut and then a cycle; cache must not serve stale results
        G.add_edge(0, 2)
        assert nx.shortest_path_length(G, 0, 2, backend="ultragraph") == 1
        G.add_edge(2, 0)
        assert nx.is_directed_acyclic_graph(G, backend="ultragraph") is False
    finally:
        nx.config.cache_converted_graphs = prev_cache


def test_rayon_betweenness_and_all_pairs_matrix_conformance():
    """Verifies Rayon-parallel Brandes betweenness & all_pairs_lengths_matrix match NetworkX."""
    pytest.importorskip("nx_ultragraph._core")

    for directed in (True, False):
        G = nx.gnp_random_graph(35, 0.14, directed=directed, seed=42)
        for u, v in G.edges():
            G[u][v]["weight"] = float((u * 5 + v * 3) % 7 + 1)
        ug = BackendInterface.convert_from_nx(G, edge_attrs={"weight": 1.0})

        # Unweighted & weighted Brandes across normalized / endpoints combinations
        for normalized in (True, False):
            for weight in (None, "weight"):
                for endpoints in (False, True):
                    ref = nx.betweenness_centrality(
                        G, normalized=normalized, weight=weight, endpoints=endpoints, backend="networkx"
                    )
                    got = BackendInterface.betweenness_centrality(
                        ug, normalized=normalized, weight=weight, endpoints=endpoints
                    )
                    assert set(got.keys()) == set(ref.keys())
                    for node in ref:
                        assert type(got[node]) is float
                        assert got[node] == pytest.approx(ref[node], abs=1e-10)

        # All-pairs unweighted & weighted dict parity + zero-copy NumPy matrix parity
        ap_unw_ref = dict(nx.all_pairs_shortest_path_length(G, backend="networkx"))
        ap_unw_got = dict(BackendInterface.all_pairs_shortest_path_length(ug))
        assert ap_unw_got == ap_unw_ref

        ap_dij_ref = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight", backend="networkx"))
        ap_dij_got = dict(BackendInterface.all_pairs_dijkstra_path_length(ug, weight="weight"))
        assert ap_dij_got == ap_dij_ref

        mat_w = ug.all_pairs_lengths_matrix(weighted=True)
        assert mat_w.shape == (35, 35)
        for u, dists in ap_dij_ref.items():
            for v, d in dists.items():
                assert mat_w[u, v] == pytest.approx(d, abs=1e-10)


def test_minimum_cycle_basis_tiebreaking_conformance():
    """Regression test for upstream TestMinimumCycleBasis (exact bidirectional_dijkstra tie-breaking)."""
    pytest.importorskip("nx_ultragraph._core")
    if "ultragraph" not in nx.utils.backends.backends:
        pytest.skip("Run `make build-py` to register networkx.backends entry point")

    # 1. Diamond graph (unweighted & weighted)
    T = nx.Graph()
    nx.add_cycle(T, [1, 2, 3, 4], weight=1)
    T.add_edge(2, 4, weight=5)
    ug_t = BackendInterface.convert_from_nx(T, edge_attrs={"weight": 1.0})
    assert BackendInterface.shortest_path(ug_t, 1, 3, weight="weight") == nx.shortest_path(
        T, 1, 3, weight="weight", backend="networkx"
    )

    # 2. Full path-for-path parity with nx.bidirectional_dijkstra on lifted cycle graphs
    for G in (T, nx.petersen_graph()):
        for u, v in G.edges():
            G[u][v].setdefault("weight", 1.0)
        ug = BackendInterface.convert_from_nx(G, edge_attrs={"weight": 1.0})
        nodes = list(G.nodes())
        for s in nodes[:4]:
            for t in nodes[-4:]:
                ref = nx.shortest_path(G, s, t, weight="weight", method="dijkstra", backend="networkx")
                got = BackendInterface.shortest_path(ug, s, t, weight="weight", method="dijkstra")
                assert got == ref


def test_v20_partitioned_mvcc_and_v21_snapshot_log():
    """Verifies v20 RapidStore PartitionedMvccUltraGraph & v21 RadixGraph Snapshot-Log."""
    core = pytest.importorskip("nx_ultragraph._core")

    pmvcc = core.PartitionedMvccUltraGraph(16, num_partitions=4)
    assert pmvcc.num_partitions() == 4
    pid0, e0 = pmvcc.stage_edge(0, 5, 1.0)
    pid1, e1 = pmvcc.stage_edge(5, 10, 1.0)
    pid2, _ = pmvcc.stage_edge(10, 15, 1.0)
    assert pid0 != pid1 and pid1 != pid2
    assert e0 == 1 and e1 == 1

    assert pmvcc.shortest_path_waitfree(0, 15) is None
    assert pmvcc.commit_partition(pid0) == 1
    assert pmvcc.partition_epoch(pid0) == 1
    assert pmvcc.partition_epoch(pid1) == 0

    pmvcc.commit_all()
    assert pmvcc.shortest_path_waitfree(0, 15) == [0, 5, 10, 15]

    ug = core.UltraDiGraph(capacity=8, directed=True)
    ug.add_weighted_edges_from([(0, 1, 2.0), (1, 2, 2.0), (2, 3, 2.0)])
    assert ug.topological_sort() == [0, 1, 2, 3]
    fc_before = ug.freeze_count()

    assert ug.append_edge_snapshot_log(0, 3, 1.0) == 1
    assert ug.snapshot_log_len() == 1
    assert ug.freeze_count() == fc_before

    dist, path = ug.weighted_shortest_path(0, 3, "dijkstra")
    assert dist == pytest.approx(1.0)
    assert path == [0, 3]
    assert ug.freeze_count() == fc_before

    assert ug.shortest_path_len(0, 3) == 1
    assert ug.snapshot_log_len() == 0
    assert ug.freeze_count() == fc_before + 1


def test_v30_pure_shared_nothing_tpc_graph_conformance():
    """Verifies PureTpcGraph (Pure Shared-Nothing TPC over SPSC rings) matches NetworkX."""
    core = pytest.importorskip("nx_ultragraph._core")

    G = nx.gnp_random_graph(32, 0.15, directed=True, seed=77)
    edges = [(int(u), int(v), 1.0) for u, v in G.edges()]
    tpc = core.PureTpcGraph.from_edges(32, edges, num_cores=4)
    assert tpc.number_of_nodes() == 32
    assert tpc.num_cores() == 4

    for s in range(0, 32, 4):
        for t in range(1, 32, 5):
            got = tpc.shortest_path_tpc(s, t)
            try:
                ref_len = nx.shortest_path_length(G, s, t, backend="networkx")
                assert got is not None
                assert got[0] == s and got[-1] == t
                assert len(got) - 1 == ref_len
            except nx.NetworkXNoPath:
                assert got is None

    ranks = tpc.pagerank_tpc(damping=0.85, max_iters=40, tol=1e-6)
    assert len(ranks) == 32
    assert sum(ranks) == pytest.approx(1.0, abs=1e-3)
    assert tpc.spsc_messages_transferred() > 0
