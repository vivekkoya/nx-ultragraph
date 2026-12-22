import networkx as nx
import numpy as np
import pytest

from nx_ultragraph import BackendInterface


def test_backend_can_run_gates():
    G_undir = nx.path_graph(10)
    assert BackendInterface.can_run("topological_sort", (G_undir,), {}) is True

    G_dir = nx.DiGraph([(0, 1), (1, 2)])
    assert BackendInterface.can_run("topological_sort", (G_dir,), {}) is True
    res_call = BackendInterface.can_run(
        "shortest_path", (G_dir,), {"source": 0, "target": 2, "weight": lambda u, v, d: 1.0}
    )
    assert isinstance(res_call, str)


def test_backend_should_run_cutoff():
    small = nx.DiGraph([(0, 1), (1, 2)])
    assert isinstance(BackendInterface.should_run("topological_sort", (small,), {}), str)

    large = nx.gnp_random_graph(300, 0.02, directed=True, seed=42)
    assert BackendInterface.should_run("topological_sort", (large,), {}) is True


def test_core_extension_if_compiled():
    core = pytest.importorskip("nx_ultragraph._core")

    ug = core.UltraDiGraph(capacity=10)
    ug.add_weighted_edges_from([("a", "b", 1.0), ("b", "c", 2.0), ("a", "c", 10.0)])
    assert ug.shortest_path("a", "c") == ["a", "c"]
    cost, path = ug.weighted_shortest_path("a", "c", "dijkstra")
    assert cost == pytest.approx(3.0)
    assert path == ["a", "b", "c"]
    assert ug.topological_sort()[0] == "a"

    mvcc = core.MvccUltraGraph(5)
    mvcc.stage_edge(0, 1, 1.0)
    mvcc.stage_edge(1, 4, 1.0)
    ep = mvcc.commit()
    obs_ep, path = mvcc.shortest_path_waitfree(0, 4)
    assert obs_ep == ep
    assert path == [0, 1, 4]

    lmap = core.LazyNodeMap([0.25, 0.5, 0.25])
    assert len(lmap) == 3
    assert np.isclose(lmap[1], 0.5)
    assert lmap.to_dict()[1] == pytest.approx(0.5)
