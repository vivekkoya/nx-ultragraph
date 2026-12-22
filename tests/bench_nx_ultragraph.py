"""Reproducible cold vs. warm latency & RSS benchmark comparing pure NetworkX vs. nx-ultragraph."""

from __future__ import annotations

import resource
import sys
import time
import networkx as nx

from nx_ultragraph import BackendInterface


def _max_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def run_benchmark(num_nodes: int = 5000, avg_deg: int = 8) -> None:
    print(f"Building DAG (V={num_nodes}, ~E={num_nodes * avg_deg})...")
    G_raw = nx.gnp_random_graph(num_nodes, avg_deg / num_nodes, directed=True, seed=42)
    DAG = nx.DiGraph((u, v, {"weight": float((u + v) % 9 + 1)}) for u, v in G_raw.edges() if u < v)
    DAG.add_nodes_from(range(num_nodes))

    t0 = time.perf_counter()
    _ = list(nx.topological_sort(DAG, backend="networkx"))
    t_nx_topo = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ug = BackendInterface.convert_from_nx(DAG, edge_attrs={"weight": 1.0})
    t_conv = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = list(BackendInterface.topological_sort(ug))
    t_ug_topo_warm = (time.perf_counter() - t0) * 1000.0

    # Dijkstra comparison (10 queries)
    pairs = [(i, num_nodes - 1 - i) for i in range(10)]
    t0 = time.perf_counter()
    for s, t in pairs:
        try:
            nx.shortest_path_length(DAG, s, t, weight="weight", backend="networkx")
        except nx.NetworkXNoPath:
            pass
    t_nx_dij = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for s, t in pairs:
        try:
            BackendInterface.shortest_path_length(ug, s, t, weight="weight", method="dijkstra")
        except nx.NetworkXNoPath:
            pass
    t_ug_dij = (time.perf_counter() - t0) * 1000.0

    print(f"  Convert NX -> UltraDiGraph : {t_conv:8.2f} ms")
    print(f"  TopoSort  (NetworkX)       : {t_nx_topo:8.2f} ms")
    print(f"  TopoSort  (Ultra Warm)     : {t_ug_topo_warm:8.2f} ms  ({t_nx_topo / max(t_ug_topo_warm, 1e-6):.1f}x)")
    print(f"  Dijkstra x10 (NetworkX)    : {t_nx_dij:8.2f} ms")
    print(f"  Dijkstra x10 (Ultra Warm)  : {t_ug_dij:8.2f} ms  ({t_nx_dij / max(t_ug_dij, 1e-6):.1f}x)")
    print(f"  Peak Process RSS           : {_max_rss_mb():8.2f} MiB")


if __name__ == "__main__":
    run_benchmark()
