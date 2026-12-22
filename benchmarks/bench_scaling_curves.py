"""Cold vs. Warm break-even scaling sweep for calibrating `BackendInterface.should_run`."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import networkx as nx

try:
    from nx_ultragraph import BackendInterface
    from nx_ultragraph import _core as _ug_core
except ImportError:
    BackendInterface = None  # type: ignore[assignment]
    _ug_core = None


def _ms(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate cold vs warm break-even curve for nx-ultragraph")
    parser.add_argument("--sizes", default="50,100,250,500,1000,2500,5000")
    parser.add_argument("--avg-deg", type=int, default=8)
    parser.add_argument("--out", default="benchmarks/results/scaling_curves.json")
    args = parser.parse_args()

    if BackendInterface is None or _ug_core is None:
        raise RuntimeError("Build nx_ultragraph._core first via `make build-py`")

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    rows = []

    print(f"{'V':>6} {'E':>8} | {'Conv(ms)':>9} | {'NX Topo':>9} {'UG Cold':>9} {'UG Warm':>9} | {'NX Dij10':>9} {'UG Dij10':>9}")
    print("-" * 86)

    for n in sizes:
        G_raw = nx.gnp_random_graph(n, min(args.avg_deg / max(n, 1), 0.5), directed=True, seed=42)
        DAG = nx.DiGraph((u, v, {"weight": float((u + v) % 9 + 1)}) for u, v in G_raw.edges() if u < v)
        DAG.add_nodes_from(range(n))

        t_nx_topo = _ms(lambda: list(nx.topological_sort(DAG, backend="networkx")))
        t0 = time.perf_counter()
        ug = BackendInterface.convert_from_nx(DAG, edge_attrs={"weight": 1.0})
        t_conv = (time.perf_counter() - t0) * 1000.0
        t_ug_topo = _ms(lambda: list(BackendInterface.topological_sort(ug)))

        pairs = [(i % n, (n - 1 - i) % n) for i in range(10)]
        def _nx_dij():
            for s, t in pairs:
                try:
                    nx.shortest_path_length(DAG, s, t, weight="weight", backend="networkx")
                except nx.NetworkXNoPath:
                    pass
        def _ug_dij():
            for s, t in pairs:
                try:
                    BackendInterface.shortest_path_length(ug, s, t, weight="weight", method="dijkstra")
                except nx.NetworkXNoPath:
                    pass

        t_nx_dij = _ms(_nx_dij)
        t_ug_dij = _ms(_ug_dij)

        print(
            f"{n:6d} {DAG.number_of_edges():8d} | {t_conv:9.2f} | "
            f"{t_nx_topo:9.2f} {t_conv + t_ug_topo:9.2f} {t_ug_topo:9.2f} | "
            f"{t_nx_dij:9.2f} {t_ug_dij:9.2f}"
        )
        rows.append(
            {
                "vertices": n,
                "edges": DAG.number_of_edges(),
                "convert_ms": round(t_conv, 3),
                "nx_topo_ms": round(t_nx_topo, 3),
                "ug_topo_cold_ms": round(t_conv + t_ug_topo, 3),
                "ug_topo_warm_ms": round(t_ug_topo, 3),
                "nx_dijkstra10_ms": round(t_nx_dij, 3),
                "ug_dijkstra10_warm_ms": round(t_ug_dij, 3),
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nScaling curve written to {out_path}")


if __name__ == "__main__":
    main()
