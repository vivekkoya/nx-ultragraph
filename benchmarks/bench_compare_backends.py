"""Head-to-head benchmark: Vanilla NetworkX vs. nx_parallel.ParallelGraph vs. nx-ultragraph.

Outputs aligned comparison tables to stdout and writes structured JSON, CSV, and Markdown
reports into `benchmarks/results/`.

If `nx-parallel` is installed (requires Python >= 3.12), uses `nx_parallel.ParallelGraph(G)`
directly. Otherwise falls back transparently to a `joblib` reference implementation using
the exact same node-chunking strategy so benchmarks run cleanly on Python 3.10–3.14.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Callable

import networkx as nx
from networkx.algorithms.centrality import betweenness as nx_bt

try:
    from joblib import Parallel, delayed, parallel_config
except ImportError:
    Parallel = None  # type: ignore[assignment]
    delayed = None  # type: ignore[assignment]
    parallel_config = None  # type: ignore[assignment]

try:
    import nx_parallel as nxp
except ImportError:
    nxp = None  # type: ignore[assignment]

try:
    from nx_ultragraph import BackendInterface
    from nx_ultragraph import _core as _ug_core
except ImportError:
    BackendInterface = None  # type: ignore[assignment]
    _ug_core = None


def _max_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0 * 1024.0) if sys.platform == "darwin" else r / 1024.0


def _time_ms(fn: Callable[[], Any]) -> tuple[float, Any]:
    t0 = time.perf_counter()
    res = fn()
    return (time.perf_counter() - t0) * 1000.0, res


def _chunk_nodes(nodes: list[Any], n_jobs: int) -> list[list[Any]]:
    k, m = divmod(len(nodes), n_jobs)
    return [
        nodes[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)]
        for i in range(n_jobs)
        if i * k + min(i, m) < (i + 1) * k + min(i + 1, m)
    ]


def _joblib_apsp_len(G: nx.Graph, n_jobs: int, prefer: str, weighted: bool) -> dict[Any, dict]:
    chunks = _chunk_nodes(list(G.nodes()), n_jobs)

    def _work(chunk: list[Any]):
        if weighted:
            return [(u, dict(nx.single_source_dijkstra_path_length(G, u, weight="weight"))) for u in chunk]
        return [(u, dict(nx.single_source_shortest_path_length(G, u))) for u in chunk]

    out: dict[Any, dict] = {}
    for part in Parallel(n_jobs=n_jobs, prefer=prefer)(delayed(_work)(c) for c in chunks):
        for u, d in part:
            out[u] = d
    return out


def _joblib_betweenness(G: nx.Graph, n_jobs: int, prefer: str, weighted: bool) -> dict[Any, float]:
    nodes = list(G.nodes())
    chunks = _chunk_nodes(nodes, n_jobs)

    def _work(chunk: list[Any]):
        local = dict.fromkeys(G, 0.0)
        for s in chunk:
            if weighted:
                S, P, sigma, _ = nx_bt._single_source_dijkstra_path_basic(G, s, "weight")
            else:
                S, P, sigma, _ = nx_bt._single_source_shortest_path_basic(G, s)
            local, _ = nx_bt._accumulate_basic(local, S, P, sigma, s)
        return local

    bt = dict.fromkeys(G, 0.0)
    for part in Parallel(n_jobs=n_jobs, prefer=prefer)(delayed(_work)(c) for c in chunks):
        for k, v in part.items():
            bt[k] += v
    return nx_bt._rescale(bt, len(G), normalized=True, directed=G.is_directed(), k=None, endpoints=False)


def _run_parallel_algo(
    algo: str, G: nx.Graph, H_par: Any, n_jobs: int, joblib_backend: str
) -> tuple[float, Any]:
    if nxp is not None and H_par is not None and parallel_config is not None:
        with parallel_config(backend=joblib_backend, n_jobs=n_jobs):
            if algo == "apsp_unweighted":
                return _time_ms(lambda: dict(nx.all_pairs_shortest_path_length(H_par)))
            if algo == "apsp_dijkstra":
                return _time_ms(lambda: dict(nx.all_pairs_dijkstra_path_length(H_par, weight="weight")))
            if algo == "betweenness_unweighted":
                return _time_ms(lambda: nx.betweenness_centrality(H_par, normalized=True))
            if algo == "betweenness_weighted":
                return _time_ms(lambda: nx.betweenness_centrality(H_par, normalized=True, weight="weight"))
    if Parallel is None:
        return (float("nan"), None)
    prefer = "threads" if joblib_backend == "threading" else "processes"
    if algo == "apsp_unweighted":
        return _time_ms(lambda: _joblib_apsp_len(G, n_jobs, prefer, weighted=False))
    if algo == "apsp_dijkstra":
        return _time_ms(lambda: _joblib_apsp_len(G, n_jobs, prefer, weighted=True))
    if algo == "betweenness_unweighted":
        return _time_ms(lambda: _joblib_betweenness(G, n_jobs, prefer, weighted=False))
    if algo == "betweenness_weighted":
        return _time_ms(lambda: _joblib_betweenness(G, n_jobs, prefer, weighted=True))
    raise ValueError(algo)


def _fmt_speedup(base: float, val: float | None) -> str:
    if val is None or val != val or val <= 0:
        return "N/A"
    return f"{val:7.1f}ms ({base / val:5.1f}x)"


def benchmark_graph(
    label: str,
    G: nx.Graph,
    n_jobs: int,
    include_threads: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    H_par = nxp.ParallelGraph(G) if nxp is not None else None

    ug = None
    t_conv = float("nan")
    if BackendInterface is not None and _ug_core is not None:
        t_conv, ug = _time_ms(lambda: BackendInterface.convert_from_nx(G, edge_attrs={"weight": 1.0}))

    par_tag = "nx_parallel" if nxp is not None else "joblib_ref"
    print(
        f"\n=== {label} (V={G.number_of_nodes()}, E={G.number_of_edges()}, "
        f"directed={G.is_directed()}, conv={t_conv:.2f}ms, parallel_impl={par_tag}) ==="
    )
    print(
        f"{'Algorithm':<24} {'Vanilla NX':>11} {'Parallel(loky)':>19} "
        f"{'Ultra Cold':>19} {'Ultra Warm':>19} {'Ultra NumPy':>19}"
    )
    print("-" * 116)

    cases = [
        ("apsp_unweighted", "APSP Unweighted", lambda: dict(nx.all_pairs_shortest_path_length(G, backend="networkx"))),
        ("apsp_dijkstra", "APSP Dijkstra", lambda: dict(nx.all_pairs_dijkstra_path_length(G, weight="weight", backend="networkx"))),
        ("betweenness_unweighted", "Betweenness (unw)", lambda: nx.betweenness_centrality(G, normalized=True, backend="networkx")),
        ("betweenness_weighted", "Betweenness (wt)", lambda: nx.betweenness_centrality(G, normalized=True, weight="weight", backend="networkx")),
    ]

    for algo_key, title, nx_fn in cases:
        t_nx, r_nx = _time_ms(nx_fn)
        t_loky, r_loky = _run_parallel_algo(algo_key, G, H_par, n_jobs, "loky")
        t_thr = None
        if include_threads:
            t_thr, _ = _run_parallel_algo(algo_key, G, H_par, n_jobs, "threading")

        t_ug_warm: float | None = None
        t_ug_cold: float | None = None
        t_ug_np: float | None = None

        if ug is not None and BackendInterface is not None:
            if algo_key == "apsp_unweighted":
                t_ug_warm, r_ug = _time_ms(lambda: dict(BackendInterface.all_pairs_shortest_path_length(ug)))
                assert r_ug == r_nx
                t_ug_np, mat = _time_ms(lambda: ug.all_pairs_lengths_matrix(weighted=False))
                assert mat.shape == (G.number_of_nodes(), G.number_of_nodes())
            elif algo_key == "apsp_dijkstra":
                t_ug_warm, r_ug = _time_ms(lambda: dict(BackendInterface.all_pairs_dijkstra_path_length(ug, weight="weight")))
                assert r_ug == r_nx
                t_ug_np, mat = _time_ms(lambda: ug.all_pairs_lengths_matrix(weighted=True))
                assert mat.shape == (G.number_of_nodes(), G.number_of_nodes())
            elif algo_key == "betweenness_unweighted":
                t_ug_warm, r_ug = _time_ms(lambda: BackendInterface.betweenness_centrality(ug, normalized=True))
                assert max(abs(r_nx[k] - r_ug[k]) for k in r_nx) < 1e-10
            elif algo_key == "betweenness_weighted":
                t_ug_warm, r_ug = _time_ms(
                    lambda: BackendInterface.betweenness_centrality(ug, normalized=True, weight="weight")
                )
                assert max(abs(r_nx[k] - r_ug[k]) for k in r_nx) < 1e-10

            if t_ug_warm is not None:
                t_ug_cold = t_conv + t_ug_warm

        # Verify parallel reference result parity
        if r_loky is not None:
            if algo_key.startswith("betweenness"):
                assert max(abs(r_nx[k] - r_loky[k]) for k in r_nx) < 1e-10
            else:
                assert r_loky == r_nx

        print(
            f"{title:<24} {t_nx:9.1f}ms "
            f"{_fmt_speedup(t_nx, t_loky):>19} "
            f"{_fmt_speedup(t_nx, t_ug_cold):>19} "
            f"{_fmt_speedup(t_nx, t_ug_warm):>19} "
            f"{_fmt_speedup(t_nx, t_ug_np):>19}"
        )

        rows.append(
            {
                "graph": label,
                "vertices": G.number_of_nodes(),
                "edges": G.number_of_edges(),
                "directed": G.is_directed(),
                "algorithm": algo_key,
                "parallel_impl": par_tag,
                "n_jobs": n_jobs,
                "conv_ms": round(t_conv, 3) if t_conv == t_conv else None,
                "nx_ms": round(t_nx, 3),
                "parallel_loky_ms": round(t_loky, 3) if t_loky == t_loky else None,
                "parallel_threads_ms": round(t_thr, 3) if t_thr is not None else None,
                "ultra_cold_ms": round(t_ug_cold, 3) if t_ug_cold is not None else None,
                "ultra_warm_ms": round(t_ug_warm, 3) if t_ug_warm is not None else None,
                "ultra_numpy_ms": round(t_ug_np, 3) if t_ug_np is not None else None,
                "speedup_parallel_loky": round(t_nx / t_loky, 2) if t_loky and t_loky == t_loky else None,
                "speedup_ultra_cold": round(t_nx / t_ug_cold, 2) if t_ug_cold else None,
                "speedup_ultra_warm": round(t_nx / t_ug_warm, 2) if t_ug_warm else None,
                "speedup_ultra_numpy": round(t_nx / t_ug_np, 2) if t_ug_np else None,
            }
        )

    return rows


def _write_reports(rows: list[dict[str, Any]], out_dir: Path, meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "bench_compare_results.json"
    csv_path = out_dir / "bench_compare_results.csv"
    md_path = out_dir / "bench_compare_results.md"

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump({"metadata": meta, "results": rows}, fh, indent=2)

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    md_lines = [
        "# Benchmark Results: Vanilla NetworkX vs. ParallelGraph vs. nx-ultragraph",
        "",
        f"- **Host**: `{meta['platform']}` (`{meta['machine']}`), CPUs=`{meta['cpu_count']}`, `n_jobs={meta['n_jobs']}`",
        f"- **Versions**: Python `{meta['python']}`, NetworkX `{meta['networkx']}`, nx-parallel `{meta['nx_parallel']}`",
        f"- **Peak RSS**: `{meta['peak_rss_mb']:.2f} MiB`",
        "",
        "| Graph | Algorithm | Vanilla NX (ms) | Parallel loky (ms) | Ultra Cold (ms) | Ultra Warm (ms) | Ultra NumPy (ms) | Warm Speedup vs NX |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['graph']} | {r['algorithm']} | {r['nx_ms']} | {r['parallel_loky_ms']} | "
            f"{r['ultra_cold_ms']} | {r['ultra_warm_ms']} | {r['ultra_numpy_ms']} | "
            f"{r['speedup_ultra_warm']}x |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nReports written to: {json_path}, {csv_path}, {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NetworkX vs ParallelGraph vs nx-ultragraph")
    parser.add_argument("--sizes", default="500,800", help="Comma-separated node counts (e.g. 500,800,1500)")
    parser.add_argument("--n-jobs", type=int, default=min(os.cpu_count() or 4, 10))
    parser.add_argument("--include-threads", action="store_true", help="Also benchmark joblib threading backend")
    parser.add_argument("--out-dir", default="benchmarks/results")
    args = parser.parse_args()

    sizes = [int(s.strip()) for s in args.sizes.split(",") if s.strip()]

    # Warm up loky worker pool once so process spawn cost doesn't skew the first measurement
    if Parallel is not None:
        _ = Parallel(n_jobs=args.n_jobs, prefer="processes")(delayed(lambda x: x)(i) for i in range(args.n_jobs))

    graphs: list[tuple[str, nx.Graph]] = []
    for n in sizes:
        p_er = min(8.0 / max(n, 1), 0.5)
        G_er = nx.gnp_random_graph(n, p_er, directed=True, seed=42)
        G_ba = nx.barabasi_albert_graph(n, min(5, max(1, n - 1)), seed=42)
        for G in (G_er, G_ba):
            for u, v in G.edges():
                G[u][v]["weight"] = float((u * 7 + v * 13) % 10 + 1)
        graphs.append((f"ER_DiGraph_V{n}", G_er))
        graphs.append((f"BA_Graph_V{n}", G_ba))

    all_rows: list[dict[str, Any]] = []
    for label, G in graphs:
        all_rows.extend(benchmark_graph(label, G, n_jobs=args.n_jobs, include_threads=args.include_threads))

    meta = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "n_jobs": args.n_jobs,
        "python": platform.python_version(),
        "networkx": nx.__version__,
        "nx_parallel": getattr(nxp, "__version__", "not_installed(joblib_ref)"),
        "peak_rss_mb": round(_max_rss_mb(), 2),
    }
    print(f"\nPeak Process RSS: {meta['peak_rss_mb']:.2f} MiB | n_jobs={args.n_jobs}")
    _write_reports(all_rows, Path(args.out_dir), meta)


if __name__ == "__main__":
    main()
