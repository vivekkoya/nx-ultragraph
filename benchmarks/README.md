# `nx-ultragraph` Benchmark Suite

Comparative benchmark suite measuring **Vanilla NetworkX**, **`nx-parallel` (`ParallelGraph` via `joblib` `loky` & `threading`)**, **`nx-ultragraph` (Cold & Warm)**, and **`nx-ultragraph` Zero-Copy NumPy (`PyArray2`)** across Erdős–Rényi, Barabási–Albert power-law, and DAG topologies.

## Files

* `benchmarks/bench_compare_backends.py` — Head-to-head comparison against vanilla NetworkX and `nx_parallel.ParallelGraph` (`loky` multi-process + `threading`). Emits formatted console tables plus JSON, CSV, and Markdown reports into `benchmarks/results/`.
* `benchmarks/bench_scaling_curves.py` — Cold vs. warm break-even sweep ($V = 50 \to 5{,}000$) to calibrate `should_run` thresholds on Raspberry Pi 5, Apple M4 Pro, and x86/ARM servers.
* `benchmarks/nxbench_ultragraph.yaml` — Standardized `nxbench` configuration for submitting cross-backend benchmarks to the NetworkX community.

## Running Locally

```bash
# Install nx-parallel>=0.4 (Python >= 3.12) & run head-to-head comparison
make bench-compare

# Run cold vs. warm break-even sweep for should_run calibration
make bench-scaling

# Run full benchmark suite (head-to-head + scaling curves + Rust static zero-alloc stress)
make bench-all

# Run custom sizes / worker counts
.venv/bin/python benchmarks/bench_compare_backends.py --sizes 500,1000,2000 --n-jobs 10 --include-threads
```
