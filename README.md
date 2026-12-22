# `nx-ultragraph` Hyper-Scale NetworkX Backend (Pure Shared-Nothing TPC / Rust 1.100.1 / Edition 2024)

Production-grade **Rust 1.100.1 (Edition 2024, Cargo Resolver 3)** workspace implementing a pluggable NetworkX 3.4–3.7 backend on `ultragraph` (`DynamicGraph` / `CsmGraph`) with a **100% Pure Shared-Nothing Thread-Per-Core (TPC)** execution architecture (zero Rayon work-stealing, zero shared mutable state across cores, 128-byte cache-line-aligned lock-free SPSC rings, and core-pinned workers).

See [`SPECIFICATION.md`](SPECIFICATION.md) for the authoritative architectural, functional, formalization, and maintainability specification.

## Repository Organization

* **`crates/`** — Production Rust libraries & Python extension (`hyper_engine`, `nx_ultragraph_py`, `hyper_static_stress`, `hyper_jepsen`, `unreliable_libc`).
* **`python/nx_ultragraph/`** — NetworkX 3.4–3.7 `BackendInterface`, zero-import metadata (`_info.py`), and out-of-core `HyperGraphProxy`.
* **`tests/`** — Unified verification, formalization, and simulation suite:
  * `tests/specs/tla/` — 5 TLA+ formal specifications (`HyperMvccCow`, `StaticZeroAllocProtocol`, `LsmTieredCow`, `VmCacheOlc`, `PureTpcSpscMesh`).
  * `tests/simulation/` — `hyper_dst` Deterministic Simulation Testing crate (FoundationDB `BUGGIFY`, TigerBeetle VOPR `SimulatedNvmeDevice`, Turso `Whopper` shadow oracle, `ddmin` shrinker, `vopr_runner`).
  * `tests/jepsen/` — Clojure Jepsen `dm-flakey` + `SIGKILL` fault-injection harness with Elle & Knossos checkers.
  * `tests/antithesis/` — Antithesis hypervisor Docker Compose workload & engine containers (`rust:1.100.1-bookworm`).
  * `tests/*.py` — NetworkX conformance, 150-graph differential fuzzing, mutation-killer, syscall fault-injection, and cold/warm benchmark suites.
* **`benchmarks/` & `scripts/`** — Multi-backend comparative benchmarks (`networkx` vs. `nx-parallel` vs. `nx-ultragraph`), scaling sweeps, and the 8-core parallel Python AST mutation engine.

## Quick Start

```bash
RUSTFLAGS="-D warnings" make test-all   # Rust 1.100.1/2024 + 5 Formal BFS models + VOPR DST + 9-Phase Zero-Alloc + Python + NX Conformance
make mutants-py                         # 8-core parallel Python AST mutation suite (100.0% kill score)
make mutants-rust MUTANT_JOBS=4         # Parallel Rust cargo-mutants
make test-formal-tla                    # TLC verification of all 5 TLA+ specs in tests/specs/tla/
make test-formal-kani                   # Kani symbolic proofs (15 harnesses) across hyper_engine & hyper_static_stress
make bench-compare                      # Vanilla NetworkX vs. nx-parallel vs. nx-ultragraph
```
# nx-ultragraph
# nx-ultragraph
# nx-ultragraph
