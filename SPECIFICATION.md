# Technical Specification: `nx-ultragraph` (`v31` — Pure Shared-Nothing TPC / Rust 1.100.1 / Edition 2024)

**Status:** Production Baseline (`v31`, `nx-ultragraph-hyperscale-v31.zip`)  
**Parallelism Architecture:** 100% Pure Shared-Nothing Thread-Per-Core (TPC) over 128B-Aligned Lock-Free SPSC Rings (Zero Rayon)  
**Toolchain:** Rust `1.100.1` | Edition `2024` | Cargo Resolver `3` | Rustfmt Style Edition `2024` | Python `3.11–3.14` | NetworkX `3.4–3.7`  
**Scope:** Code Architecture, Functional Contracts, Feature Matrix, Formal Verification, Benchmarking, and Maintainability Governance

---

## 1. System Architecture & Workspace Inventory

`nx-ultragraph` is a four-layer graph processing engine and drop-in NetworkX 3.4–3.7 backend built on Rust (`ultragraph` from the DeepCausality ecosystem), PyO3 (`abi3-py311`), a **Pure Shared-Nothing Thread-Per-Core (TPC)** runtime, and Copy-on-Write (CoW) NVMe storage.

| Area / Crate | Primary Responsibility |
|---|---|
| Root & Build Config (`Cargo.toml`, `rust-toolchain.toml`, `rustfmt.toml`, `pyproject.toml`, `Makefile`, `README.md`, `SPECIFICATION.md`, `.cargo/mutants.toml`, `.github/workflows/verification.yml`) | Rust `1.100.1` pin, Edition `2024` + Cargo `resolver = "3"`, `cfg(kani)` + `unsafe_op_in_unsafe_fn` workspace lints, zero `rayon` dependency, Maturin packaging, 28 `Makefile` targets, 5-job CI pipeline |
| `python/nx_ultragraph/` | Zero-import backend metadata (`_info.py`), NetworkX 3.4–3.7 `BackendInterface`, out-of-core `HyperGraphProxy` |
| `crates/nx_ultragraph_py/` | PyO3 C-extension (`_core`) exposing 7 Rust graph/map classes (`UltraDiGraph`, `ColumnarUltraGraph`, `SemanticUltraGraph`, `MvccUltraGraph`, `PartitionedMvccUltraGraph`, `LazyNodeMap`, `PureTpcGraph`) powered by Pure Shared-Nothing TPC workers |
| `crates/hyper_engine/` | Pure Shared-Nothing TPC runtime (`tpc_runtime.rs` with 128B-aligned `SpscRing<T>`, core affinity pinning, and `PureTpcGraphEngine`), 2D-Grid CoW NVMe engine, 4-tier `LSMGraph`, `RadixGraph` `SORT`, `LeanStore` `VMCache` OLC + Autonomous Commit, Elastic Hashing, StreamVByte & Elias-Fano codecs, community reordering, CXL slab, `io_uring`, 5 BFS formal models |
| `crates/hyper_static_stress/` | `StrictZeroAlloc` global tripwire allocator, 4-ary `StaticDHeap<4>` + `WorkingSetDHeap`, `StaticCsrGraph`, generation-stamped (`epoch_gen`) `StaticScratchpad`, `StaticDeltaRing`, 9-phase stress binary (including Phase 9 Pure TPC SPSC Mesh), harness-free zero-alloc integration suite |
| `tests/simulation/` (`hyper_dst`) | FoundationDB `BUGGIFY`, TigerBeetle VOPR `SimulatedNvmeDevice`, Turso `Whopper` shadow oracle, deterministic `ddmin` trace shrinker, CLI runner |
| `crates/hyper_jepsen/` & `tests/jepsen/` | Native Rust `ElleListAppendChecker` (G0/G1a/G1c/G-single/G2), `Knossos` epoch linearizability checker, Clojure Jepsen `dm-flakey`/`SIGKILL` nemesis suite |
| `crates/unreliable_libc/` | `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES` C-ABI syscall interceptor (`#[unsafe(no_mangle)]`) injecting short `pwrite`/`pread`, `EINTR`, `ENOSPC`, and `EIO` |
| `tests/specs/tla/` & `tests/antithesis/` | 5 TLC-checkable TLA+ specifications (`HyperMvccCow`, `StaticZeroAllocProtocol`, `LsmTieredCow`, `VmCacheOlc`, `PureTpcSpscMesh`) and Antithesis hypervisor Docker harness (`rust:1.100.1-bookworm`) |
| `tests/`, `scripts/`, `benchmarks/` | Conformance/fuzzing/mutation-killer Python suites, 8-core parallel AST mutation engine, comparative backend benchmarks, `nxbench` config |

### Toolchain, Pure Shared-Nothing TPC & Dependency Contract
* **Pure Shared-Nothing Thread-Per-Core (TPC) Mandate:**
  * `rayon` is completely removed from the workspace. No work-stealing deques, no dynamic per-job closures (`for_each_init`), no condvar worker wakeups, and no shared mutable slices exist anywhere in the codebase.
  * Every physical P-core `c in 0..C` (`recommended_tpc_cores()`, pinned via `pin_current_thread_to_core`) owns an exclusive vertex partition `V_c = {v | v % C == c}`, core-private adjacency shards, and core-private scratchpad buffers.
  * Cross-core frontier expansions and PageRank mass contributions travel exclusively through an `C x C` mesh of 128-byte cache-line-aligned (`#[repr(align(128))]`), bounded lock-free `SpscRing<T>` channels (`CacheLinePadded<AtomicUsize>` head & tail on disjoint 128B lines) with zero runtime heap allocations.
* **Rust Toolchain & Edition:** Rust `1.100.1` (`rust-toolchain.toml` + `rust-version = "1.100.1"` inherited by all 6 crates), Edition `2024`, Cargo `resolver = "3"`, Rustfmt `style_edition = "2024"`, `#[unsafe(no_mangle)]`, explicit `unsafe_op_in_unsafe_fn` blocks, and zero unused dependencies under Cargo 1.100's `cargo::unused_dependencies`.
* **Core Rust Crates:** `ultragraph 0.10`, `pyo3 0.24` (`abi3-py311`), `numpy 0.24`, `parking_lot 0.12`, `arc-swap 1.7`, `blake3 1.5`, `rand 0.8`, `rand_chacha 0.3`, `serde 1.0`, `serde_json 1.0`, `libc 0.2`, `thiserror 2.0`, optional `antithesis_sdk 0.1`, optional Linux `io-uring 0.7`.

---

## 2. Code Specification by Layer

### 2.1 Layer 1: Python NetworkX Plugin & PyO3 Pure-TPC Bridge
* **`python/nx_ultragraph/_info.py` & `interface.py`:** NetworkX 3.4–3.7 `BackendInterface` supporting `shortest_path`, `shortest_path_length`, `all_pairs_shortest_path_length`, `all_pairs_dijkstra_path_length`, `betweenness_centrality`, `has_path`, `topological_sort`, and `is_directed_acyclic_graph`, with `inspect.Signature` binding, `can_run` delegation, complexity-tiered `should_run`, exact `G.adj`/`G.pred` neighbor ordering, and strict Python scalar purity.
* **`crates/nx_ultragraph_py/src/`:** Exports 7 PyO3 classes from `nx_ultragraph._core`:
  * `PureTpcGraph` (`tpc.rs`): Python binding over `PureTpcGraphEngine` (`from_edges`, `number_of_nodes`, `num_cores`, `shortest_path_tpc`, `pagerank_tpc`, `spsc_messages_transferred`).
  * `UltraDiGraph` (`lazy_freeze.rs`): Lazy `DynamicGraph` ↔ `Arc<CsmGraph>`, bidirectional Dijkstra with FIFO `seq` tie-breaking, Bellman-Ford negative-cycle detection, Pure Shared-Nothing TPC Brandes centrality (each core-pinned worker owns a private `adj` copy and reuses one core-private scratchpad across all assigned sources), Pure TPC `all_pairs_lengths_matrix` (`PyArray2<f64>`), and v21 `RadixGraph` Snapshot-Log.
  * `ColumnarUltraGraph` (`columnar.rs`): Zero-copy NumPy edgelist ingestion & Pure Shared-Nothing TPC `batch_shortest_path_lengths`.
  * `SemanticUltraGraph` (`multi_topology.rs`), `MvccUltraGraph` & `PartitionedMvccUltraGraph` (`mvcc.rs`), and `LazyNodeMap` (`lazy_node_map.rs`).

### 2.2 Layer 2: Hyper-Scale Storage, TPC Runtime, Indexing & Compression (`crates/hyper_engine/`)
* **Pure Shared-Nothing TPC Runtime (`tpc_runtime.rs`):** `CacheLinePadded<T>` (`#[repr(align(128))]`), lock-free bounded `SpscRing<T>`, `pin_current_thread_to_core`, `recommended_tpc_cores`, partition bijection (`owner_core_of`, `local_index_of`, `global_vertex_of`), and `PureTpcGraphEngine` (`shortest_path_tpc` + `pagerank_tpc` via SPSC frontier/mass rings).
* **Pure TPC 2D-Grid PageRank (`pagerank.rs`):** Pinned core workers exclusively own disjoint column partitions `{c | c % W == tid}` with core-private `rank`/`out_degree` copies and zero work-stealing.
* **Storage, Caching & Compression (`engine.rs`, `lsm_tiers.rs`, `vmcache.rs`, `elastic_hash.rs`, `radix_sort_index.rs`, `succinct_codec.rs`, `tile_format.rs`, `cxl_slab.rs`, `io_uring_streamer.rs`):** 4KB-aligned CoW 2D-Grid NVMe tiles (`HYPRTILE`, BLAKE3), 4-tier `LSMGraph` (`L0 → L1 → L2 → L3`), `LeanStore` `VMCache` OLC buffer pool + `AutonomousCommitLog`, 95%-load `StaticElasticHashTable`, `StaticSortRadixPool::for_max_keys`, dynamic-`dst_bits` Elias-Fano codec + community reordering, and CXL `TieredCsrSlab`.

### 2.3 Layer 3: Strict Zero-Runtime-Allocation Core (`crates/hyper_static_stress/`)
* **`StrictZeroAlloc` (`alloc_guard.rs`) & Static Data Structures (`static_graph.rs`):** Global tripwire allocator, 4-ary `StaticDHeap<4>`, strong-exception-safe `WorkingSetDHeap`, `StaticCsrGraph`, generation-stamped (`epoch_gen`) `StaticScratchpad`, and `StaticDeltaRing`.
* **9-Phase Zero-Alloc Stress Binary (`src/bin/static_stress.rs`):** Profiles `quick`, `pi5`, `m4pro`, `server` verifying `alloc_violations == 0` across Tripwire, BFS, Dijkstra, Kahn Topo, PageRank, LSM Delta Ring, Elastic Hash ($\ge 95\%$ ceiling-rounded load), `SORT` Radix, Elias-Fano decode, and **Phase 9 (Pure Shared-Nothing TPC SPSC Mesh)**.

### 2.4 Layer 4: Verification, Formalization & Fault Injection
* **5 TLA+ Specifications & Exhaustive Rust BFS Models:** `HyperMvccCow.tla`, `StaticZeroAllocProtocol.tla`, `LsmTieredCow.tla`, `VmCacheOlc.tla`, and `PureTpcSpscMesh.tla` mirrored in `crates/hyper_engine/src/formal_model.rs`.
* **15 Kani Symbolic Proofs:** 11 in `hyper_engine` (including `kani_spsc_ring_fifo_and_bounds` and `kani_tpc_owner_partition_bijection`) and 4 in `hyper_static_stress`.
* **DST, Jepsen, `unreliable_libc`, & Antithesis:** FDB `BUGGIFY`, TigerBeetle VOPR `SimulatedNvmeDevice`, Turso `Whopper` shadow oracle, `ElleListAppendChecker`, Knossos linearizability, `#[unsafe(no_mangle)]` preload syscall injector, and Antithesis container suite (`rust:1.100.1-bookworm`).

---

## 3. Canonical Verification Commands

```bash
RUSTFLAGS="-D warnings" cargo test --workspace --all-targets
RUSTFLAGS="-D warnings" make test-all
make test-conformance-strict
make mutants-py && make mutants-rust MUTANT_JOBS=4
make test-formal-tla && make test-formal-kani
make bench-all
```
