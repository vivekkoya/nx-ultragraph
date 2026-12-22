SHELL := /bin/bash

PYTHON ?= python3
VENV_DIR ?= .venv
ACTIVE_VENV := $(if $(VIRTUAL_ENV),$(VIRTUAL_ENV),$(CURDIR)/$(VENV_DIR))
VENV_BIN := $(ACTIVE_VENV)/bin
UNAME_S := $(shell uname -s)
MUTANT_JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
SHARD ?= 0/4

.PHONY: help venv build-py test-py test-conformance test-conformance-strict bench-py bench-compare bench-scaling bench-all \
        test-rust test-formal test-formal-tla test-formal-kani \
        mutants-rust mutants-rust-shard mutants-py mutants-py-pytest mutants-py-mutmut mutants-all test-all \
        dst-fast dst-chaos dst-growth \
        stress-static stress-static-pi5 stress-static-m4pro stress-static-server \
        build-unreliable-libc test-unreliable-libc antithesis-build jepsen-run

help:
	@echo "nx-ultragraph Hyper-Scale Conformance, Verification, Formalization & Mutation Targets:"
	@echo "  [Conformance]"
	@echo "    make build-py                Build & install PyO3/Maturin NetworkX backend"
	@echo "    make test-py                 Run Python conformance, differential fuzz & mutation-killer tests"
	@echo "    make test-conformance        Run upstream NetworkX conformance tests (with NX reference helpers)"
	@echo "    make test-conformance-strict Run upstream NetworkX conformance tests with zero fallback"
	@echo "    make bench-py                Run cold vs. warm NetworkX benchmark & RSS report"
	@echo "    make bench-compare           Benchmark Vanilla NX vs. nx-parallel (ParallelGraph) vs. nx-ultragraph"
	@echo "    make bench-scaling           Run cold vs. warm break-even sweep (V=50..5000)"
	@echo "    make bench-all               Run all Python comparative benchmarks + Rust zero-alloc stress"
	@echo "  [Verification & DST]"
	@echo "    make test-rust               Run all Rust unit, integration, verification & mutation-killer tests"
	@echo "    make dst-fast                Run 200 seeds of FDB+VOPR+Whopper deterministic simulation"
	@echo "    make dst-chaos               Run 5,000 seeds of Chaos + Torn-Write + Bit-Rot simulation"
	@echo "    make dst-growth              Run Turso ScaleGrowth profile (anti-1GB wall compaction stress)"
	@echo "    make stress-static           Run zero-runtime-allocation stress harness (quick profile)"
	@echo "    make stress-static-pi5       Run zero-alloc stress harness tuned for Raspberry Pi 5"
	@echo "    make stress-static-m4pro     Run zero-alloc stress harness tuned for Apple M4 Pro (24GB)"
	@echo "    make stress-static-server    Run zero-alloc stress harness tuned for x86/ARM commodity server"
	@echo "    make test-unreliable-libc    Run Python stress suite under preload syscall fault injection"
	@echo "  [Formalization]"
	@echo "    make test-formal             Run executable exhaustive BFS state-space model checkers"
	@echo "    make test-formal-tla         Run TLC model checker on TLA+ specs in tests/specs/tla/"
	@echo "    make test-formal-kani        Run Kani bounded model checking proofs"
	@echo "  [Mutation Testing]"
	@echo "    make mutants-rust            Run parallel cargo-mutants (-j $(MUTANT_JOBS)) over Rust crates"
	@echo "    make mutants-rust-shard      Run sharded parallel cargo-mutants (SHARD=0/4)"
	@echo "    make mutants-py              Run parallel Python AST mutation tester (-j $(MUTANT_JOBS))"
	@echo "    make mutants-py-pytest       Run parallel Python AST mutation tester in subprocess pytest mode"
	@echo "    make mutants-py-mutmut       Run mutmut over python/nx_ultragraph/"
	@echo "    make mutants-all             Run both Rust and Python mutation suites in parallel"
	@echo "  [Full Gate]"
	@echo "    make test-all                Run Rust + Formal BFS + DST + Static Stress + Python + NX Conformance"

venv:
	@if [ ! -d "$(ACTIVE_VENV)" ]; then \
		if command -v uv >/dev/null 2>&1; then \
			uv venv "$(ACTIVE_VENV)"; \
		else \
			$(PYTHON) -m venv "$(ACTIVE_VENV)"; \
		fi; \
	fi
	@if [ ! -x "$(VENV_BIN)/maturin" ] || [ ! -x "$(VENV_BIN)/pytest" ] || ! "$(VENV_BIN)/python" -c "import networkx, numpy, scipy" >/dev/null 2>&1; then \
		if command -v uv >/dev/null 2>&1; then \
			uv pip install --python "$(VENV_BIN)/python" "maturin>=1.7,<2.0" "networkx>=3.4" "numpy>=1.26" "scipy>=1.13" "pytest>=8.0"; \
		else \
			"$(VENV_BIN)/python" -m pip install --upgrade pip "maturin>=1.7,<2.0" "networkx>=3.4" "numpy>=1.26" "scipy>=1.13" "pytest>=8.0"; \
		fi; \
	fi

build-py: venv
	VIRTUAL_ENV="$(ACTIVE_VENV)" "$(VENV_BIN)/maturin" develop --release

test-py: build-py
	"$(VENV_BIN)/pytest" tests/test_nx_backend.py tests/test_nx_conformance.py tests/test_mutation_killers_py.py -v

test-conformance: build-py
	NETWORKX_TEST_BACKEND=ultragraph NETWORKX_FALLBACK_TO_NX=1 \
		"$(VENV_BIN)/pytest" --pyargs \
		networkx.algorithms.tests.test_dag \
		networkx.algorithms.shortest_paths.tests.test_generic \
		networkx.algorithms.centrality.tests.test_betweenness_centrality \
		-k "topological_sort or is_directed_acyclic_graph or shortest_path or has_path or betweenness_centrality" -v

test-conformance-strict: build-py
	NETWORKX_TEST_BACKEND=ultragraph NETWORKX_FALLBACK_TO_NX= \
		"$(VENV_BIN)/pytest" --pyargs \
		networkx.algorithms.tests.test_dag \
		networkx.algorithms.shortest_paths.tests.test_generic \
		networkx.algorithms.centrality.tests.test_betweenness_centrality \
		-k "topological_sort or is_directed_acyclic_graph or shortest_path or has_path or betweenness_centrality" -v

bench-py: build-py
	"$(VENV_BIN)/python" tests/bench_nx_ultragraph.py

bench-compare: build-py
	@if ! "$(VENV_BIN)/python" -c "import joblib" >/dev/null 2>&1; then 		"$(VENV_BIN)/python" -m pip install "joblib>=1.3"; 	fi
	@if "$(VENV_BIN)/python" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)"; then 		if ! "$(VENV_BIN)/python" -c "import nx_parallel" >/dev/null 2>&1; then 			"$(VENV_BIN)/python" -m pip install "nx-parallel>=0.4"; 		fi; 	fi
	"$(VENV_BIN)/python" benchmarks/bench_compare_backends.py --sizes 500,800 --include-threads

bench-scaling: build-py
	"$(VENV_BIN)/python" benchmarks/bench_scaling_curves.py

bench-all: bench-compare bench-scaling stress-static

test-rust:
	cargo test --workspace

test-formal:
	cargo test -p hyper_engine formal_model -- --nocapture

test-formal-tla:
	@command -v tlc >/dev/null 2>&1 || { echo "Install TLC (TLA+ Toolbox / tla2tools.jar) first"; exit 1; }
	tlc -workers auto -config tests/specs/tla/HyperMvccCow.cfg tests/specs/tla/HyperMvccCow.tla
	tlc -workers auto -config tests/specs/tla/StaticZeroAllocProtocol.cfg tests/specs/tla/StaticZeroAllocProtocol.tla
	tlc -workers auto -config tests/specs/tla/LsmTieredCow.cfg tests/specs/tla/LsmTieredCow.tla
	tlc -workers auto -config tests/specs/tla/VmCacheOlc.cfg tests/specs/tla/VmCacheOlc.tla
	tlc -workers auto -config tests/specs/tla/PureTpcSpscMesh.cfg tests/specs/tla/PureTpcSpscMesh.tla

test-formal-kani:
	@cargo kani --version >/dev/null 2>&1 || { echo "Install Kani via: cargo install --locked kani-verifier && cargo kani setup"; exit 1; }
	cargo kani -p hyper_engine
	cargo kani -p hyper_static_stress

mutants-rust:
	@cargo mutants --version >/dev/null 2>&1 || { echo "Install cargo-mutants via: cargo install --locked cargo-mutants"; exit 1; }
	cargo mutants --jobs $(MUTANT_JOBS) --in-place=false -p hyper_engine -p hyper_jepsen -p hyper_static_stress

mutants-rust-shard:
	@cargo mutants --version >/dev/null 2>&1 || { echo "Install cargo-mutants via: cargo install --locked cargo-mutants"; exit 1; }
	cargo mutants --jobs $(MUTANT_JOBS) --shard $(SHARD) --in-place=false -p hyper_engine -p hyper_jepsen -p hyper_static_stress

mutants-py: venv
	"$(VENV_BIN)/python" scripts/parallel_mutants_py.py --jobs $(MUTANT_JOBS) --mode fast --min-score 95.0

mutants-py-pytest: build-py
	"$(VENV_BIN)/python" scripts/parallel_mutants_py.py --jobs $(MUTANT_JOBS) --mode pytest --min-score 95.0

mutants-py-mutmut: build-py
	@if [ ! -x "$(VENV_BIN)/mutmut" ]; then \
		"$(VENV_BIN)/python" -m pip install "mutmut>=2.5"; \
	fi
	"$(VENV_BIN)/mutmut" run

mutants-all: mutants-py mutants-rust

dst-fast:
	cargo run --release -p hyper_dst --features dst --bin vopr_runner -- --mode fast --seeds 200

dst-chaos:
	cargo run --release -p hyper_dst --features dst --bin vopr_runner -- --mode chaos --seeds 5000

dst-growth:
	cargo run --release -p hyper_dst --features dst --bin vopr_runner -- --mode scale-growth --seeds 500

stress-static:
	cargo run --release -p hyper_static_stress --bin static_stress -- --profile quick

stress-static-pi5:
	cargo run --release -p hyper_static_stress --bin static_stress -- --profile pi5

stress-static-m4pro:
	cargo run --release -p hyper_static_stress --bin static_stress -- --profile m4pro

stress-static-server:
	cargo run --release -p hyper_static_stress --bin static_stress -- --profile server

build-unreliable-libc:
	cargo build --release -p unreliable_libc

test-unreliable-libc: build-py build-unreliable-libc
ifeq ($(UNAME_S),Darwin)
	DYLD_INSERT_LIBRARIES="$(CURDIR)/target/release/libunreliable_libc.dylib" \
		"$(VENV_BIN)/pytest" tests/stress_hyper_networkx.py -v
else
	LD_PRELOAD="$(CURDIR)/target/release/libunreliable_libc.so" \
		"$(VENV_BIN)/pytest" tests/stress_hyper_networkx.py -v
endif

antithesis-build:
	docker compose -f tests/antithesis/docker-compose.yaml build

jepsen-run:
	cd tests/jepsen && lein run test --time-limit 300 --concurrency 16 --nemesis dm-flakey,kill

test-all: test-rust test-formal dst-fast stress-static test-py test-conformance
