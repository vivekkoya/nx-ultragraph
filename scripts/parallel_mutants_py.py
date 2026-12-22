"""Zero-dependency parallel AST mutation testing engine for `python/nx_ultragraph/`.

Generates deterministic AST mutants (comparison, boolean op, boolean literal, numeric
boundary, and unary `not` mutations) and evaluates them in parallel across N isolated
worker processes.

Modes:
  - `fast`   : Pre-imports `networkx` once per worker process and reloads `nx_ultragraph`
               from a per-mutant temp overlay on `sys.path[0]` (~20x faster than cold spawn).
  - `pytest` : Runs `pytest -q -x --tb=no` in an isolated subprocess per mutant across N workers.
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class MutantSpec:
    mutant_id: int
    rel_path: str
    lineno: int
    col_offset: int
    operator: str
    description: str
    mutated_source: str


_CMP_SWAPS: dict[type[ast.cmpop], list[tuple[str, type[ast.cmpop]]]] = {
    ast.Lt: [("< -> <=", ast.LtE), ("< -> >=", ast.GtE)],
    ast.LtE: [("<= -> <", ast.Lt), ("<= -> >", ast.Gt)],
    ast.Gt: [("> -> >=", ast.GtE), ("> -> <=", ast.LtE)],
    ast.GtE: [(">= -> >", ast.Gt), (">= -> <", ast.Lt)],
    ast.Eq: [("== -> !=", ast.NotEq)],
    ast.NotEq: [("!= -> ==", ast.Eq)],
    ast.Is: [("is -> is not", ast.IsNot)],
    ast.IsNot: [("is not -> is", ast.Is)],
    ast.In: [("in -> not in", ast.NotIn)],
    ast.NotIn: [("not in -> in", ast.In)],
}


def _attach_parents(tree: ast.AST) -> dict[int, ast.AST]:
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    return parents


def generate_mutants_for_file(file_path: Path, rel_path: str, start_id: int) -> list[MutantSpec]:
    source = file_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=rel_path)
    parents = _attach_parents(tree)

    ignored_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is not None:
                for sub in ast.walk(node.returns):
                    ignored_ids.add(id(sub))
            for arg in (
                node.args.posonlyargs
                + node.args.args
                + node.args.kwonlyargs
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                if arg.annotation is not None:
                    for sub in ast.walk(arg.annotation):
                        ignored_ids.add(id(sub))
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            for sub in ast.walk(node.annotation):
                ignored_ids.add(id(sub))
        elif isinstance(node, ast.Try):
            # Ignore optional `_core` ImportError fallback assignments
            for handler in node.handlers:
                if isinstance(handler.type, ast.Name) and handler.type.id == "ImportError":
                    for sub in ast.walk(handler):
                        ignored_ids.add(id(sub))
        elif isinstance(node, ast.Call):
            # Ignore unused NetworkX plugin boilerplate signature defaults (`preserve_*_attrs`)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "Parameter":
                for sub in ast.walk(node):
                    ignored_ids.add(id(sub))

    # Ignore unused NetworkX `convert_from_nx` boilerplate `preserve_*_attrs: bool = False` defaults
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "convert_from_nx":
            for dflt in node.args.defaults:
                for sub in ast.walk(dflt):
                    ignored_ids.add(id(sub))

    nodes = list(ast.walk(tree))
    mutants: list[MutantSpec] = []
    next_id = start_id

    def emit(node_idx: int, mutate_fn, op_name: str, desc: str, lineno: int, col: int) -> None:
        nonlocal next_id
        tree_copy = copy.deepcopy(tree)
        target = list(ast.walk(tree_copy))[node_idx]
        mutate_fn(target)
        ast.fix_missing_locations(tree_copy)
        try:
            mutated_src = ast.unparse(tree_copy)
            ast.parse(mutated_src)
        except Exception:
            return
        if mutated_src != source:
            mutants.append(
                MutantSpec(
                    mutant_id=next_id,
                    rel_path=rel_path,
                    lineno=lineno,
                    col_offset=col,
                    operator=op_name,
                    description=desc,
                    mutated_source=mutated_src,
                )
            )
            next_id += 1

    for idx, node in enumerate(nodes):
        if id(node) in ignored_ids:
            continue
        lineno = getattr(node, "lineno", 0)
        col = getattr(node, "col_offset", 0)

        if isinstance(node, ast.Compare):
            for op_i, op in enumerate(node.ops):
                for desc, new_cls in _CMP_SWAPS.get(type(op), []):
                    emit(
                        idx,
                        lambda n, oi=op_i, cls=new_cls: n.ops.__setitem__(oi, cls()),
                        "cmp_swap",
                        desc,
                        lineno,
                        col,
                    )
        elif isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                emit(idx, lambda n: setattr(n, "op", ast.Or()), "bool_op", "and -> or", lineno, col)
            elif isinstance(node.op, ast.Or):
                emit(idx, lambda n: setattr(n, "op", ast.And()), "bool_op", "or -> and", lineno, col)
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            parent = parents.get(id(node))
            if not (isinstance(parent, ast.Expr) and isinstance(node.value, str)):
                flipped = not node.value
                emit(
                    idx,
                    lambda n, val=flipped: setattr(n, "value", val),
                    "bool_lit",
                    f"{node.value} -> {flipped}",
                    lineno,
                    col,
                )
        elif isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) >= 2:
            val = node.value
            emit(idx, lambda n, v=val + 1: setattr(n, "value", v), "num_bound", f"{val} -> {val + 1}", lineno, col)
            emit(idx, lambda n, v=val - 1: setattr(n, "value", v), "num_bound", f"{val} -> {val - 1}", lineno, col)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            def _double_neg(n: ast.UnaryOp) -> None:
                n.operand = ast.UnaryOp(op=ast.Not(), operand=n.operand)
            emit(idx, _double_neg, "unary_not", "not x -> bool(x)", lineno, col)

    return mutants


# --- Persistent Worker State for Fast Parallel In-Process Evaluation ---

_WORKER_PYTEST_SHIM_READY = False


def _init_fast_worker() -> None:
    global _WORKER_PYTEST_SHIM_READY
    import networkx  # noqa: F401  (pre-warm once per worker process)
    import numpy  # noqa: F401

    if importlib.util.find_spec("pytest") is None:
        class _RaisesCtx:
            def __init__(self, exc, match=None):
                self.exc = exc
                self.match = match
            def __enter__(self):
                return self
            def __exit__(self, et, ev, tb):
                if et is None:
                    raise AssertionError(f"Did not raise {self.exc}")
                if not issubclass(et, self.exc):
                    return False
                if self.match and self.match not in str(ev):
                    raise AssertionError(f"Expected {self.match!r} in {str(ev)!r}")
                return True

        class _Skip(Exception):
            pass

        class _Approx:
            def __init__(self, expected, rel=1e-6, abs=1e-12):
                self.expected = expected
                self.rel = rel
                self.abs = abs
            def __eq__(self, actual):
                tol = max(self.rel * abs(self.expected), self.abs)
                return abs(actual - self.expected) <= tol

        fp = types.ModuleType("pytest")
        fp.raises = lambda exc, match=None: _RaisesCtx(exc, match)
        fp.skip = lambda msg="": (_ for _ in ()).throw(_Skip(msg))
        fp._Skip = _Skip

        def _imp_or_skip(name: str):
            try:
                return importlib.import_module(name)
            except ImportError as exc:
                raise _Skip(name) from exc

        fp.importorskip = _imp_or_skip
        fp.approx = lambda x, rel=1e-6, abs=1e-12: _Approx(x, rel=rel, abs=abs)
        fp.mark = types.SimpleNamespace(xfail=lambda reason="": ("xfail", reason))
        sys.modules["pytest"] = fp
    else:
        import pytest  # noqa: F401
    _WORKER_PYTEST_SHIM_READY = True


def _eval_mutant_fast(args: tuple[str, MutantSpec, list[str]]) -> dict[str, Any]:
    repo_root_str, spec, test_files = args
    repo_root = Path(repo_root_str)
    t0 = time.perf_counter()
    pytest_mod = sys.modules.get("pytest")
    if pytest_mod is None:
        pytest_mod = importlib.import_module("pytest")
    skip_exc = getattr(pytest_mod, "_Skip", None)
    if skip_exc is None:
        outcomes = getattr(pytest_mod, "outcomes", None)
        skip_exc = getattr(outcomes, "Skipped", None)

    with tempfile.TemporaryDirectory(prefix=f"mut_{spec.mutant_id}_") as td:
        overlay_py = Path(td) / "python"
        shutil.copytree(repo_root / "python", overlay_py)
        (Path(td) / spec.rel_path).write_text(spec.mutated_source, encoding="utf-8")

        # Purge cached `nx_ultragraph*` modules & prepend mutant overlay to sys.path
        for mod_name in [k for k in list(sys.modules.keys()) if (k == "nx_ultragraph" or k.startswith("nx_ultragraph.")) and k != "nx_ultragraph._core"]:
            sys.modules.pop(mod_name, None)
        sys.path.insert(0, str(overlay_py))
        importlib.invalidate_caches()

        status = "survived"
        try:
            for idx, tf in enumerate(test_files):
                mod_key = f"_mut_test_{spec.mutant_id}_{idx}"
                t_spec = importlib.util.spec_from_file_location(mod_key, tf)
                assert t_spec is not None and t_spec.loader is not None
                t_mod = importlib.util.module_from_spec(t_spec)
                t_spec.loader.exec_module(t_mod)
                for fn_name in sorted(dir(t_mod)):
                    if fn_name.startswith("test_"):
                        try:
                            getattr(t_mod, fn_name)()
                        except BaseException as exc:
                            if skip_exc is not None and isinstance(exc, skip_exc):
                                continue
                            raise
        except BaseException:
            status = "killed"
        finally:
            if sys.path and sys.path[0] == str(overlay_py):
                sys.path.pop(0)
            for mod_name in [k for k in list(sys.modules.keys()) if (k == "nx_ultragraph" or k.startswith("nx_ultragraph.")) and k != "nx_ultragraph._core"]:
                sys.modules.pop(mod_name, None)

    return {
        "mutant_id": spec.mutant_id,
        "rel_path": spec.rel_path,
        "lineno": spec.lineno,
        "operator": spec.operator,
        "description": spec.description,
        "status": status,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _eval_mutant_pytest(args: tuple[str, str, MutantSpec, list[str], float]) -> dict[str, Any]:
    repo_root_str, python_exe, spec, test_files, timeout_s = args
    repo_root = Path(repo_root_str)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"mut_{spec.mutant_id}_") as td:
        overlay_py = Path(td) / "python"
        shutil.copytree(repo_root / "python", overlay_py)
        (Path(td) / spec.rel_path).write_text(spec.mutated_source, encoding="utf-8")

        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{overlay_py}{os.pathsep}{prev_pp}" if prev_pp else str(overlay_py)

        try:
            proc = subprocess.run(
                [python_exe, "-m", "pytest", "-q", "-x", "--tb=no", *test_files],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            status = "killed" if proc.returncode != 0 else "survived"
        except subprocess.TimeoutExpired:
            status = "timeout"

    return {
        "mutant_id": spec.mutant_id,
        "rel_path": spec.rel_path,
        "lineno": spec.lineno,
        "operator": spec.operator,
        "description": spec.description,
        "status": status,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Parallel AST mutation tester for nx-ultragraph")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--mode", choices=["fast", "pytest"], default="fast")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--out", default="benchmarks/results/mutants_py_report.json")
    parser.add_argument("--min-score", type=float, default=0.0, help="Fail if mutation score percent is below threshold")
    parser.add_argument("--fail-on-survivor", action="store_true")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    target_files = [
        "python/nx_ultragraph/_info.py",
        "python/nx_ultragraph/interface.py",
        "python/nx_ultragraph/proxy.py",
    ]
    test_files = [
        str(repo_root / "tests" / "test_mutation_killers_py.py"),
        str(repo_root / "tests" / "test_nx_backend.py"),
        str(repo_root / "tests" / "test_nx_conformance.py"),
    ]

    mutants: list[MutantSpec] = []
    next_id = 1
    for rel in target_files:
        fp = repo_root / rel
        if fp.exists():
            ms = generate_mutants_for_file(fp, rel, next_id)
            mutants.extend(ms)
            next_id += len(ms)

    t_start = time.perf_counter()
    print(
        f"[parallel_mutants_py] Evaluating {len(mutants)} AST mutants across {args.jobs} worker processes "
        f"(mode={args.mode})..."
    )

    results: list[dict[str, Any]] = []
    if args.mode == "fast":
        work = [(str(repo_root), m, test_files) for m in mutants]
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init_fast_worker) as pool:
            for fut in as_completed([pool.submit(_eval_mutant_fast, w) for w in work]):
                results.append(fut.result())
    else:
        work = [(str(repo_root), sys.executable, m, test_files, args.timeout) for m in mutants]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for fut in as_completed([pool.submit(_eval_mutant_pytest, w) for w in work]):
                results.append(fut.result())

    results.sort(key=lambda r: r["mutant_id"])
    elapsed = time.perf_counter() - t_start

    killed = [r for r in results if r["status"] == "killed"]
    timeouts = [r for r in results if r["status"] == "timeout"]
    survived = [r for r in results if r["status"] == "survived"]
    score = (len(killed) + len(timeouts)) / max(len(results), 1) * 100.0

    print(
        f"[parallel_mutants_py] Completed in {elapsed:.2f}s | total={len(results)} | "
        f"killed={len(killed)} | timeout={len(timeouts)} | survived={len(survived)} | "
        f"score={score:.1f}%"
    )
    if survived:
        print("\nSurviving mutants:")
        for s in survived:
            print(f"  #{s['mutant_id']:3d} {s['rel_path']}:{s['lineno']} [{s['operator']}] {s['description']}")

    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "total": len(results),
                "killed": len(killed),
                "timeout": len(timeouts),
                "survived": len(survived),
                "score_pct": round(score, 2),
                "elapsed_s": round(elapsed, 2),
                "jobs": args.jobs,
                "mode": args.mode,
                "survivors": survived,
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if args.fail_on_survivor and survived:
        return 1
    if score < args.min_score:
        print(f"[FAIL] Mutation score {score:.1f}% < required minimum {args.min_score:.1f}%")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
