#!/usr/bin/env python3
"""Evaluate saved KernelBench generations produced by LLM4LLM.

This script expects the directory layout produced by:
  `benchmark/kernelbench/tune_level.py` or `benchmark/kernelbench/tune_file.py`
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any


import json

from _common import (
    ensure_kernelbench_importable,
    get_baseline_time_ms,
    load_baseline_json,
    make_json_safe,
    repo_root,
    write_json,
)


def _get_precision_dtype(precision: str):
    import torch

    if precision == "fp32":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported precision: {precision}")


def _eval_kernel(
    *,
    ref_src: str,
    kernel_src: str,
    backend: str,
    precision: str,
    num_correct_trials: int,
    num_perf_trials: int,
    measure_performance: bool,
    verbose: bool,
    baseline_time_ms: float | None,
) -> dict[str, Any]:
    from src.eval import eval_kernel_against_ref

    precision_dtype = _get_precision_dtype(precision)
    check_for_excessive_speedup = baseline_time_ms is None
    res = eval_kernel_against_ref(
        original_model_src=ref_src,
        custom_model_src=kernel_src,
        verbose=verbose,
        measure_performance=measure_performance,
        num_correct_trials=num_correct_trials,
        num_perf_trials=num_perf_trials,
        backend=backend,
        precision=precision_dtype,
        check_for_excessive_speedup=check_for_excessive_speedup,
    )
    if res is None:
        return {
            "compiled": False,
            "correctness": False,
            "kernel_time_ms": None,
            "baseline_time_ms": baseline_time_ms,
            "speedup": None,
            "error": "Evaluation returned None (possible lock file error)",
            "metadata": {},
        }

    kernel_time_ms = res.runtime if res.runtime and res.runtime > 0 else None
    measured_baseline = res.ref_runtime if res.ref_runtime and res.ref_runtime > 0 else None
    baseline_final = baseline_time_ms if baseline_time_ms is not None else measured_baseline
    speedup = (
        (baseline_final / kernel_time_ms)
        if (baseline_final and kernel_time_ms and kernel_time_ms > 0)
        else None
    )

    return {
        "compiled": bool(res.compiled),
        "correctness": bool(res.correctness),
        "kernel_time_ms": kernel_time_ms,
        "baseline_time_ms": baseline_final,
        "speedup": speedup,
        "error": None,
        "metadata": make_json_safe(getattr(res, "metadata", {})),
        "kernel_runtime_stats": make_json_safe(getattr(res, "runtime_stats", None)),
        "ref_runtime_stats": make_json_safe(getattr(res, "ref_runtime_stats", None)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved LLM4LLM KernelBench generations")

    run_group = parser.add_mutually_exclusive_group(required=True)
    run_group.add_argument("--run-name", help="Run name under runs dir")
    run_group.add_argument("--run-dir", help="Direct path to a run directory")

    parser.add_argument(
        "--runs-dir",
        default=str(repo_root() / "benchmark" / "kernelbench" / "runs"),
        help="Runs directory (default: benchmark/kernelbench/runs)",
    )
    parser.add_argument("--level", type=int, required=True, choices=[1, 2, 3], help="KernelBench level")
    parser.add_argument("--problem-id", type=int, default=None, help="Only evaluate a single problem id")
    parser.add_argument(
        "--subset",
        nargs=2,
        type=int,
        default=None,
        metavar=("START_ID", "END_ID"),
        help="Only evaluate problems in [START_ID, END_ID] (inclusive)",
    )

    parser.add_argument(
        "--kernelbench-root",
        default=str(repo_root() / "third_party" / "KernelBench"),
        help="KernelBench repo root (default: third_party/KernelBench)",
    )

    parser.add_argument(
        "--backend",
        choices=["triton", "cuda", "tilelang"],
        default=None,
        help="Backend override (default: read from generation_config.json if present)",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default=None,
        help="Precision override (default: read from generation_config.json if present)",
    )

    parser.add_argument("--num-correct-trials", type=int, default=5, help="Correctness trials (default: 5)")
    parser.add_argument("--num-perf-trials", type=int, default=100, help="Perf trials (default: 100)")
    parser.add_argument("--no-performance", action="store_true", help="Disable performance measurement")
    parser.add_argument("--verbose", action="store_true", help="Verbose KernelBench eval output")

    parser.add_argument(
        "--baseline-dir",
        default=None,
        help="Optional baseline timing folder (e.g. third_party/KernelBench/results/timing/A100-...)",
    )
    parser.add_argument(
        "--baseline-file",
        default="baseline_time_torch.json",
        help="Baseline JSON filename under baseline-dir (default: baseline_time_torch.json)",
    )
    parser.add_argument(
        "--measure-baseline",
        action="store_true",
        help="Force measuring reference runtime (ignore baseline reuse)",
    )

    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve() if args.run_dir else (Path(args.runs_dir).resolve() / args.run_name)
    if not run_dir.is_dir():
        print(f"Run dir not found: {run_dir}")
        return 1

    kernelbench_root = Path(args.kernelbench_root).resolve()
    ensure_kernelbench_importable(kernelbench_root)

    generation_cfg_path = run_dir / "generation_config.json"
    generation_cfg: dict[str, Any] = {}
    if generation_cfg_path.exists():
        try:
            generation_cfg = json.loads(generation_cfg_path.read_text())
        except Exception:
            generation_cfg = {}

    backend = args.backend or generation_cfg.get("backend") or "triton"
    precision = args.precision or generation_cfg.get("precision") or "fp32"

    baseline_data = load_baseline_json(
        Path(args.baseline_dir).resolve() if args.baseline_dir else None, args.baseline_file
    )

    level_dir = run_dir / f"level{args.level}"
    if not level_dir.is_dir():
        print(f"Level dir not found in run: {level_dir}")
        return 1

    # Collect problem dirs, infer problem_id from name prefix.
    problem_dirs: list[tuple[int, Path]] = []
    for p in level_dir.iterdir():
        if not p.is_dir():
            continue
        try:
            pid = int(p.name.split("_", 1)[0])
        except ValueError:
            continue
        problem_dirs.append((pid, p))
    problem_dirs.sort(key=lambda x: x[0])

    if args.problem_id is not None:
        problem_dirs = [(pid, p) for pid, p in problem_dirs if pid == args.problem_id]
    elif args.subset is not None:
        start_id, end_id = args.subset
        problem_dirs = [(pid, p) for pid, p in problem_dirs if start_id <= pid <= end_id]

    if not problem_dirs:
        print("No problems selected.")
        return 1

    eval_results: list[dict[str, Any]] = []
    ok_count = 0

    for idx, (problem_id, problem_dir) in enumerate(problem_dirs, 1):
        problem_name = problem_dir.name
        ref_path = problem_dir / "reference.py"
        best_kernel_path = problem_dir / "best_kernel.py"
        result_path = problem_dir / "result.json"

        if not ref_path.exists():
            print(f"[{idx}/{len(problem_dirs)}] Missing reference.py: {problem_name}")
            continue
        if not best_kernel_path.exists():
            print(f"[{idx}/{len(problem_dirs)}] Missing best_kernel.py: {problem_name}")
            continue

        ref_src = ref_path.read_text()
        kernel_src = best_kernel_path.read_text()

        problem_file = None
        saved_baseline = None
        if result_path.exists():
            try:
                saved = json.loads(result_path.read_text())
                problem_file = saved.get("problem_file")
                saved_baseline = saved.get("baseline_time_ms")
            except Exception:
                pass

        baseline_time_ms = None
        if args.measure_baseline:
            baseline_time_ms = None
        elif baseline_data is not None and problem_file is not None:
            baseline_time_ms = get_baseline_time_ms(
                baseline_data, level=args.level, problem_filename=str(problem_file)
            )
        elif saved_baseline is not None:
            try:
                baseline_time_ms = float(saved_baseline)
            except (TypeError, ValueError):
                baseline_time_ms = None

        print(f"[{idx}/{len(problem_dirs)}] Evaluating: {problem_name} (backend={backend}, precision={precision})")
        start = time.time()
        res = _eval_kernel(
            ref_src=ref_src,
            kernel_src=kernel_src,
            backend=backend,
            precision=precision,
            num_correct_trials=args.num_correct_trials,
            num_perf_trials=args.num_perf_trials,
            measure_performance=not args.no_performance,
            verbose=args.verbose,
            baseline_time_ms=baseline_time_ms,
        )
        elapsed_s = time.time() - start

        entry = {
            "problem_id": problem_id,
            "problem_name": problem_name,
            "problem_file": problem_file,
            "backend": backend,
            "precision": precision,
            "compiled": res.get("compiled"),
            "correctness": res.get("correctness"),
            "kernel_time_ms": res.get("kernel_time_ms"),
            "baseline_time_ms": res.get("baseline_time_ms"),
            "speedup": res.get("speedup"),
            "error": res.get("error"),
            "elapsed_s": elapsed_s,
            "metadata": res.get("metadata"),
            "kernel_runtime_stats": res.get("kernel_runtime_stats"),
            "ref_runtime_stats": res.get("ref_runtime_stats"),
        }
        write_json(problem_dir / "eval_result.json", entry)
        eval_results.append(entry)

        if entry.get("compiled") and entry.get("correctness"):
            ok_count += 1

    summary = {
        "run_dir": str(run_dir),
        "level": args.level,
        "backend": backend,
        "precision": precision,
        "total": len(eval_results),
        "compiled_and_correct": ok_count,
        "pass_rate": (ok_count / len(eval_results)) if eval_results else 0.0,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": eval_results,
    }
    write_json(run_dir / "eval_results.json", summary)

    print(f"Done. Passed: {ok_count}/{len(eval_results)}")
    return 0 if ok_count == len(eval_results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
