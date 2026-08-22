#!/usr/bin/env python3
"""Tune a single KernelBench problem file using LLM4LLM."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from _common import (
    build_history,
    default_run_name,
    ensure_kernelbench_importable,
    get_baseline_time_ms,
    infer_level_from_problem_path,
    load_baseline_json,
    repo_root,
    save_candidates,
    validate_run_name,
    write_json,
)


def _try_parse_problem_id(problem_file: str) -> int | None:
    try:
        return int(problem_file.split("_", 1)[0])
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM4LLM KernelBench single-file tuner")

    parser.add_argument(
        "--file",
        # default="third_party/KernelBench/KernelBench/level2/2_ConvTranspose2d_BiasAdd_Clamp_Scaling_Clamp_Divide.py",
        default="third_party/KernelBench/KernelBench/level2/3_ConvTranspose3d_Sum_LayerNorm_AvgPool_GELU.py",
        help="Path to a KernelBench problem .py file (contains Model/get_inputs/get_init_inputs)",
    )
    parser.add_argument(
        "--level",
        type=int,
        choices=[1, 2, 3],
        default=2,
        help="KernelBench level (optional if inferable from the file path)",
    )

    parser.add_argument(
        "--run-name",
        default=None,
        help="Run name under runs dir (default: auto from model/backend/precision/level/problem)",
    )
    parser.add_argument(
        "--runs-dir",
        default=str(repo_root() / "benchmark" / "kernelbench" / "runs"),
        help="Directory to store runs (default: benchmark/kernelbench/runs)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")

    parser.add_argument(
        "--kernelbench-root",
        default=str(repo_root() / "third_party" / "KernelBench"),
        help="KernelBench repo root (default: third_party/KernelBench)",
    )

    parser.add_argument(
        "--backend",
        choices=["triton", "cuda", "tilelang"],
        default="triton",
        help="Target backend (default: triton)",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp32",
        help="Precision used by KernelBench eval (default: fp16)",
    )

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

    # parser.add_argument("--model-name", default="DeepSeek-R1", help="LLM model name")
    parser.add_argument("--model-name", default="google/gemini-3-pro-preview", help="LLM model name")
    parser.add_argument(
        "--summary-model-name",
        default=None,
        help="LLM model for restart short-note summarization (uses LLM_SUMMARY_* endpoint; default: same as --model-name)",
    )
    # parser.add_argument("--model-name", default="qwen/qwen3-coder:free", help="LLM model name")
    # parser.add_argument("--model-name", default="Kimi-K2-Thinking", help="LLM model name")
    parser.add_argument("--temperature", type=float, default=1.0, help="LLM temperature")
    parser.add_argument("--max-iterations", type=int, default=5, help="Max generation iterations")
    parser.add_argument("--target-speedup", type=float, default=None, help="Stop when speedup >= target")
    parser.add_argument(
        "--stop-on-first-success",
        action="store_true",
        help="Stop after first correct kernel (default: keep optimizing until max iterations)",
    )
    parser.add_argument("--no-rag", action="store_true", help="Disable RAG context")
    parser.add_argument(
        "--prompt-option",
        choices=["zero_shot", "one_shot", "few_shot"],
        default="one_shot",
        help="KernelBench prompt option (default: one_shot)",
    )
    parser.add_argument("--num-correct-trials", type=int, default=5, help="Correctness trials (default: 5)")
    parser.add_argument("--num-perf-trials", type=int, default=100, help="Perf trials (default: 100)")
    parser.add_argument("--no-performance", action="store_true", help="Disable performance measurement")
    parser.add_argument("--verbose", action="store_true", help="Verbose KernelBench eval output")
    # CUDA isolation
    parser.add_argument(
        "--no-isolated-eval",
        action="store_true",
        help="Disable subprocess isolation for eval (faster but CUDA crashes affect all remaining tests)",
    )
    parser.add_argument("--eval-timeout", type=float, default=120.0, help="Timeout (seconds) for each isolated eval")
    # Autotune argument (PAT mode only)
    parser.add_argument(
        "--prompt-autotune",
        action="store_true",
        help="Prompt-based autotune (PAT): instruct LLM to generate @triton.autotune directly in code",
    )
    # Single-sample exploration helpers
    parser.add_argument("--no-playbook", action="store_true", help="Disable short prompt playbook")
    parser.add_argument("--no-restart", action="store_true", help="Disable restart-on-plateau")
    parser.add_argument("--restart-patience", type=int, default=2, help="Restart after N non-improving iterations")
    parser.add_argument("--restart-max-resets", type=int, default=2, help="Max restarts per problem")
    parser.add_argument(
        "--no-llm-restart-summary",
        action="store_true",
        help="Disable LLM-based restart short-note summarization and use heuristic notes",
    )
    parser.add_argument("--experience-max-bullets", type=int, default=6, help="Max bullets in experience memory")
    parser.add_argument("--experience-max-chars", type=int, default=600, help="Max chars of experience memory")

    args = parser.parse_args()

    kernelbench_root = Path(args.kernelbench_root).resolve()
    ensure_kernelbench_importable(kernelbench_root)

    from llm4llm.optimizer import KernelOptimizationAgent

    problem_path = Path(args.file).resolve()
    if not problem_path.exists():
        raise SystemExit(f"Problem file not found: {problem_path}")

    level = args.level if args.level is not None else infer_level_from_problem_path(problem_path)
    if level is None:
        raise SystemExit("Unable to infer --level from --file path; please pass --level explicitly.")

    problem_name = problem_path.stem
    autotune_mode = "pat" if args.prompt_autotune else None
    run_name = (
        validate_run_name(args.run_name)
        if args.run_name
        else default_run_name(
            model_name=args.model_name,
            backend=args.backend,
            precision=args.precision,
            level=level,
            problem_name=problem_name,
            temperature=args.temperature,
            autotune_mode=autotune_mode,
            no_rag=args.no_rag,
            no_restart=args.no_restart,
        )
    )
    run_dir = Path(args.runs_dir).resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    baseline_data = load_baseline_json(
        Path(args.baseline_dir).resolve() if args.baseline_dir else None, args.baseline_file
    )

    print("=" * 70)
    print("LLM4LLM KernelBench File Tuner")
    print("=" * 70)
    print(f"Run name: {run_name}")
    print(f"Level: {level}")
    print(f"Backend: {args.backend}")
    print(f"Precision: {args.precision}")
    print(f"Model: {args.model_name}")
    print(f"Temperature: {args.temperature}")
    print(f"Max iterations: {args.max_iterations}")
    print(f"RAG: {'enabled' if not args.no_rag else 'disabled'}")
    summary_model = args.summary_model_name or args.model_name
    print(f"Restart summary model: {summary_model}")
    print(f"LLM restart summary: {'enabled' if not args.no_llm_restart_summary else 'disabled'}")
    print(f"Playbook: {'enabled' if not args.no_playbook else 'disabled'}")
    restart_status = "enabled" if not args.no_restart else "disabled"
    print(f"Restart: {restart_status} (patience={args.restart_patience}, max_resets={args.restart_max_resets})")
    autotune_status = "PAT" if args.prompt_autotune else "disabled"
    print(f"Autotune: {autotune_status}")
    print("=" * 70)

    agent = KernelOptimizationAgent(
        model_name=args.model_name,
        backend=args.backend,
        max_iterations=args.max_iterations,
        temperature=args.temperature,
        use_rag=not args.no_rag,
        prompt_option=args.prompt_option,
        precision=args.precision,
        num_correct_trials=args.num_correct_trials,
        num_perf_trials=args.num_perf_trials,
        measure_performance=not args.no_performance,
        target_speedup=args.target_speedup,
        stop_on_first_success=args.stop_on_first_success,
        verbose=args.verbose,
        use_isolated_eval=not args.no_isolated_eval,
        eval_timeout=args.eval_timeout,
        prompt_autotune=args.prompt_autotune,
        include_case_study_playbook=not args.no_playbook,
        restart_on_plateau=not args.no_restart,
        restart_patience=args.restart_patience,
        restart_max_resets=args.restart_max_resets,
        use_llm_restart_summary=not args.no_llm_restart_summary,
        summary_model_name=args.summary_model_name,
        experience_max_bullets=args.experience_max_bullets,
        experience_max_chars=args.experience_max_chars,
    )

    problem_id = _try_parse_problem_id(problem_path.name)
    out_dir = run_dir / f"level{level}" / problem_name
    result_path = out_dir / "result.json"

    if result_path.exists() and not args.overwrite:
        existing: dict[str, Any] | None = None
        try:
            existing = json.loads(result_path.read_text())
        except Exception:
            existing = None
        existing_status = (existing or {}).get("status")
        if existing_status in (None, "done"):
            print(f"Skipping existing: {result_path}")
            return 0
        print(f"Found incomplete result.json (status={existing_status!r}); re-tuning: {result_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    ref_src = problem_path.read_text()
    (out_dir / "reference.py").write_text(ref_src)

    baseline_time_ms = get_baseline_time_ms(
        baseline_data, level=level, problem_filename=problem_path.name
    )

    run_config = {
        "run_name": run_name,
        "mode": "single_file",
        "level": level,
        "backend": args.backend,
        "precision": args.precision,
        "model_name": args.model_name,
        "temperature": args.temperature,
        "max_iterations": args.max_iterations,
        "target_speedup": args.target_speedup,
        "stop_on_first_success": args.stop_on_first_success,
        "use_rag": not args.no_rag,
        "prompt_option": args.prompt_option,
        "num_correct_trials": args.num_correct_trials,
        "num_perf_trials": args.num_perf_trials,
        "measure_performance": not args.no_performance,
        "kernelbench_root": str(kernelbench_root),
        "problem_file": str(problem_path),
        "baseline_dir": str(Path(args.baseline_dir).resolve()) if args.baseline_dir else None,
        "baseline_file": args.baseline_file if args.baseline_dir else None,
        "include_case_study_playbook": not args.no_playbook,
        "restart_on_plateau": not args.no_restart,
        "restart_patience": args.restart_patience,
        "restart_max_resets": args.restart_max_resets,
        "use_llm_restart_summary": not args.no_llm_restart_summary,
        "summary_model_name": args.summary_model_name,
        "experience_max_bullets": args.experience_max_bullets,
        "experience_max_chars": args.experience_max_chars,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(run_dir / "generation_config.json", run_config)

    print(f"Tuning: level{level}/{problem_name} (backend={args.backend})")
    best_kernel_path = out_dir / "best_kernel.py"
    start = time.time()
    saved_candidates = 0
    last_best_code: str | None = None

    def _write_progress(state: dict[str, Any]) -> None:
        nonlocal saved_candidates, last_best_code
        candidates = list(state.get("candidates") or [])
        if len(candidates) > saved_candidates:
            save_candidates(
                candidates=candidates[saved_candidates:],
                out_dir=out_dir,
                run_dir=run_dir,
                problem_id=problem_id,
                problem_name=problem_name,
                problem_filename=problem_path.name,
            )
            saved_candidates = len(candidates)

        history = build_history(candidates=candidates)
        any_correct = any(bool(c.get("correctness")) for c in candidates)
        kernel_time_ms = state.get("best_kernel_time_ms") or state.get("kernel_time_ms")
        baseline_ms_now = state.get("baseline_time_ms") or baseline_time_ms
        speedup = (
            (baseline_ms_now / kernel_time_ms)
            if (baseline_ms_now and kernel_time_ms and kernel_time_ms > 0)
            else state.get("best_speedup") or state.get("speedup")
        )
        best_code = state.get("best_kernel_code") or ""
        if best_code and best_code != last_best_code:
            best_kernel_path.write_text(best_code)
            last_best_code = best_code

        summary: dict[str, Any] = {
            "status": "running",
            "problem_id": problem_id,
            "problem_name": problem_name,
            "problem_file": problem_path.name,
            "backend": args.backend,
            "precision": args.precision,
            "success": any_correct,
            "compiled": bool(state.get("compiled")) if "compiled" in state else None,
            "iterations": int(state.get("iterations") or 0),
            "kernel_time_ms": kernel_time_ms,
            "baseline_time_ms": baseline_ms_now,
            "speedup": speedup,
            "error": None if any_correct else state.get("error_details"),
            "num_candidates": len(candidates),
            "best_kernel_path": "best_kernel.py" if best_code else None,
            "elapsed_s": time.time() - start,
            "history": history,
        }
        write_json(result_path, summary)

    # Initialize result.json early so we have a live progress file even if the run crashes mid-problem.
    write_json(
        result_path,
        {
            "status": "running",
            "problem_id": problem_id,
            "problem_name": problem_name,
            "problem_file": problem_path.name,
            "backend": args.backend,
            "precision": args.precision,
            "success": False,
            "compiled": None,
            "iterations": 0,
            "kernel_time_ms": None,
            "baseline_time_ms": baseline_time_ms,
            "speedup": None,
            "error": None,
            "num_candidates": 0,
            "best_kernel_path": None,
            "elapsed_s": 0.0,
            "history": {"per_iteration": []},
        },
    )
    try:
        result = agent.optimize_ref(
            ref_torch_str=ref_src,
            module_name=problem_name,
            baseline_time_ms=baseline_time_ms,
            on_progress=_write_progress,
        )
    except Exception as e:
        result = {"success": False, "error": str(e), "iterations": 0, "candidates": []}
    elapsed_s = time.time() - start

    candidates = list(result.get("candidates") or [])
    best_code = result.get("kernel_code") or ""
    if best_code:
        best_kernel_path.write_text(best_code)

    # Save any remaining candidates (progress callback writes incrementally).
    if len(candidates) > saved_candidates:
        save_candidates(
            candidates=candidates[saved_candidates:],
            out_dir=out_dir,
            run_dir=run_dir,
            problem_id=problem_id,
            problem_name=problem_name,
            problem_filename=problem_path.name,
        )
        saved_candidates = len(candidates)

    # Build history using shared function
    history = build_history(candidates=candidates)

    summary: dict[str, Any] = {
        "status": "done",
        "problem_id": problem_id,
        "problem_name": problem_name,
        "problem_file": problem_path.name,
        "backend": args.backend,
        "precision": args.precision,
        "success": bool(result.get("success")),
        "compiled": bool(result.get("compiled")) if "compiled" in result else None,
        "iterations": int(result.get("iterations") or 0),
        "kernel_time_ms": result.get("kernel_time_ms"),
        "baseline_time_ms": result.get("baseline_time_ms") or baseline_time_ms,
        "speedup": result.get("speedup"),
        "error": result.get("error"),
        "num_candidates": len(candidates),
        "best_kernel_path": "best_kernel.py" if best_code else None,
        "elapsed_s": elapsed_s,
        "history": history,
    }
    write_json(result_path, summary)

    run_summary = {
        "run_name": args.run_name,
        "level": level,
        "backend": args.backend,
        "precision": args.precision,
        "total": 1,
        "success": 1 if summary["success"] else 0,
        "success_rate": 1.0 if summary["success"] else 0.0,
        "results": [summary],
    }
    write_json(run_dir / "summary.json", run_summary)

    print(f"Done. Success: {run_summary['success']}/1")
    print(f"Run dir: {run_dir}")
    return 0 if summary["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
