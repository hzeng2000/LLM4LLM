#!/usr/bin/env python3
"""CLI: Optimize PyTorch modules to Triton/CUDA/TileLang kernels.

This script integrates with the extraction pipeline to translate/optimize
extracted PyTorch modules to optimized GPU kernels.

Usage:
    # Optimize single task
    python scripts/run_optimize.py --task-dir workspace/Qwen3-4B-Instruct-2507/<module>/<variant>
    
    # Optimize all modules in a workspace
    python scripts/run_optimize.py --workspace workspace/Qwen3-4B-Instruct-2507 --all
    
    # With specific backend and RAG disabled
    python scripts/run_optimize.py -t workspace/model/<module>/<variant> --backend cuda --no-rag
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

# Load environment variables
from dotenv import load_dotenv
load_dotenv()


# ---------------------------------------------------------------------------
# Utility helpers (mirrors benchmark/kernelbench/_common.py)
# ---------------------------------------------------------------------------

def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def _sanitize(value: str) -> str:
    s = str(value).strip()
    s = s.replace("/", "_").replace("\\", "_")
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("._-")
    return s or "unnamed"


def _build_run_name(
    *,
    model_name: str,
    backend: str,
    precision: str = "fp32",
    temperature: float | None = None,
    autotune_mode: str | None = None,
) -> str:
    """Build a run name, mirroring benchmark/kernelbench/_common.py:default_run_name."""
    if "/" in model_name:
        model_name = model_name.split("/")[-1]
    model_name = model_name.lower()

    parts = [
        _sanitize(model_name),
        _sanitize(backend),
        _sanitize(precision),
    ]
    if temperature is not None:
        parts.append(_sanitize(f"t{temperature:.3g}"))
    if autotune_mode:
        parts.append(autotune_mode)
    return "_".join(parts)[:160]


def _detect_precision(task_dir: Path) -> str:
    """Detect evaluation precision from profiled meta_data.json.

    Reads ``input_dtypes`` from metadata and maps the *lowest-precision*
    floating-point dtype to an eval precision string (fp32/fp16/bf16).
    Falls back to ``fp32`` when the metadata is unavailable.
    """
    _DTYPE_TO_PRECISION = {
        "torch.bfloat16": "bf16",
        "torch.float16": "fp16",
        "torch.float32": "fp32",
        "torch.float64": "fp32",
    }
    meta_path = task_dir / "meta_data.json"
    captured_path = task_dir / "input_tensors.pt"
    state_path = task_dir / "module_state.pt"

    def _scan_value(value: Any) -> str | None:
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            return str(value.dtype)
        if isinstance(value, (list, tuple)):
            for item in value:
                dtype = _scan_value(item)
                if dtype:
                    return dtype
        if isinstance(value, dict):
            for item in value.values():
                dtype = _scan_value(item)
                if dtype:
                    return dtype
        return None

    def _map_dtypes(dtypes: list[str]) -> str:
        priority = ["bf16", "fp16", "fp32"]
        best = "fp32"
        for dt in dtypes:
            mapped = _DTYPE_TO_PRECISION.get(dt)
            if mapped and priority.index(mapped) < priority.index(best):
                best = mapped
        return best

    try:
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            dtypes = meta.get("input_dtypes", [])
            if dtypes:
                return _map_dtypes(dtypes)

        if captured_path.exists():
            raw = torch.load(captured_path, map_location="cpu", weights_only=False)
            if isinstance(raw, (list, tuple)) and len(raw) > 0:
                first = raw[0]
                if isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[1], dict):
                    args_tuple, kwargs_dict = first
                    captured_dtype = _scan_value(args_tuple)
                    if captured_dtype is None:
                        captured_dtype = _scan_value(kwargs_dict)
                else:
                    captured_dtype = _scan_value(raw)
            else:
                captured_dtype = _scan_value(raw)
            if captured_dtype:
                return _map_dtypes([captured_dtype])

        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            state_dtype = _scan_value(state)
            if state_dtype:
                return _map_dtypes([state_dtype])

        return "fp32"
    except Exception:
        return "fp32"


def _build_history(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "per_iteration": [
            {
                "iteration": c.get("iteration"),
                "compiled": bool(c.get("compiled")),
                "correct": bool(c.get("correctness")),
                "kernel_time_ms": c.get("kernel_time_ms"),
                "speedup": c.get("speedup"),
                "error_short": (c.get("error_details") or "")[:100] if not c.get("correctness") else None,
            }
            for c in candidates
        ]
    }


def _save_candidates(
    candidates: list[dict[str, Any]],
    out_dir: Path,
    run_dir: Path,
    task_name: str,
    start_idx: int = 0,
    *,
    runtime_safety_gate: bool = False,
    real_input_validation: bool = False,
) -> None:
    success_dir = out_dir / "candidates" / "success"
    failed_dir = out_dir / "candidates" / "failed"
    success_dir.mkdir(parents=True, exist_ok=True)
    failed_dir.mkdir(parents=True, exist_ok=True)

    for cand in candidates[start_idx:]:
        ok = _candidate_is_usable(
            cand,
            runtime_safety_gate=runtime_safety_gate,
            real_input_validation=real_input_validation,
        )
        target = success_dir if ok else failed_dir
        iteration = cand.get("iteration", start_idx)
        stem = f"iter_{iteration:03d}"
        if cand.get("is_autotuned"):
            stem += "_autotune"
        code_path = target / f"{stem}.py"
        code_path.write_text(cand.get("kernel_code") or "")
        meta = {k: v for k, v in cand.items() if k != "kernel_code"}
        meta["task_name"] = task_name
        meta["saved_kernel_path"] = str(code_path.relative_to(run_dir))
        _write_json(target / f"{stem}.json", meta)



def _load_persisted_candidates(out_dir: Path) -> list[dict[str, Any]]:
    """Load candidate metadata previously written by _save_candidates()."""
    rows: list[dict[str, Any]] = []
    for status_dir in ("success", "failed"):
        cand_dir = out_dir / "candidates" / status_dir
        if not cand_dir.exists():
            continue
        for path in sorted(cand_dir.glob("iter_*.json")):
            try:
                rows.append(json.loads(path.read_text()))
            except Exception:
                continue
    rows.sort(key=lambda x: int(x.get("iteration") or 0))
    return rows


def _candidate_is_usable(
    cand: dict[str, Any],
    *,
    runtime_safety_gate: bool,
    real_input_validation: bool,
) -> bool:
    if not bool(cand.get("compiled")):
        return False
    if not bool(cand.get("correctness")):
        return False
    if runtime_safety_gate and cand.get("runtime_safety_pass") is False:
        return False
    if real_input_validation and cand.get("real_input_validation_pass") is False:
        return False
    return True


def _recover_result_from_disk(
    *,
    out_dir: Path,
    runtime_safety_gate: bool,
    real_input_validation: bool,
) -> dict[str, Any] | None:
    """Recover best persisted candidate after a terminal API/network failure."""
    persisted = _load_persisted_candidates(out_dir)
    if not persisted:
        return None

    usable = [
        c for c in persisted
        if _candidate_is_usable(
            c,
            runtime_safety_gate=runtime_safety_gate,
            real_input_validation=real_input_validation,
        )
    ]
    if not usable:
        return {
            "success": False,
            "compiled": None,
            "iterations": max(int(c.get("iteration") or 0) for c in persisted),
            "candidates": persisted,
            "recovered_from_disk": True,
        }

    def _score(c: dict[str, Any]) -> tuple[float, float]:
        speedup = float(c.get("speedup") or 0.0)
        kernel_ms = float(c.get("kernel_time_ms") or 1e30)
        return (speedup, -kernel_ms)

    best = max(usable, key=_score)
    kernel_code = None
    saved_rel = best.get("saved_kernel_path")
    if isinstance(saved_rel, str):
        saved_path = out_dir / saved_rel
        if saved_path.exists():
            try:
                kernel_code = saved_path.read_text()
            except Exception:
                kernel_code = None
    if kernel_code is None:
        best_kernel_path = out_dir / "best_kernel.py"
        if best_kernel_path.exists():
            try:
                kernel_code = best_kernel_path.read_text()
            except Exception:
                kernel_code = None

    return {
        "success": True,
        "compiled": bool(best.get("compiled")),
        "iterations": max(int(c.get("iteration") or 0) for c in persisted),
        "kernel_time_ms": best.get("kernel_time_ms"),
        "baseline_time_ms": best.get("baseline_time_ms"),
        "speedup": best.get("speedup"),
        "error": None,
        "candidates": persisted,
        "kernel_code": kernel_code,
        "best_kernel_path": best.get("saved_kernel_path"),
        "recovered_from_disk": True,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Translate PyTorch code to Triton/CUDA kernels",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single task optimize
  python scripts/run_optimize.py -t workspace/Qwen3-4B-Instruct-2507/<module>/<variant>
  
  # Optimize all tasks in workspace
  python scripts/run_optimize.py -w workspace/Qwen3-4B-Instruct-2507 --all
  
  # Use specific model and backend
  python scripts/run_optimize.py -t workspace/model/<module>/<variant> --model gpt-4o --backend cuda
        """,
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--task-dir", "-t",
        type=str,
        help="Path to single task artifact directory",
    )
    input_group.add_argument(
        "--workspace", "-w",
        type=str,
        help="Path to workspace directory (use with --all)",
    )
    
    # Optimization options
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Optimize all tasks in workspace",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="triton_kernel.py",
        help="Output filename (default: triton_kernel.py)",
    )
    parser.add_argument(
        "--backend", "-b",
        type=str,
        choices=["triton", "cuda", "tilelang"],
        default="triton",
        help="Target backend (default: triton)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp32", "fp16", "bf16"],
        default=None,
        help="Precision for evaluation (auto-detected from profile data; override with fp32/fp16/bf16)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing completed results",
    )
    
    # LLM options
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("LLM_MODEL", "gpt-4"),
        help="LLM model name (default: from LLM_MODEL env or gpt-4)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=20,
        help="Maximum attempts (default: 20)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="LLM sampling temperature (default: 1.0)",
    )
    
    # RAG options
    parser.add_argument(
        "--no-rag",
        action="store_true",
        help="Disable RAG retrieval",
    )
    parser.add_argument(
        "--skill",
        action="store_true",
        help="Enable family-scoped skill memory (both prompt use and post-run skill updates)",
    )
    parser.add_argument(
        "--prompt-option",
        choices=["zero_shot", "one_shot", "few_shot"],
        default="one_shot",
        help="Prompt option (default: one_shot)",
    )

    # Evaluation options
    parser.add_argument("--num-correct-trials", type=int, default=5, help="Correctness trials (default: 5)")
    parser.add_argument("--num-perf-trials", type=int, default=100, help="Perf trials (default: 100)")
    parser.add_argument("--no-performance", action="store_true", help="Disable performance measurement")
    parser.add_argument("--target-speedup", type=float, default=None, help="Stop when speedup >= target")
    parser.add_argument(
        "--stop-on-first-success",
        action="store_true",
        help="Stop after first correct kernel",
    )
    parser.add_argument(
        "--no-isolated-eval",
        action="store_true",
        help="Disable subprocess isolation for eval",
    )
    parser.add_argument("--eval-timeout", type=float, default=240.0, help="Timeout (seconds) for each isolated eval")
    parser.add_argument(
        "--runtime-safety-gate",
        action="store_true",
        help=(
            "After isolated eval passes, re-run the kernel under CUDA_LAUNCH_BLOCKING=1 "
            "+ allocator jitter to catch tail-block OOB reads that slip through isolated eval. "
            "Requires input_tensors.pt / module_state.pt when available; falls back to random inputs."
        ),
    )
    parser.add_argument(
        "--runtime-safety-trials",
        type=int,
        default=3,
        help="Number of safety probe trials per candidate (default: 3)",
    )
    parser.add_argument(
        "--runtime-safety-timeout",
        type=float,
        default=120.0,
        help="Timeout (seconds) per safety probe trial (default: 120)",
    )

    parser.add_argument(
        "--no-real-input-validation",
        action="store_true",
        help=(
            "Disable real-input validation (non-contiguous + captured inputs). "
            "By default, every kernel that passes KernelBench random-input correctness "
            "is re-tested with captured real inputs in both contiguous and non-contiguous layouts."
        ),
    )
    parser.add_argument(
        "--real-input-rel-tol",
        type=float,
        default=0.05,
        help="Relative error tolerance for real-input validation (default: 0.05)",
    )

    # Autotune / playbook / restart options
    parser.add_argument(
        "--prompt-autotune",
        action="store_true",
        help="PAT mode: instruct LLM to generate @triton.autotune directly",
    )
    parser.add_argument(
        "--warm-cache",
        action="store_true",
        help="Use warm-cache timing (skip L2 flush) so speedup reflects real inference conditions",
    )
    parser.add_argument("--no-playbook", action="store_true", help="Disable short prompt playbook")
    parser.add_argument("--no-restart", action="store_true", help="Disable restart-on-plateau")
    parser.add_argument("--restart-patience", type=int, default=3, help="Restart after N non-improving iterations")
    parser.add_argument("--restart-max-resets", type=int, default=3, help="Max restarts per problem")
    parser.add_argument(
        "--no-llm-restart-summary",
        action="store_true",
        help="Disable LLM-based restart summarization and use heuristic notes",
    )
    parser.add_argument(
        "--summary-model-name",
        default=None,
        help="LLM model for restart short-note summarization (default: same as --model)",
    )
    parser.add_argument("--experience-max-bullets", type=int, default=6, help="Max bullets in experience memory")
    parser.add_argument("--experience-max-chars", type=int, default=600, help="Max chars of experience memory")

    # Output options
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output",
    )
    
    args = parser.parse_args()
    
    # Import after parsing to avoid slow startup for --help
    from llm4llm.optimizer import KernelOptimizationAgent, get_gpu_spec
    from llm4llm.adapter import BenchmarkGenerator

    # Print header
    print("=" * 70)
    print("LLM4LLM Kernel Optimizer")
    print("=" * 70)
    
    # Show GPU info
    gpu_spec = get_gpu_spec()
    if gpu_spec:
        print(f"Hardware: {gpu_spec.name}")
    
    # Show config
    # Build run name (use --precision override or placeholder; final precision resolved per-task)
    autotune_mode = "pat" if args.prompt_autotune else None
    precision_label = args.precision or "auto"
    run_name = _build_run_name(
        model_name=args.model,
        backend=args.backend,
        precision=precision_label,
        temperature=args.temperature,
        autotune_mode=autotune_mode,
    )

    print(f"Backend: {args.backend}")
    print(f"Model: {args.model}")
    print(f"Precision: {precision_label}")
    print(f"RAG: {'enabled' if not args.no_rag else 'disabled'}")
    print(f"Skill: {'enabled' if args.skill else 'disabled'}")
    print(f"Max iterations: {args.max_iterations}")
    print(f"Temperature: {args.temperature}")
    print(f"Prompt option: {args.prompt_option}")
    print(f"Autotune: {'PAT' if args.prompt_autotune else 'disabled'}")
    print(f"Warm-cache timing: {'enabled' if args.warm_cache else 'disabled (cold-cache)'}")
    print(f"Playbook: {'enabled' if not args.no_playbook else 'disabled'}")
    print(f"Restart: {'enabled' if not args.no_restart else 'disabled'} (patience={args.restart_patience}, max_resets={args.restart_max_resets})")
    print(f"LLM restart summary: {'enabled' if not args.no_llm_restart_summary else 'disabled'}")
    print(f"Real-input validation: {'enabled' if not args.no_real_input_validation else 'disabled'} (tol={args.real_input_rel_tol})")
    print(f"Run name: {run_name}")
    print("=" * 70)

    # generation_config will be written after we know the summary_dir
    _pending_config = {
        "backend": args.backend,
        "model_name": args.model,
        "temperature": args.temperature,
        "max_iterations": args.max_iterations,
        "use_rag": not args.no_rag,
        "use_skill": args.skill,
        "prompt_option": args.prompt_option,
        "num_correct_trials": args.num_correct_trials,
        "num_perf_trials": args.num_perf_trials,
        "measure_performance": not args.no_performance,
        "target_speedup": args.target_speedup,
        "stop_on_first_success": args.stop_on_first_success,
        "use_isolated_eval": not args.no_isolated_eval,
        "eval_timeout": args.eval_timeout,
        "runtime_safety_gate": args.runtime_safety_gate,
        "runtime_safety_trials": args.runtime_safety_trials,
        "runtime_safety_timeout": args.runtime_safety_timeout,
        "real_input_validation": not args.no_real_input_validation,
        "real_input_rel_tol": args.real_input_rel_tol,
        "prompt_autotune": args.prompt_autotune,
        "warm_cache": args.warm_cache,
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

    # Determine task directories to translate
    task_dirs = []
    
    if args.task_dir:
        task_dir = Path(args.task_dir)
        if not task_dir.exists():
            print(f"Error: Task directory not found: {args.task_dir}")
            sys.exit(1)
        task_dirs.append(task_dir)
    
    elif args.workspace:
        workspace = Path(args.workspace)
        if not workspace.exists():
            print(f"Error: Workspace not found: {args.workspace}")
            sys.exit(1)
        
        if args.all:
            # Find all task directories
            for module_dir in workspace.iterdir():
                if not module_dir.is_dir():
                    continue
                if module_dir.name in ["profile_data.json", "__pycache__"]:
                    continue
                
                for variant_dir in module_dir.iterdir():
                    if not variant_dir.is_dir():
                        continue
                    if (variant_dir / "meta_data.json").exists():
                        task_dirs.append(variant_dir)
            
            if not task_dirs:
                print(f"Error: No task directories found in {args.workspace}")
                sys.exit(1)
            
            print(f"Found {len(task_dirs)} tasks to translate")
        else:
            print("Error: --workspace requires --all flag")
            sys.exit(1)
    
    # Validate task directories
    for task_dir in task_dirs:
        required_files = ["extract_source.py", "meta_data.json"]
        missing = [f for f in required_files if not (task_dir / f).exists()]
        if missing:
            print(f"Warning: Skipping {task_dir.name} - missing: {missing}")
            task_dirs.remove(task_dir)
    
    if not task_dirs:
        print("Error: No valid task directories to translate")
        sys.exit(1)

    # Initialize optimizer (precision resolved per-task below)
    _agent_cache: dict[str, KernelOptimizationAgent] = {}

    def _get_agent(precision: str) -> KernelOptimizationAgent:
        if precision not in _agent_cache:
            _agent_cache[precision] = KernelOptimizationAgent(
                model_name=args.model,
                backend=args.backend,
                precision=precision,
                max_iterations=args.max_iterations,
                temperature=args.temperature,
                use_rag=not args.no_rag,
                use_family_skills=args.skill,
                prompt_option=args.prompt_option,
                num_correct_trials=args.num_correct_trials,
                num_perf_trials=args.num_perf_trials,
                measure_performance=not args.no_performance,
                target_speedup=args.target_speedup,
                stop_on_first_success=args.stop_on_first_success,
                verbose=args.verbose,
                use_isolated_eval=not args.no_isolated_eval,
                eval_timeout=args.eval_timeout,
                runtime_safety_gate=args.runtime_safety_gate,
                runtime_safety_trials=args.runtime_safety_trials,
                runtime_safety_timeout=args.runtime_safety_timeout,
                real_input_validation=not args.no_real_input_validation,
                real_input_rel_tol=args.real_input_rel_tol,
                prompt_autotune=args.prompt_autotune,
                warm_cache=args.warm_cache,
                include_case_study_playbook=not args.no_playbook,
                restart_on_plateau=not args.no_restart,
                restart_patience=args.restart_patience,
                restart_max_resets=args.restart_max_resets,
                use_llm_restart_summary=not args.no_llm_restart_summary,
                summary_model_name=args.summary_model_name,
                experience_max_bullets=args.experience_max_bullets,
                experience_max_chars=args.experience_max_chars,
            )
        return _agent_cache[precision]
    
    # Initialize benchmark generator
    benchmark_gen = BenchmarkGenerator()
    
    # Optimize each task
    results = []

    for i, task_dir in enumerate(task_dirs, 1):
        module_name = task_dir.parent.name
        variant = task_dir.name
        task_name = f"{module_name}/{variant}"

        # Resolve precision: CLI override > auto-detected from profile
        task_precision = args.precision or _detect_precision(task_dir)
        agent = _get_agent(task_precision)

        out_dir = task_dir / "optimizer_output" / run_name
        result_path = out_dir / "result.json"

        print(f"\n[{i}/{len(task_dirs)}] Optimizing: {task_name} (precision: {task_precision})")
        print("-" * 50)

        # Skip if already done and --overwrite not set
        if result_path.exists() and not args.overwrite:
            try:
                existing = json.loads(result_path.read_text())
            except Exception:
                existing = None
            if (existing or {}).get("status") == "done":
                print(f"  Skipping (already done). Use --overwrite to re-run.")
                results.append(existing)
                continue

        if args.overwrite and out_dir.exists():
            print(f"  Clearing previous run directory: {out_dir}")
            shutil.rmtree(out_dir)

        out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(out_dir / "generation_config.json", _pending_config)

        # Write initial result.json so progress is visible immediately
        _write_json(result_path, {
            "status": "running",
            "task_name": task_name,
            "module_name": module_name,
            "backend": args.backend,
            "precision": task_precision,
            "success": False,
            "compiled": None,
            "iterations": 0,
            "kernel_time_ms": None,
            "baseline_time_ms": None,
            "speedup": None,
            "error": None,
            "num_candidates": 0,
            "best_kernel_path": None,
            "elapsed_s": 0.0,
            "history": {"per_iteration": []},
        })

        best_kernel_path = out_dir / "best_kernel.py"
        saved_candidates_count = 0
        last_best_code: str | None = None
        start = time.time()

        def _on_progress(state: dict[str, Any]) -> None:
            nonlocal saved_candidates_count, last_best_code
            candidates = list(state.get("candidates") or [])
            if len(candidates) > saved_candidates_count:
                _save_candidates(
                    candidates,
                    out_dir,
                    out_dir,
                    task_name,
                    saved_candidates_count,
                    runtime_safety_gate=args.runtime_safety_gate,
                    real_input_validation=not args.no_real_input_validation,
                )
                saved_candidates_count = len(candidates)
            best_code = state.get("best_kernel_code") or ""
            if best_code and best_code != last_best_code:
                best_kernel_path.write_text(best_code)
                last_best_code = best_code
            kernel_time_ms = state.get("best_kernel_time_ms") or state.get("kernel_time_ms")
            baseline_ms = state.get("baseline_time_ms")
            speedup = (
                (baseline_ms / kernel_time_ms)
                if (baseline_ms and kernel_time_ms and kernel_time_ms > 0)
                else state.get("best_speedup") or state.get("speedup")
            )
            any_correct = any(bool(c.get("correctness")) for c in candidates)
            _write_json(result_path, {
                "status": "running",
                "task_name": task_name,
                "module_name": module_name,
                "backend": args.backend,
                "success": any_correct,
                "compiled": bool(state.get("compiled")) if "compiled" in state else None,
                "iterations": int(state.get("iterations") or 0),
                "kernel_time_ms": kernel_time_ms,
                "baseline_time_ms": baseline_ms,
                "speedup": speedup,
                "error": None if any_correct else state.get("error_details"),
                "num_candidates": len(candidates),
                "best_kernel_path": best_kernel_path.name if last_best_code else None,
                "elapsed_s": time.time() - start,
                "history": _build_history(candidates),
            })

        try:
            # Step 1: Generate KernelBench-format benchmark_case.py (Adapter's job)
            benchmark_path = task_dir / "adapter_output" / "benchmark_case.py"
            if not benchmark_path.exists():
                if (task_dir / "benchmark_case.py").exists():
                    benchmark_path = task_dir / "benchmark_case.py"
                else:
                    print("[Adapter] Generating benchmark_case.py...")
                    try:
                        benchmark_gen.generate(task_dir)
                    except Exception as e:
                        _write_json(result_path, {
                            "status": "done", "task_name": task_name, "module_name": module_name,
                            "backend": args.backend, "success": False, "error": f"Adapter failed: {e}",
                            "elapsed_s": time.time() - start, "history": {"per_iteration": []},
                        })
                        results.append({"task_name": task_name, "module_name": module_name, "success": False, "error": f"Adapter failed: {e}"})
                        continue

            # Step 2: Run optimization
            result = agent.optimize_task(
                task_dir=task_dir,
                output_name=args.output,
                save_output=False,  # We manage output ourselves
                on_progress=_on_progress,
            )

        except Exception as e:
            print(f"✗ Exception: {e}")
            result = {"success": False, "error": str(e), "iterations": 0, "candidates": []}

        elapsed_s = time.time() - start
        candidates = list(result.get("candidates") or [])
        best_code = result.get("kernel_code") or ""
        if best_code:
            best_kernel_path.write_text(best_code)

        # Save any remaining candidates
        if len(candidates) > saved_candidates_count:
            _save_candidates(
                candidates,
                out_dir,
                out_dir,
                task_name,
                saved_candidates_count,
                runtime_safety_gate=args.runtime_safety_gate,
                real_input_validation=not args.no_real_input_validation,
            )

        recovered = None
        if (not result.get("success")) or not candidates or not best_code:
            recovered = _recover_result_from_disk(
                out_dir=out_dir,
                runtime_safety_gate=args.runtime_safety_gate,
                real_input_validation=not args.no_real_input_validation,
            )
            if recovered and recovered.get("success"):
                print("  Recovering best persisted candidate from disk after interrupted finalization")
                merged = dict(result)
                merged.update(recovered)
                result = merged
                candidates = list(result.get("candidates") or [])
                best_code = result.get("kernel_code") or best_code
                if best_code:
                    best_kernel_path.write_text(best_code)

        # Write final result.json
        kernel_time_ms = result.get("kernel_time_ms")
        baseline_ms = result.get("baseline_time_ms")
        speedup = result.get("speedup")
        inductor_baseline_ms = result.get("inductor_baseline_ms")
        inductor_speedup = result.get("inductor_speedup")
        _write_json(result_path, {
            "status": "done",
            "task_name": task_name,
            "module_name": module_name,
            "backend": args.backend,
            "success": bool(result.get("success")),
            "compiled": bool(result.get("compiled")) if "compiled" in result else None,
            "iterations": int(result.get("iterations") or 0),
            "kernel_time_ms": kernel_time_ms,
            "baseline_time_ms": baseline_ms,
            "speedup": speedup,
            "inductor_baseline_ms": inductor_baseline_ms,
            "inductor_speedup": inductor_speedup,
            "error": result.get("error"),
            "num_candidates": len(candidates),
            "best_kernel_path": best_kernel_path.name if best_code else None,
            "elapsed_s": elapsed_s,
            "history": _build_history(candidates),
        })

        result["task_name"] = task_name
        result["module_name"] = module_name
        results.append(result)

        if result.get("success"):
            print(f"✓ Optimization successful!")
            print(f"  Iterations: {result.get('iterations', 1)}")
            if speedup:
                inductor_speedup = result.get("inductor_speedup")
                if inductor_speedup is not None:
                    print(f"  Speedup: {speedup:.2f}x vs eager   {inductor_speedup:.2f}x vs inductor")
                else:
                    print(f"  Speedup: {speedup:.2f}x")
            print(f"  Best kernel: {best_kernel_path}")
            # Generate multi-shape benchmark
            try:
                bpath = benchmark_gen.generate_multi_shape(task_dir, output_name="benchmark_multi_shape.py")
                print(f"  Multi-shape benchmark: {bpath}")
            except Exception as e:
                if args.verbose:
                    print(f"  Warning: Benchmark generation failed: {e}")
        else:
            print(f"✗ Optimization failed")
            if result.get("error"):
                err = result["error"]
                print(f"  Error: {err[:100]}{'...' if len(err) > 100 else ''}")
            print(f"  Iterations: {result.get('iterations', 1)}")
    
    # Print summary
    print("\n" + "=" * 70)
    print("Optimization Summary")
    print("=" * 70)

    success_count = sum(1 for r in results if r.get("success"))
    print(f"Total: {len(results)}")
    print(f"Success: {success_count} ({success_count/len(results)*100:.1f}%)" if results else "Success: 0")
    print(f"Failed: {len(results) - success_count}")

    speedups = [r["speedup"] for r in results if r.get("success") and r.get("speedup")]
    if speedups:
        print(f"Best speedup vs eager: {max(speedups):.2f}x")
    inductor_speedups = [r["inductor_speedup"] for r in results if r.get("success") and r.get("inductor_speedup")]
    if inductor_speedups:
        print(f"Best speedup vs inductor: {max(inductor_speedups):.2f}x")

    # Write summary.json into each task's optimizer_output
    for _task_dir, _result in zip(task_dirs[:len(results)], results):
        _out_dir = _task_dir / "optimizer_output" / run_name
        _out_dir.mkdir(parents=True, exist_ok=True)
        _write_json(_out_dir / "summary.json", {
            "timestamp": datetime.now().isoformat(),
            "task_name": _result.get("task_name"),
            "module_name": _result.get("module_name"),
            "backend": args.backend,
            "success": _result.get("success"),
            "iterations": _result.get("iterations"),
            "speedup": _result.get("speedup"),
            "kernel_time_ms": _result.get("kernel_time_ms"),
            "inductor_baseline_ms": _result.get("inductor_baseline_ms"),
            "inductor_speedup": _result.get("inductor_speedup"),
            "error": _result.get("error"),
        })

    print("=" * 70)
    print("Done!")

    sys.exit(0 if success_count == len(results) else 1)


if __name__ == "__main__":
    main()
