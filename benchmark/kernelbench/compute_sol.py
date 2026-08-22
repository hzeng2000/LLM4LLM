#!/usr/bin/env python3
"""Batch SOL Computation for KernelBench.

Computes theoretical Speed-of-Light (SOL) for all kernels in a KernelBench level.

Usage:
    python compute_sol.py --level 2
    python compute_sol.py --level 1 --precision fp16 --output sol_level1_fp16.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

# Import local modules
from _common import ensure_kernelbench_importable, list_level_problems, repo_root
from kernel_analyzer import KernelAnalysis, analyze_problem
from sol_benchmark import CalibratedGPUSpec, run_calibration


def compute_level_sol(
    kernelbench_root: Path,
    level: int,
    precision: str = "fp32",
    calibrated_spec: CalibratedGPUSpec | None = None,
    device: str = "cuda",
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Compute SOL for all problems in a KernelBench level.
    
    Args:
        kernelbench_root: Path to KernelBench repo
        level: Level number (1, 2, or 3)
        precision: Precision string (fp32, fp16, bf16)
        calibrated_spec: GPU calibration spec (runs calibration if None)
        device: Device to run on
        verbose: Print progress
        
    Returns:
        List of SOL results for each problem
    """
    # Map precision to dtype
    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    dtype = dtype_map.get(precision, torch.float32)
    
    # Get problems
    problems = list_level_problems(kernelbench_root, level)
    
    if verbose:
        print(f"Computing SOL for {len(problems)} problems in level {level}")
        print(f"Precision: {precision}")
        if calibrated_spec:
            print(f"Using calibration for: {calibrated_spec.gpu_name}")
        print()
    
    results = []
    success_count = 0
    
    for idx, (problem_id, problem_path) in enumerate(problems, 1):
        problem_name = problem_path.stem
        
        if verbose:
            print(f"[{idx}/{len(problems)}] Analyzing: {problem_name}...", end=" ", flush=True)
        
        try:
            analysis = analyze_problem(
                problem_path,
                device=device,
                dtype=dtype,
                calibrated_spec=calibrated_spec,
            )
            
            result = analysis.to_dict()
            results.append(result)
            success_count += 1
            
            if verbose:
                if analysis.sol_time_ms is not None:
                    print(f"SOL={analysis.sol_time_ms:.4f}ms, {analysis.bound}")
                else:
                    print(f"FLOPs={analysis.total_flops:,}, {analysis.bound}")
                    
        except Exception as e:
            if verbose:
                print(f"ERROR: {e}")
            
            results.append({
                "problem_id": problem_id,
                "problem_name": problem_name,
                "problem_path": str(problem_path),
                "error": str(e),
            })
    
    if verbose:
        print()
        print(f"Completed: {success_count}/{len(problems)} problems analyzed successfully")
    
    return results


def load_baseline_times(kernelbench_root: Path, level: int) -> dict[str, float]:
    """Load baseline timing data for a level.
    
    Returns:
        Dict mapping problem filename to mean time in ms
    """
    # Try to find baseline file
    baseline_paths = [
        kernelbench_root / "results" / "timing" / "A100-SXM4-80GB" / "baseline_time_torch.json",
        kernelbench_root / "results" / "baseline_time_torch.json",
    ]
    
    for path in baseline_paths:
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            
            level_key = f"level{level}"
            if level_key in data:
                return {name: timing["mean"] for name, timing in data[level_key].items()}
    
    return {}


def print_comparison_table(
    results: list[dict[str, Any]],
    baseline_times: dict[str, float],
) -> None:
    """Print a comparison table showing baseline, SOL, and efficiency."""
    print()
    print("=" * 160)
    print(f"{'Problem':<80} | {'Baseline':>9} | {'SOL(Fair)':>9} | {'Eff(Fair)':>9} | {'SOL(Opt)':>9} | {'Eff(Opt)':>9}")
    print("=" * 160)
    
    for r in results:
        if "error" in r:
            continue
        
        problem_name = r.get("problem_name", "")
        sol_fair = r.get("sol_time_ms")
        sol_optim = r.get("sol_time_ms_tf32") # Assuming this is the "Optim" SOL
        
        # Find baseline - try different filename patterns
        baseline = None
        for key in [f"{problem_name}.py", problem_name]:
            if key in baseline_times:
                baseline = baseline_times[key]
                break
        
        # Format baseline
        base_str = f"{baseline:>8.2f}ms" if baseline else "       N/A"
        
        # Format Fair SOL
        if sol_fair:
            eff_fair_val = (sol_fair / baseline * 100) if baseline else 0
            sol_fair_str = f"{sol_fair:>8.2f}ms"
            eff_fair_str = f"{eff_fair_val:>8.1f}%" if baseline else "      N/A"
        else:
            sol_fair_str = "      N/A"
            eff_fair_str = "      N/A"
            
        # Format Optim SOL
        if sol_optim:
            eff_optim_val = (sol_optim / baseline * 100) if baseline else 0
            sol_optim_str = f"{sol_optim:>8.2f}ms"
            eff_optim_str = f"{eff_optim_val:>8.1f}%" if baseline else "      N/A"
        else:
            sol_optim_str = "        -"
            eff_optim_str = "        -"
            
        print(f"{problem_name:<80} | {base_str} | {sol_fair_str} | {eff_fair_str} | {sol_optim_str} | {eff_optim_str}")

    print("=" * 160)
    print("Legend:")
    print("  Baseline   = PyTorch reference implementation time (from KernelBench)")
    print("  SOL(Fair)  = Theoretical FP32 SOL (comparable precision to Baseline)")
    print("  Eff(Fair)  = SOL(Fair) / Baseline (higher = closer to optimal)")
    print("  SOL(Opt)   = Theoretical TF32 SOL (potential with Tensor Cores)")
    print("  Eff(Opt)   = SOL(Opt) / Baseline")
    print("=" * 160)
    print()


def generate_sol_report(
    results: list[dict[str, Any]],
    level: int,
    precision: str,
    calibrated_spec: CalibratedGPUSpec | None,
    baseline_times: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Generate a summary report from SOL results."""
    successful = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]
    
    # Statistics
    sol_times = [r.get("sol_time_ms") for r in successful if r.get("sol_time_ms") is not None]
    flops_list = [r.get("total_flops", 0) for r in successful]
    memory_list = [r.get("total_memory_bytes", 0) for r in successful]
    
    compute_bound = sum(1 for r in successful if r.get("bound") == "compute")
    memory_bound = sum(1 for r in successful if r.get("bound") == "memory")
    
    # Add baseline comparison to each result
    if baseline_times:
        for r in results:
            if "error" in r:
                continue
            problem_name = r.get("problem_name", "")
            for key in [f"{problem_name}.py", problem_name]:
                if key in baseline_times:
                    r["baseline_time_ms"] = baseline_times[key]
                    sol_time = r.get("sol_time_ms")
                    if sol_time:
                        r["efficiency_pct"] = round((sol_time / baseline_times[key]) * 100, 2)
                        r["headroom_pct"] = round(100 - r["efficiency_pct"], 2)
                    break
    
    report = {
        "level": level,
        "precision": precision,
        "total_problems": len(results),
        "analyzed": len(successful),
        "failed": len(failed),
        "compute_bound_count": compute_bound,
        "memory_bound_count": memory_bound,
        "calibration": calibrated_spec.to_dict() if calibrated_spec else None,
        "statistics": {
            "sol_time_ms": {
                "min": min(sol_times) if sol_times else None,
                "max": max(sol_times) if sol_times else None,
                "mean": sum(sol_times) / len(sol_times) if sol_times else None,
            },
            "total_flops": {
                "min": min(flops_list) if flops_list else None,
                "max": max(flops_list) if flops_list else None,
            },
            "total_memory_bytes": {
                "min": min(memory_list) if memory_list else None,
                "max": max(memory_list) if memory_list else None,
            },
        },
        "problems": results,
    }
    
    return report


def main():
    parser = argparse.ArgumentParser(description="Batch SOL Computation for KernelBench")
    
    parser.add_argument(
        "--level",
        type=int,
        required=True,
        choices=[1, 2, 3],
        help="KernelBench level (1, 2, or 3)",
    )
    parser.add_argument(
        "--precision",
        default="fp32",
        choices=["fp32", "fp16", "bf16"],
        help="Precision to use (default: fp32)",
    )
    parser.add_argument(
        "--kernelbench-root",
        default=None,
        help="KernelBench repo root (default: third_party/KernelBench)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: sol_report_levelN_precision.json)",
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Skip GPU calibration (SOL times will be None)",
    )
    parser.add_argument(
        "--force-calibrate",
        action="store_true",
        help="Force re-run GPU calibration even if cached",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device index",
    )
    parser.add_argument(
        "--subset",
        nargs=2,
        type=int,
        default=None,
        metavar=("START", "END"),
        help="Only process problems in [START, END] range (inclusive)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )
    
    args = parser.parse_args()
    
    # Setup paths
    if args.kernelbench_root:
        kernelbench_root = Path(args.kernelbench_root).resolve()
    else:
        kernelbench_root = repo_root() / "third_party" / "KernelBench"
    
    ensure_kernelbench_importable(kernelbench_root)
    
    # Get or run calibration
    calibrated_spec = None
    if not args.no_calibration:
        if not args.force_calibrate:
            calibrated_spec = CalibratedGPUSpec.load_for_current_gpu(args.device)
        
        if calibrated_spec is None:
            if not args.quiet:
                print("Running GPU calibration...")
            calibrated_spec = run_calibration(device=args.device, verbose=not args.quiet)
            calibrated_spec.save()
            if not args.quiet:
                print()
    
    # Compute SOL
    results = compute_level_sol(
        kernelbench_root=kernelbench_root,
        level=args.level,
        precision=args.precision,
        calibrated_spec=calibrated_spec,
        device=f"cuda:{args.device}",
        verbose=not args.quiet,
    )
    
    # Filter by subset if specified
    if args.subset:
        start_id, end_id = args.subset
        results = [r for r in results if start_id <= r.get("problem_id", 0) <= end_id]
    
    # Load baseline times for comparison
    baseline_times = load_baseline_times(kernelbench_root, args.level)
    if baseline_times and not args.quiet:
        print(f"Loaded baseline times for {len(baseline_times)} problems")
    
    # Print comparison table
    if not args.quiet and baseline_times:
        print_comparison_table(results, baseline_times)
    
    # Generate report
    report = generate_sol_report(results, args.level, args.precision, calibrated_spec, baseline_times)
    
    # Output
    if args.output:
        output_path = args.output
    else:
        output_path = Path(f"sol_report_level{args.level}_{args.precision}.json")
    
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    
    if not args.quiet:
        print(f"\nReport saved to: {output_path}")
        print(f"Statistics:")
        stats = report["statistics"]
        if stats["sol_time_ms"]["mean"]:
            print(f"  SOL time range: {stats['sol_time_ms']['min']:.4f} - {stats['sol_time_ms']['max']:.4f} ms")
            print(f"  SOL time mean: {stats['sol_time_ms']['mean']:.4f} ms")
        print(f"  Compute-bound: {report['compute_bound_count']}")
        print(f"  Memory-bound: {report['memory_bound_count']}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
