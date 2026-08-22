#!/usr/bin/env python3
"""Analyze extracted modules for theoretical performance.

Usage:
    python run_analyze.py workspace/qwen2.5_omni_3B/Qwen2MLP/0
    python run_analyze.py workspace/qwen2.5_omni_3B --all
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Analyze extracted modules for theoretical performance",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "path",
        type=str,
        help="Path to task directory or model workspace",
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Analyze all modules in the workspace",
    )
    parser.add_argument(
        "--update", "-u",
        action="store_true",
        help="Update metadata files with analysis results",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON",
    )
    
    args = parser.parse_args()
    
    # Import analysis modules
    try:
        from llm4llm.extractor.shape_analyzer import ShapeAnalyzer, analyze_task_dir as analyze_shape
        from llm4llm.optimizer.perf_analyzer import (
            KernelPerfAnalyzer, 
            analyze_task_dir as analyze_perf,
            update_metadata_with_perf_analysis,
        )
        from llm4llm.extractor.shape_analyzer import update_metadata_with_shape_analysis
        from llm4llm.optimizer.hardware_specs import get_gpu_spec, print_gpu_spec
    except ImportError as e:
        print(f"Error: Failed to import analysis modules: {e}")
        sys.exit(1)
    
    path = Path(args.path)
    
    if not path.exists():
        print(f"Error: Path not found: {path}")
        sys.exit(1)
    
    # Get GPU spec
    gpu_spec = get_gpu_spec()
    
    if not args.json:
        print("=" * 80)
        print("LLM4LLM Theoretical Performance Analyzer")
        print("=" * 80)
        
        if gpu_spec:
            print(f"\nHardware: {gpu_spec.name}")
            print(f"  Peak Compute: {gpu_spec.tensor_bf16_tflops} TFLOPS (BF16 Tensor)")
            print(f"  Memory BW: {gpu_spec.memory_bandwidth_gbps} GB/s")
            print(f"  L2 Cache: {gpu_spec.l2_cache_mb} MB")
        else:
            print("\nWarning: GPU not recognized, using generic analysis")
    
    results = []
    
    if args.all or path.is_dir() and not (path / "meta_data.json").exists():
        # Analyze all modules in workspace
        if not args.json:
            print(f"\nAnalyzing workspace: {path}")
            print("-" * 80)
            print(f"{'Module':<25} {'Bound':<10} {'Theoretical':>12} {'Achieved':>12} {'Efficiency':>10} {'Headroom':>10}")
            print("-" * 80)
        
        for module_dir in sorted(path.iterdir()):
            if not module_dir.is_dir():
                continue
            if module_dir.name in ["profile_data.json", "__pycache__"]:
                continue
            
            for variant_dir in sorted(module_dir.iterdir()):
                if not variant_dir.is_dir():
                    continue
                
                result = analyze_single_module(
                    variant_dir, 
                    gpu_spec, 
                    args.update,
                    args.json,
                )
                if result:
                    results.append(result)
                    if not args.json:
                        print_result_line(result)
        
        if not args.json:
            print("-" * 80)
    else:
        # Analyze single module
        result = analyze_single_module(path, gpu_spec, args.update, args.json)
        if result:
            results.append(result)
            if not args.json:
                print_detailed_result(result)
    
    if args.json:
        print(json.dumps(results, indent=2))
    elif args.update:
        print("\nMetadata files updated with shape_analysis and theoretical_perf fields.")


def analyze_single_module(task_dir: Path, gpu_spec, update: bool, json_output: bool):
    """Analyze a single extracted module."""
    from llm4llm.extractor.shape_analyzer import analyze_task_dir as analyze_shape
    from llm4llm.optimizer.perf_analyzer import analyze_task_dir as analyze_perf
    from llm4llm.extractor.shape_analyzer import update_metadata_with_shape_analysis
    from llm4llm.optimizer.perf_analyzer import update_metadata_with_perf_analysis
    
    meta_path = task_dir / "meta_data.json"
    if not meta_path.exists():
        return None
    
    try:
        # Load metadata
        with open(meta_path, "r") as f:
            metadata = json.load(f)
        
        module_name = metadata.get("module_name", task_dir.parent.name)
        
        # Shape analysis
        shape_analysis = analyze_shape(task_dir)
        
        # Performance analysis
        perf_analysis = analyze_perf(task_dir)
        
        # Update metadata if requested
        if update:
            update_metadata_with_shape_analysis(task_dir, shape_analysis)
            update_metadata_with_perf_analysis(task_dir)
        
        result = {
            "module": module_name,
            "path": str(task_dir),
        }
        
        if shape_analysis:
            result["shape"] = {
                "static_dims": shape_analysis.static_dims,
                "dynamic_dims": {k: v.observed_values for k, v in shape_analysis.dynamic_dims.items()},
                "benchmark_configs": [c.get("name", "?") for c in shape_analysis.benchmark_configs],
            }
        
        if perf_analysis:
            result["perf"] = {
                "bound": perf_analysis.roofline_bound,
                "theoretical_us": round(perf_analysis.theoretical_time_us, 2),
                "achieved_us": round(perf_analysis.achieved_time_us, 2) if perf_analysis.achieved_time_us else None,
                "efficiency": round(perf_analysis.efficiency, 4) if perf_analysis.efficiency else None,
                "headroom_pct": round(perf_analysis.optimization_headroom(), 2) if perf_analysis.efficiency else None,
                "total_flops": perf_analysis.total_flops,
                "memory_bytes": perf_analysis.total_memory_bytes,
                "arithmetic_intensity": round(perf_analysis.arithmetic_intensity, 2),
            }
        
        return result
        
    except Exception as e:
        if not json_output:
            print(f"  Warning: Analysis failed for {task_dir}: {e}")
        return None


def print_result_line(result):
    """Print a single result line for table output."""
    module = result.get("module", "?")
    perf = result.get("perf", {})
    
    bound = perf.get("bound", "?")
    theoretical = perf.get("theoretical_us")
    achieved = perf.get("achieved_us")
    efficiency = perf.get("efficiency")
    headroom = perf.get("headroom_pct")
    
    theoretical_str = f"{theoretical:.2f} µs" if theoretical else "N/A"
    achieved_str = f"{achieved:.2f} µs" if achieved else "N/A"
    efficiency_str = f"{efficiency:.1%}" if efficiency else "N/A"
    headroom_str = f"{headroom:.1f}%" if headroom else "N/A"
    
    print(f"{module:<25} {bound:<10} {theoretical_str:>12} {achieved_str:>12} {efficiency_str:>10} {headroom_str:>10}")


def print_detailed_result(result):
    """Print detailed analysis for a single module."""
    module = result.get("module", "?")
    path = result.get("path", "?")
    
    print(f"\nModule: {module}")
    print(f"Path: {path}")
    
    # Shape analysis
    shape = result.get("shape", {})
    if shape:
        print("\nShape Analysis:")
        print(f"  Static dims: {shape.get('static_dims', {})}")
        print(f"  Dynamic dims: {shape.get('dynamic_dims', {})}")
        print(f"  Benchmark configs: {', '.join(shape.get('benchmark_configs', []))}")
    
    # Performance analysis
    perf = result.get("perf", {})
    if perf:
        print("\nTheoretical Performance:")
        print(f"  Roofline bound: {perf.get('bound', '?')}")
        print(f"  Arithmetic intensity: {perf.get('arithmetic_intensity', 0):.2f} FLOP/byte")
        print(f"  Total FLOPs: {perf.get('total_flops', 0):,}")
        print(f"  Memory traffic: {perf.get('memory_bytes', 0) / 1e6:.2f} MB")
        print(f"  Theoretical time: {perf.get('theoretical_us', 0):.2f} µs")
        
        if perf.get("achieved_us"):
            print(f"\nActual Performance:")
            print(f"  Achieved time: {perf['achieved_us']:.2f} µs")
            print(f"  Efficiency: {perf.get('efficiency', 0):.1%}")
            print(f"  Optimization headroom: {perf.get('headroom_pct', 0):.1f}%")


if __name__ == "__main__":
    main()
