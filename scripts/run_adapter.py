#!/usr/bin/env python3
"""Generate KernelBench-compatible benchmark files (Adapter step).

Usage:
    python scripts/run_adapter.py workspace/Qwen3-4B-Instruct-2507/<module>/<variant>
    python scripts/run_adapter.py workspace/Qwen3-4B-Instruct-2507 --all
"""

import argparse
import sys
import os
import traceback
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(
        description="Generate KernelBench adapter files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "path",
        type=str,
        help="Path to task directory or workspace",
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Process all modules in the workspace",
    )
    parser.add_argument(
        "--analysis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run shape analysis (default: enabled)",
    )
    
    args = parser.parse_args()
    
    path = Path(args.path)
    if not path.exists():
        print(f"Error: Path not found: {path}")
        sys.exit(1)
    
    # Import BenchmarkGenerator
    try:
        from llm4llm.adapter.generator import BenchmarkGenerator
    except ImportError as e:
        print(f"Error: Failed to import BenchmarkGenerator: {e}")
        sys.exit(1)
        
    generator = BenchmarkGenerator()
    
    # Collect task directories
    task_dirs = []
    if args.all or (path.is_dir() and not (path / "meta_data.json").exists()):
        # Workspace or Module level
        for root, dirs, files in os.walk(path):
            if "meta_data.json" in files:
                task_dirs.append(Path(root))
    else:
        # Single task directory
        if (path / "meta_data.json").exists():
            task_dirs.append(path)
        else:
             print(f"Error: {path} is not a valid task directory (no meta_data.json)")
             sys.exit(1)
             
    if not task_dirs:
        print("No task directories found.")
        sys.exit(0)
        
    print(f"Found {len(task_dirs)} tasks to process.")
    
    success_count = 0
    for i, task_dir in enumerate(task_dirs, 1):
        module_name = task_dir.parent.name
        task_id = task_dir.name
        print(f"[{i}/{len(task_dirs)}] Processing {module_name}/{task_id}...")
        
        try:
            # Generate standard benchmark
            path1 = generator.generate(task_dir)
            
            # Generate multi-shape benchmark
            path2 = generator.generate_multi_shape(
                task_dir, 
                output_name="benchmark_runner.py",
                with_analysis=args.analysis
            )
            
            print(f"  ✓ Generated adapter files in {task_dir / 'adapter_output'}")
            success_count += 1
            
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            traceback.print_exc()
            
    print("-" * 50)
    print(f"Finished. Success: {success_count}/{len(task_dirs)}")

if __name__ == "__main__":
    main()
