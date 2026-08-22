#!/usr/bin/env python3
"""CLI: Extract hotspots from vLLM-served models.

Two things prevent standard forward-hook profiling in vLLM:
  1. CUDA graph replay bypasses Python hooks  →  enforce_eager=True
  2. vLLM 0.12+ runs EngineCore in a subprocess by default, so the model
     lives in a different process and hooks registered in the main process
     never fire  →  VLLM_ENABLE_V1_MULTIPROCESSING=0 (set automatically)

With both overrides the internal nn.Module is retrieved via the stable
llm.llm_engine.apply_model() API, which invokes a callable on the in-process
model and returns the result.

Usage:
    # Basic (single GPU):
    python scripts/run_extract_vllm.py \\
        --model /path/to/model \\
        --model-name model_name \\
        --out-dir ./workspace

    # With tensor parallelism:
    python scripts/run_extract_vllm.py \\
        --model /path/to/model \\
        --tensor-parallel-size 4 \\
        --out-dir ./workspace

Note on tensor parallelism:
    With TP > 1 the model is sharded across workers.  apply_model() still
    works (returns one result per rank) but hook-captured tensors will be
    partial shards.  Profile with TP=1 first for clean extraction; the
    per-layer kernel shapes are TP-agnostic for the MoE / MLP layers.
"""

# ── Force in-process EngineCore BEFORE any vLLM import ────────────────────────
# vLLM 0.12+ defaults VLLM_ENABLE_V1_MULTIPROCESSING=1, which spawns EngineCore
# in a separate process.  Hooks registered on the main-process model reference
# never fire because the model lives elsewhere.  Setting this to 0 keeps
# everything in one process so apply_model() returns a live model reference.
import os
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse
import atexit
import json
import sys
from pathlib import Path

import torch
from torch import nn


class _Tee:
    """Duplicate writes to two streams (stdout + log file)."""
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self._streams:
            s.flush()

    def fileno(self):
        return self._streams[0].fileno()

    def isatty(self):
        return False


def _get_vllm_model(llm) -> nn.Module | None:
    """Extract the nn.Module from a vLLM LLM instance.

    Strategy (in order):
    1. llm.llm_engine.apply_model(identity) — stable public API, works when
       VLLM_ENABLE_V1_MULTIPROCESSING=0 (in-process EngineCore).  Returns the
       unwrapped model via GPUModelRunner.get_model() which strips CUDAGraphWrapper.
    2. Direct attribute walk — fallback for older vLLM layouts.
    """
    # --- Approach 1: stable apply_model API ------------------------------------
    try:
        results = llm.llm_engine.apply_model(lambda m: m)
        # apply_model returns a list (one element per worker rank)
        if results:
            candidate = results[0]
            if isinstance(candidate, nn.Module):
                return candidate
    except Exception:
        pass

    # --- Approach 2: direct attribute walk (older vLLM / non-v1 engine) -------
    paths = [
        # vLLM 0.12 v1-engine, in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0)
        "llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner.model",
        # vLLM 0.4–0.11 classic engine
        "llm_engine.model_executor.driver_worker.model_runner.model",
        "llm_engine.model_executor.driver_worker.model_runner.model.model",
    ]

    for path in paths:
        obj = llm
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            if isinstance(obj, nn.Module):
                return obj
        except AttributeError:
            continue

    return None


def _inspect_vllm_structure(llm) -> None:
    """Print top-level attribute names to help debug unexpected vLLM layouts."""
    def _attrs(obj, max_depth=3, depth=0):
        prefix = "  " * depth
        for name in dir(obj):
            if name.startswith("__"):
                continue
            try:
                child = getattr(obj, name)
            except Exception:
                continue
            if isinstance(child, nn.Module):
                print(f"{prefix}.{name}: {type(child).__name__} (nn.Module)")
            elif depth < max_depth and not callable(child) and not isinstance(child, (int, float, str, bool)):
                print(f"{prefix}.{name}: {type(child).__name__}")
                _attrs(child, max_depth, depth + 1)

    print("  vLLM LLM attribute tree:")
    _attrs(llm, max_depth=4)


def main():
    parser = argparse.ArgumentParser(
        description="Extract hotspots from vLLM-served models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Model / vLLM engine args
    parser.add_argument(
        "--model", "-M",
        type=str,
        required=True,
        help="Path (or HuggingFace ID) to the model",
    )
    parser.add_argument(
        "--model-name", "-m",
        type=str,
        default=None,
        help="Short name used to organise output directories (default: basename of --model)",
    )
    parser.add_argument(
        "--tensor-parallel-size", "--tp",
        type=int,
        default=1,
        help="Tensor-parallel size for vLLM (default: 1).  NOTE: TP>1 prevents "
             "direct model access; prefer TP=1 for extraction.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help="Model dtype passed to vLLM (default: auto)",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="GPU memory fraction for vLLM KV cache (default: 0.90)",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Maximum sequence length (default: model's default)",
    )

    # Profiling prompts / sampling
    parser.add_argument(
        "--prompt",
        type=str,
        default="Hello, my name is",
        help="Prompt used for profiling (keep short to minimise decode overhead)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32,
        help="Maximum tokens to generate per profiling call (default: 32)",
    )

    # Output / extraction args (mirrors run_extract.py)
    parser.add_argument(
        "--out-dir", "-o",
        type=str,
        default="./workspace",
        help="Output directory for task artifacts (default: ./workspace)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Number of top hotspots to extract (default: 20)",
    )
    parser.add_argument(
        "--min-time",
        type=float,
        default=0.1,
        help="Minimum total time in ms to consider (default: 0.1)",
    )
    parser.add_argument(
        "--num-warmup",
        type=int,
        default=3,
        help="Number of warmup generate() calls (default: 3)",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=5,
        help="Number of profiling generate() calls (default: 5)",
    )
    parser.add_argument(
        "--module",
        type=str,
        default=None,
        help="If set, only extract this module type (e.g. Qwen3MoeMLP)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show verbose profiler debug output",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print vLLM internal attribute tree to help debug model access issues",
    )

    args = parser.parse_args()

    model_name = args.model_name or Path(args.model).name.replace("-", "_").replace(".", "_")

    # -------------------------------------------------------------------------
    # Set up log file
    # -------------------------------------------------------------------------
    log_dir = Path(args.out_dir) / model_name
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "extract_vllm.log"
    _log_file = open(log_path, "w", buffering=1, encoding="utf-8")
    _orig_stdout = sys.stdout
    _orig_stderr = sys.stderr
    sys.stdout = _Tee(_orig_stdout, _log_file)
    sys.stderr = _Tee(_orig_stderr, _log_file)

    def _cleanup_log():
        sys.stdout = _orig_stdout
        sys.stderr = _orig_stderr
        _log_file.close()

    atexit.register(_cleanup_log)

    print(f"Log file: {log_path}")
    print()

    # -------------------------------------------------------------------------
    # Import vLLM
    # -------------------------------------------------------------------------
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print("Error: vLLM not installed.  Install with:  pip install vllm")
        sys.exit(1)

    print("LLM4LLM vLLM Extractor")
    print("=" * 50)
    print(f"Model:              {args.model}")
    print(f"Model name:         {model_name}")
    print(f"Tensor parallel:    {args.tensor_parallel_size}")
    print(f"Output:             {args.out_dir}")
    print(f"enforce_eager:      True  (required for forward hook profiling)")
    print()

    if args.tensor_parallel_size > 1:
        print("WARNING: TP > 1 detected.  The internal model lives in worker "
              "sub-processes and may not be accessible from the main process. "
              "If extraction fails, re-run with --tensor-parallel-size 1.")
        print()

    # -------------------------------------------------------------------------
    # Create vLLM LLM with enforce_eager=True
    # -------------------------------------------------------------------------
    print("Loading vLLM model (this may take a while)...")

    llm_kwargs = dict(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        enforce_eager=True,   # CRITICAL: disables CUDA graphs so forward hooks fire
    )
    if args.max_model_len is not None:
        llm_kwargs["max_model_len"] = args.max_model_len

    try:
        llm = LLM(**llm_kwargs)
    except Exception as e:
        print(f"Error creating vLLM LLM: {e}")
        sys.exit(1)

    print("vLLM model loaded successfully.")
    print()

    # -------------------------------------------------------------------------
    # Extract internal nn.Module
    # -------------------------------------------------------------------------
    if args.inspect:
        _inspect_vllm_structure(llm)

    model = _get_vllm_model(llm)
    if model is None:
        print("Error: Could not locate internal nn.Module inside the vLLM LLM instance.")
        print("  Common causes:")
        print("  - VLLM_ENABLE_V1_MULTIPROCESSING was not overridden to 0 before import")
        print("    (this script sets os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'")
        print("     at the top — make sure nothing imports vllm before this script)")
        print("  - Tensor parallelism (TP > 1): model is sharded across sub-workers")
        print("  - vLLM version mismatch: apply_model() API not available")
        print()
        print("  Try running with --inspect to see the attribute tree.")
        sys.exit(1)

    print(f"Found internal model: {type(model).__name__}")
    print()

    # -------------------------------------------------------------------------
    # Setup sampling params and run_fn
    # -------------------------------------------------------------------------
    sampling_params = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=0.0,          # greedy — deterministic, avoids sampling overhead
    )
    prompts = [args.prompt]

    # run_fn drives inference; the `model` arg is ignored because we go through
    # the full vLLM pipeline (tokeniser → scheduler → forward → detokeniser).
    def run_fn(model_ignored):
        llm.generate(prompts, sampling_params)

    # -------------------------------------------------------------------------
    # Profile model
    # -------------------------------------------------------------------------
    from llm4llm.extractor import HotspotProfiler, FXTracer, TaskSerializer, DynamicExtractor

    print("Profiling vLLM model...")
    print(f"  Prompt: {args.prompt!r}")
    print(f"  Max tokens: {args.max_tokens}")
    print()

    profiler = HotspotProfiler(
        min_percentage=0.001,
        top_k=args.top_k,
        include_patterns=[args.module] if args.module else None,
        verbose=args.verbose,
    )

    hotspots = profiler.profile_model(
        model,
        input_fn=None,
        num_warmup=args.num_warmup,
        num_runs=args.num_runs,
        run_fn=run_fn,
    )

    profiler.print_hierarchical(hotspots, model, top_k=args.top_k)

    # Save profile JSON
    profile_json_path = Path(args.out_dir) / model_name / "profile_data.json"
    profiler.save_profile_json(str(profile_json_path))

    # -------------------------------------------------------------------------
    # Extract representative modules
    # -------------------------------------------------------------------------
    print("\nExtracting representative modules...")
    tracer = FXTracer()
    serializer = TaskSerializer(workspace_dir=args.out_dir)

    aggregated = getattr(profiler, "_aggregated_hotspots", [])
    if not aggregated:
        print("  No aggregated hotspots found!")
        return

    extracted_count = 0
    extract_limit = args.top_k

    def capture_module_inputs(target_module: nn.Module) -> tuple:
        """Capture actual inputs to target_module by running vLLM generate()."""
        captured_args = []
        captured_kwargs = {}

        def hook(mod, args, kwargs):
            captured_args.clear()
            captured_kwargs.clear()
            for a in args:
                if isinstance(a, torch.Tensor):
                    captured_args.append(a.detach().clone())
                else:
                    captured_args.append(a)
            for k, v in kwargs.items():
                if isinstance(v, torch.Tensor):
                    captured_kwargs[k] = v.detach().clone()
                else:
                    captured_kwargs[k] = v

        handle = target_module.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            with torch.no_grad():
                run_fn(model)
        finally:
            handle.remove()

        return tuple(captured_args), captured_kwargs

    for item in aggregated[:extract_limit]:
        hotspot = item["representative"]
        target_module = hotspot.representative_instance
        target_name = item["module_type"]
        caller = item["caller"]
        module_path = hotspot.module_name

        if target_module is None:
            print(f"  Skipping {target_name}: No module instance")
            continue

        try:
            captured_args, captured_kwargs = capture_module_inputs(target_module)

            if not captured_args and not captured_kwargs:
                print(f"  Skipping {target_name}: No inputs captured")
                continue

            print(f"  Tracing {target_name} (caller={caller}, from {module_path})...")
            traced = tracer.trace_module(
                target_module,
                captured_args,
                module_name=target_name,
            )

            task_dir = serializer.save_task(
                traced_module=traced,
                hotspot_info=hotspot,
                model_name=model_name,
                module_name=target_name,
            )

            print(f"  ✓ Saved to: {task_dir}")
            extracted_count += 1

        except Exception as fx_error:
            print(f"  ⚠ FX trace failed: {fx_error}")
            print(f"    Trying dynamic extraction...")

            try:
                dynamic_extractor = DynamicExtractor(num_capture_runs=3)
                extracted = dynamic_extractor.extract(
                    module=target_module,
                    input_fn=None,
                    model=model,
                    run_fn=run_fn,
                )

                output_path = Path(args.out_dir) / model_name / target_name / "0"
                dynamic_extractor.save(extracted, output_path)

                print(f"  ✓ Dynamic extraction saved to: {output_path}")
                extracted_count += 1

            except Exception as dyn_error:
                print(f"  ✗ Dynamic extraction also failed: {dyn_error}")

    print(f"\nExtraction complete: {extracted_count} unique module types extracted")
    print(f"Output directory: {args.out_dir}/{model_name}/")

    # -------------------------------------------------------------------------
    # Post-extraction analysis
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Post-Extraction Analysis")
    print("=" * 80)

    try:
        from llm4llm.extractor.shape_analyzer import update_metadata_with_shape_analysis
        from llm4llm.optimizer.perf_analyzer import KernelPerfAnalyzer, update_metadata_with_perf_analysis
        from llm4llm.optimizer.hardware_specs import get_gpu_spec

        gpu_spec = get_gpu_spec()
        if gpu_spec:
            print(f"\nHardware: {gpu_spec.name}")
            print(f"  Peak Compute: {gpu_spec.tensor_bf16_tflops} TFLOPS (BF16 Tensor)")
            print(f"  Memory BW: {gpu_spec.memory_bandwidth_gbps} GB/s")

        model_dir = Path(args.out_dir) / model_name

        print("\nTheoretical Performance Analysis:")
        print("-" * 80)
        print(f"{'Module':<25} {'Bound':<10} {'Theoretical':>12} {'Achieved':>12} {'Efficiency':>10} {'Headroom':>10}")
        print("-" * 80)

        for module_dir in sorted(model_dir.iterdir()):
            if not module_dir.is_dir() or module_dir.name == "profile_data.json":
                continue
            for variant_dir in sorted(module_dir.iterdir()):
                if not variant_dir.is_dir():
                    continue
                meta_path = variant_dir / "meta_data.json"
                if not meta_path.exists():
                    continue

                try:
                    update_metadata_with_shape_analysis(variant_dir)
                    update_metadata_with_perf_analysis(variant_dir)

                    with open(meta_path) as f:
                        metadata = json.load(f)

                    module_name_str = metadata.get("module_name", module_dir.name)
                    perf = metadata.get("theoretical_perf", {})

                    if perf:
                        bound = perf.get("roofline_bound", "?")
                        theoretical_us = perf.get("theoretical_time_us", 0)
                        achieved_us = perf.get("achieved_time_us", 0)
                        efficiency = perf.get("efficiency", 0)
                        headroom = perf.get("optimization_headroom_pct", 0)

                        print(
                            f"{module_name_str:<25} {bound:<10} "
                            f"{theoretical_us:.2f} µs{'':<4} "
                            f"{achieved_us:.2f} µs{'':<4} "
                            f"{efficiency:.1%}{'':<4} "
                            f"{headroom:.1f}%"
                        )
                    else:
                        print(f"{module_name_str:<25} {'(unsupported)':<10}")

                except Exception as e:
                    print(f"  Warning: Analysis failed for {variant_dir.name}: {e}")

        print("-" * 80)

    except ImportError as e:
        print(f"\nNote: Post-extraction analysis skipped (missing module: {e})")
    except Exception as e:
        print(f"\nWarning: Post-extraction analysis failed: {e}")


if __name__ == "__main__":
    main()
