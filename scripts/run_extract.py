#!/usr/bin/env python3
"""CLI: Extract hotspots from PyTorch models.

Usage:
    python scripts/run_extract.py --script user_inference.py --model llama3 --out-dir ./workspace
"""

import argparse
import atexit
import importlib.util
import json
import sys
from pathlib import Path

import torch
from torch import nn


def _cuda_event_timing(model, inputs, warmup=20, runs=50) -> float:
    """CUDA-event timing, trims top+bottom 10%."""
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(runs)]
    with torch.inference_mode():
        for _ in range(warmup):
            model(*inputs)
        torch.cuda.synchronize()
        for s, e in events:
            s.record(); model(*inputs); e.record()
        torch.cuda.synchronize()
    latencies = sorted(s.elapsed_time(e) for s, e in events)
    trim = max(1, runs // 10)
    return sum(latencies[trim:-trim]) / len(latencies[trim:-trim])


def _try_compile_and_time(model, inputs: list, compile_mode: str) -> float:
    """Compile model and measure latency. Raises on failure."""
    # max-autotune modes do kernel search during warmup — need more warmup iters.
    warmup = 50 if "autotune" in compile_mode else 20
    torch._dynamo.reset()
    compiled = torch.compile(model, mode=compile_mode)
    try:
        return _cuda_event_timing(compiled, inputs, warmup=warmup, runs=50)
    finally:
        torch._dynamo.reset()


def _benchmark_inductor_baseline(task_dir: Path, compile_mode: str) -> dict | None:
    """Compile extracted module with torch.compile and measure latency.

    Always regenerates benchmark_case.py to ensure it reflects the current
    generator (avoids stale files with wrong buffer dtypes).
    Falls back to ``"default"`` compile mode if the requested mode raises.
    """
    # 1. Always regenerate benchmark_case.py to pick up the latest generator fixes
    bm_case = task_dir / "adapter_output" / "benchmark_case.py"
    try:
        from llm4llm.adapter.generator import BenchmarkGenerator
        BenchmarkGenerator().generate(task_dir)
    except Exception as e:
        if not bm_case.exists():
            print(f"    [inductor] Could not generate benchmark_case.py: {e}")
            return None
        # Generation failed but old file exists — use it and hope for the best

    if not bm_case.exists():
        print(f"    [inductor] benchmark_case.py missing after generation attempt")
        return None

    # 2. Load Model + inputs from benchmark_case.py (same as KernelBench)
    spec = importlib.util.spec_from_file_location("_bm_inductor", bm_case)
    bm_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm_mod)
    try:
        model = bm_mod.Model().cuda().eval()
    except Exception as e:
        print(f"\n    [inductor] Model() failed: {e}", end="")
        return None
    inputs = [t.cuda() if isinstance(t, torch.Tensor) else t for t in bm_mod.get_inputs()]

    # 3. Measure eager baseline
    eager_ms = _cuda_event_timing(model, inputs, warmup=20, runs=50)

    # 4. Compile with inductor and measure; fall back to "default" mode on error
    actual_mode = compile_mode
    try:
        inductor_ms = _try_compile_and_time(model, inputs, compile_mode)
    except Exception as primary_err:
        if compile_mode == "default":
            print(f"\n    [inductor] default mode failed: {primary_err}", end="")
            return None
        fallback = "default"
        print(f"\n    [inductor] {compile_mode} failed ({primary_err}); retrying with '{fallback}'", end="")
        actual_mode = fallback
        try:
            inductor_ms = _try_compile_and_time(model, inputs, fallback)
        except Exception as e2:
            print(f"\n    [inductor] fallback also failed: {e2}", end="")
            return None

    return {
        "compile_mode": actual_mode,
        "inductor_ms": round(inductor_ms, 4),
        "eager_ms": round(eager_ms, 4),
        "vs_eager": round(eager_ms / inductor_ms, 3) if inductor_ms > 0 else None,
    }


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
        # Delegate to the first real stream for fileno
        return self._streams[0].fileno()

    def isatty(self):
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Extract hotspots from PyTorch models for optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--script", "-s",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "user_inputs" / "Qwen3-4B-Instruct-2507.py"),
        help="Path to the user's inference script",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="Qwen3-4B-Instruct-2507",
        help="Name of the model (used for organizing outputs)",
    )
    parser.add_argument(
        "--out-dir", "-o",
        type=str,
        default="./workspace",
        help="Output directory for task artifacts (default: ./workspace)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=15,
        help="Number of top hotspots to extract (default: 15)",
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
        help="Number of warmup iterations (default: 3)",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=5,
        help="Number of profiling runs (default: 5)",
    )
    parser.add_argument(
        "--module",
        type=str,
        default=None,
        help="Specific module type to extract (e.g., LlamaAttention)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=None,
        help="Max tree depth in hierarchy display (default: show all levels)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show verbose profiler debug output",
    )
    parser.add_argument(
        "--inductor-baseline",
        action="store_true",
        help="Benchmark torch.compile on each extracted module and store inductor_ms in meta_data.json.",
    )
    parser.add_argument(
        "--inductor-compile-mode",
        type=str,
        default="max-autotune-no-cudagraphs",
        help="torch.compile mode for inductor baseline (default: max-autotune-no-cudagraphs).",
    )
    args = parser.parse_args()

    # Resolve script path early (used for both copying and loading)
    script_path = Path(args.script)
    if not script_path.exists():
        print(f"Error: Script not found: {args.script}")
        sys.exit(1)

    # Set up log file in output directory
    log_dir = Path(args.out_dir) / args.model
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "extract.log"

    # Copy user script to benchmark directory for later use by run_patch.py
    import shutil
    benchmark_dir = log_dir / "benchmark"
    benchmark_dir.mkdir(exist_ok=True)
    shutil.copy2(str(script_path.resolve()), str(benchmark_dir / script_path.name))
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
    from llm4llm.extractor import HotspotProfiler, FXTracer, TaskSerializer, DynamicExtractor
    from llm4llm.family_skills import annotate_task_metadata
    from llm4llm.phase_dispatch import (
        STAGE_DECODE,
        STAGE_PREFILL,
        is_phase_split_candidate,
        split_captured_samples,
        stage_task_name,
        template_task_name,
        write_dispatch_template,
    )

    print(f"LLM4LLM Extractor")
    print(f"=" * 50)
    print(f"Script: {args.script}")
    print(f"Model: {args.model}")
    print(f"Output: {args.out_dir}")
    print()
    
    # Load and execute user script to get model
    print("Loading user script...")
    script_globals = {"__name__": "__main__"}
    
    try:
        exec(compile(open(script_path).read(), script_path, "exec"), script_globals)
    except Exception as e:
        print(f"Error loading script: {e}")
        sys.exit(1)
    
    # Find model and input function
    model = None
    pipeline = None  # Diffusers Pipeline support
    input_fn = None
    tokenizer = None
    model_inputs = None
    
    # Check if DiffusionPipeline is available
    try:
        from diffusers import DiffusionPipeline
        has_diffusers = True
    except ImportError:
        has_diffusers = False
        DiffusionPipeline = None
    
    for name, obj in script_globals.items():
        if isinstance(obj, nn.Module):
            model = obj
            print(f"  Found model: {name} ({type(obj).__name__})")
        elif has_diffusers and DiffusionPipeline is not None and isinstance(obj, DiffusionPipeline):
            pipeline = obj
            print(f"  Found Diffusers Pipeline: {name} ({type(obj).__name__})")
        elif callable(obj) and name in ["get_inputs", "input_fn", "get_sample_inputs"]:
            input_fn = obj
            print(f"  Found input function: {name}")
        elif name == "tokenizer":
            tokenizer = obj
            print(f"  Found tokenizer: {name}")
        elif name in ["model_inputs", "inputs"]:
            model_inputs = obj
            print(f"  Found model_inputs: {name}")
    
    # Check for custom run function early (for composite models like Qwen2.5-Omni or Diffusers Pipeline)
    # User can define run_fn(model) in their script to specify how to run the model
    run_fn = None
    for name, obj in script_globals.items():
        if callable(obj) and name == "run_fn":
            run_fn = obj
            print(f"  Found custom run function: {name}")
            break
    
    # If no nn.Module found but we have a Pipeline, extract its main components
    if model is None and pipeline is not None:
        print("  Extracting nn.Module components from Pipeline...")
        # Common component names in Diffusers Pipelines
        component_names = ["transformer", "unet", "vae", "text_encoder", "text_encoder_2", 
                          "prior", "decoder", "image_encoder"]
        found_components = []
        for comp_name in component_names:
            comp = getattr(pipeline, comp_name, None)
            if comp is not None and isinstance(comp, nn.Module):
                found_components.append((comp_name, comp))
                print(f"    Found component: {comp_name} ({type(comp).__name__})")
        
        if found_components:
            # If run_fn is provided, wrap all components into a single Module for profiling
            # This allows profiling all pipeline components (unet, vae, text_encoder) together
            if run_fn is not None:
                class PipelineWrapper(nn.Module):
                    """Wrapper to expose all Pipeline components as submodules for profiling."""
                    def __init__(self, components: list[tuple[str, nn.Module]]):
                        super().__init__()
                        for name, comp in components:
                            setattr(self, name, comp)
                    
                    def forward(self, *args, **kwargs):
                        # forward is not used directly; run_fn drives execution
                        raise NotImplementedError("Use run_fn for pipeline execution")
                
                model = PipelineWrapper(found_components)
                component_names_str = ", ".join(name for name, _ in found_components)
                print(f"  Using PipelineWrapper for profiling all components: [{component_names_str}]")
            else:
                # No run_fn: use the first major component (transformer/unet) as main model
                # Prefer transformer or unet as they are the main denoising models
                for preferred in ["transformer", "unet"]:
                    for comp_name, comp in found_components:
                        if comp_name == preferred:
                            model = comp
                            print(f"  Using {comp_name} as main model for profiling")
                            break
                    if model is not None:
                        break
                
                # Fallback to first component if no transformer/unet
                if model is None:
                    model = found_components[0][1]
                    print(f"  Using {found_components[0][0]} as main model for profiling")
    
    if model is None:
        print("Error: No nn.Module found in script")
        print("  Hint: For Diffusers Pipelines, ensure the pipeline has components like")
        print("        'transformer', 'unet', 'vae', etc., or explicitly set 'model = ...'")
        sys.exit(1)

    extract_config = {
        "script": str(script_path.resolve()),
        "model_name": args.model,
    }
    extract_config_path = log_dir / "extract_config.json"
    extract_config_path.write_text(json.dumps(extract_config, indent=2))
    print(f"  Saved extract config: {extract_config_path}")

    # run_fn already detected above

    def _clone_runtime_inputs(value):
        if isinstance(value, torch.Tensor):
            return value.detach().clone()
        if hasattr(value, "items"):
            return {k: _clone_runtime_inputs(v) for k, v in dict(value).items()}
        if isinstance(value, tuple):
            return tuple(_clone_runtime_inputs(v) for v in value)
        if isinstance(value, list):
            return [_clone_runtime_inputs(v) for v in value]
        return value

    def _infer_generate_tokens() -> int:
        candidate = script_globals.get("MAX_NEW_TOKENS")
        if isinstance(candidate, int) and candidate > 0:
            return int(candidate)
        generated_ids = script_globals.get("generated_ids")
        base_inputs = script_globals.get("model_inputs")
        try:
            if isinstance(generated_ids, torch.Tensor) and hasattr(base_inputs, "get"):
                input_ids = dict(base_inputs).get("input_ids")
                if isinstance(input_ids, torch.Tensor) and generated_ids.ndim >= 2 and input_ids.ndim >= 2:
                    delta = int(generated_ids.shape[1] - input_ids.shape[1])
                    if delta > 0:
                        return delta
        except Exception:
            pass
        return 16

    if run_fn is None and hasattr(model, "generate") and callable(getattr(model, "generate")):
        generate_tokens = _infer_generate_tokens()
        if model_inputs is not None:
            print(f"  Synthesizing generate-based run_fn from model_inputs (max_new_tokens={generate_tokens})")

            def run_fn(active_model):
                generate_inputs = _clone_runtime_inputs(model_inputs)
                kwargs = dict(generate_inputs) if hasattr(generate_inputs, "items") else generate_inputs
                gen_kwargs = {
                    "max_new_tokens": generate_tokens,
                    "do_sample": False,
                    "use_cache": True,
                }
                pad_token_id = None
                if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is not None:
                    pad_token_id = tokenizer.pad_token_id
                else:
                    try:
                        pad_token_id = getattr(active_model.generation_config, "pad_token_id", None)
                    except Exception:
                        pad_token_id = None
                if pad_token_id is not None:
                    gen_kwargs["pad_token_id"] = pad_token_id
                if hasattr(kwargs, "items"):
                    return active_model.generate(**dict(kwargs), **gen_kwargs)
                if isinstance(kwargs, tuple):
                    return active_model.generate(*kwargs, **gen_kwargs)
                return active_model.generate(kwargs, **gen_kwargs)

        elif input_fn is not None:
            print(f"  Synthesizing generate-based run_fn from input_fn (max_new_tokens={generate_tokens})")

            def run_fn(active_model):
                generated_inputs = _clone_runtime_inputs(input_fn())
                gen_kwargs = {
                    "max_new_tokens": generate_tokens,
                    "do_sample": False,
                    "use_cache": True,
                }
                pad_token_id = None
                if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is not None:
                    pad_token_id = tokenizer.pad_token_id
                else:
                    try:
                        pad_token_id = getattr(active_model.generation_config, "pad_token_id", None)
                    except Exception:
                        pad_token_id = None
                if pad_token_id is not None:
                    gen_kwargs["pad_token_id"] = pad_token_id
                if hasattr(generated_inputs, "items"):
                    return active_model.generate(**dict(generated_inputs), **gen_kwargs)
                if isinstance(generated_inputs, tuple):
                    return active_model.generate(*generated_inputs, **gen_kwargs)
                return active_model.generate(generated_inputs, **gen_kwargs)

    # Check if this is a composite model (forward not implemented)
    def _has_implemented_forward(m: nn.Module) -> bool:
        """Check if a module has an implemented forward method."""
        import inspect
        try:
            sig = inspect.signature(m.forward)
            params = list(sig.parameters.keys())
            return len(params) > 1 or 'input_ids' in params or 'x' in params
        except:
            return True
    
    is_composite_model = not _has_implemented_forward(model)
    if is_composite_model:
        print(f"  Note: {type(model).__name__} is a composite model (no forward implementation)")
        if run_fn is None:
            print("  Error: Composite models require a 'run_fn(model)' in the user script.")
            print("  Please add a function like:")
            print("    def run_fn(model):")
            print("        return model.generate(**inputs, ...)")
            sys.exit(1)

    
    # Create input function based on available info
    # If run_fn is provided, input_fn is optional (run_fn handles everything)
    if input_fn is None and run_fn is None:
        if model_inputs is not None:
            # Use model_inputs from script
            print("  Using model_inputs from script")
            def input_fn():
                # Return as dict for **model_inputs style
                return model_inputs
        elif tokenizer is not None:
            # Create inputs using tokenizer
            print("  Creating inputs using tokenizer")
            sample_text = "Hello, this is a sample input for profiling."
            def input_fn():
                inputs = tokenizer(sample_text, return_tensors="pt")
                if hasattr(model, "device"):
                    inputs = {k: v.to(model.device) for k, v in inputs.items()}
                return inputs
        else:
            # Check if model is a CausalLM (needs input_ids)
            model_class = type(model).__name__.lower()
            if "causal" in model_class or "lm" in model_class or "gpt" in model_class or "llama" in model_class or "qwen" in model_class:
                print("Warning: LLM model detected but no tokenizer found. Creating dummy token inputs.")
                def input_fn():
                    device = next(model.parameters()).device
                    # Create dummy input_ids (integers)
                    input_ids = torch.randint(0, 32000, (1, 128), device=device)
                    attention_mask = torch.ones_like(input_ids)
                    return {"input_ids": input_ids, "attention_mask": attention_mask}
            else:
                print("Warning: No input function found. Using default random inputs.")
                def input_fn():
                    device = next(model.parameters()).device
                    return (torch.randn(1, 128, 4096, device=device),)
    elif run_fn is not None and input_fn is None:
        print("  Using run_fn for profiling (no separate input_fn needed)")

    if run_fn is None and hasattr(model, "generate") and callable(getattr(model, "generate")) and input_fn is not None:
        generate_tokens = _infer_generate_tokens()
        print(f"  Synthesizing generate-based run_fn from resolved input_fn (max_new_tokens={generate_tokens})")

        def run_fn(active_model):
            generated_inputs = _clone_runtime_inputs(input_fn())
            gen_kwargs = {
                "max_new_tokens": generate_tokens,
                "do_sample": False,
                "use_cache": True,
            }
            pad_token_id = None
            if tokenizer is not None and getattr(tokenizer, "pad_token_id", None) is not None:
                pad_token_id = tokenizer.pad_token_id
            else:
                try:
                    pad_token_id = getattr(active_model.generation_config, "pad_token_id", None)
                except Exception:
                    pad_token_id = None
            if pad_token_id is not None:
                gen_kwargs["pad_token_id"] = pad_token_id
            if hasattr(generated_inputs, "items"):
                return active_model.generate(**dict(generated_inputs), **gen_kwargs)
            if isinstance(generated_inputs, tuple):
                return active_model.generate(*generated_inputs, **gen_kwargs)
            return active_model.generate(generated_inputs, **gen_kwargs)
    
    # Profile model
    print("\nProfiling model...")
    profiler = HotspotProfiler(
        min_percentage=0.001,  # Very low to capture all modules
        top_k=args.top_k,  # Use user-specified top_k
        include_patterns=[args.module] if args.module else None,
        verbose=args.verbose,
    )
    
    hotspots = profiler.profile_model(
        model,
        input_fn=input_fn if not run_fn else None,
        num_warmup=args.num_warmup,
        num_runs=args.num_runs,
        run_fn=run_fn,
    )
    
    # Print hierarchical display (uses top_k internally)
    profiler.print_hierarchical(hotspots, model, top_k=args.top_k, max_depth=args.depth)
    
    # Save full profile data to JSON
    profile_json_path = Path(args.out_dir) / args.model / "profile_data.json"
    profiler.save_profile_json(str(profile_json_path))
    
    # Extract and trace hotspots using aggregated results
    print("\nExtracting representative modules...")
    tracer = FXTracer()
    serializer = TaskSerializer(workspace_dir=args.out_dir)
    
    # Use aggregated hotspots (grouped by type+caller)
    aggregated = getattr(profiler, '_aggregated_hotspots', [])
    if not aggregated:
        print("  No aggregated hotspots found!")
        return
    
    extracted_count = 0
    extract_limit = args.top_k
    extracted_task_dirs: list[Path] = []

    def _update_saved_task_metadata(
        task_dir: Path,
        extra_fields: dict[str, object],
        *,
        module: nn.Module,
        module_name: str,
    ) -> None:
        meta_path = task_dir / "meta_data.json"
        metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        metadata.update(extra_fields)
        meta_path.write_text(json.dumps(metadata, indent=2))
        annotate_task_metadata(task_dir, module=module, module_name=module_name)

    def _next_variant_dir(module_dir_name: str) -> Path:
        base_dir = Path(args.out_dir) / args.model / module_dir_name
        if base_dir.exists():
            existing = [int(d.name) for d in base_dir.iterdir() if d.is_dir() and d.name.isdigit()]
            variant_idx = max(existing, default=-1) + 1
        else:
            variant_idx = 0
        return base_dir / str(variant_idx)
    
    def capture_module_inputs(module: nn.Module, model: nn.Module, input_fn, run_fn=None) -> tuple:
        """Capture actual inputs to a submodule by running the full model."""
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
        
        handle = module.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            with torch.no_grad():
                if run_fn is not None:
                    # Use custom run function for composite models
                    _ = run_fn(model)
                elif input_fn is not None:
                    inputs = input_fn()
                    if hasattr(inputs, "keys"):
                        _ = model(**dict(inputs))
                    elif isinstance(inputs, torch.Tensor):
                        _ = model(inputs)
                    else:
                        _ = model(*inputs)
                else:
                    raise ValueError("Either input_fn or run_fn must be provided")
        finally:
            handle.remove()
        
        return tuple(captured_args), captured_kwargs
    
    # Sort by total_pct for extraction so composite modules (e.g. MLP blocks
    # with self_pct≈0 but high total_pct) are promoted as fusion candidates.
    aggregated_for_extraction = sorted(aggregated, key=lambda x: x["total_pct"], reverse=True)
    for item in aggregated_for_extraction[:extract_limit]:
        hotspot = item["representative"]
        target_module = hotspot.representative_instance
        target_name = item["module_type"]
        caller = item["caller"]
        module_path = hotspot.module_name
        
        if target_module is None:
            print(f"  Skipping {target_name}: No module instance")
            continue
        
        try:
            group_pct = item["total_pct"]

            if is_phase_split_candidate(target_name, target_module) and run_fn is not None:
                print(f"  Phase-splitting {target_name} (caller={caller}, from {module_path}, group={group_pct:.1f}%)...")
                dynamic_extractor = DynamicExtractor(num_capture_runs=1)
                captured_inputs, captured_outputs = dynamic_extractor.capture_samples(
                    module=target_module,
                    input_fn=input_fn,
                    model=model,
                    run_fn=run_fn,
                )
                buckets = split_captured_samples(captured_inputs, captured_outputs, module_name=target_name)
                if buckets:
                    created_stages: list[str] = []
                    for stage_role in (STAGE_PREFILL, STAGE_DECODE):
                        samples = buckets.get(stage_role) or []
                        if not samples:
                            continue
                        stage_module_name = stage_task_name(target_name, stage_role)
                        extracted = dynamic_extractor.build_extracted(
                            target_module,
                            [sample for sample, _ in samples],
                            [output for _, output in samples],
                            module_type_override=stage_module_name,
                        )
                        output_path = _next_variant_dir(stage_module_name)
                        dynamic_extractor.save(extracted, output_path)
                        _update_saved_task_metadata(
                            output_path,
                            {
                                "module_path": module_path,
                                "group_total_pct": group_pct,
                                "percentage": hotspot.total_percentage if hotspot else 0.0,
                                "stage_role": stage_role,
                                "original_module_type": target_name,
                                "template_group_id": target_name,
                                "template_module_type": template_task_name(target_name),
                            },
                            module=target_module,
                            module_name=stage_module_name,
                        )
                        variant_idx = output_path.name
                        print(
                            f"  ✓ Phase task saved to: {output_path}  "
                            f"[{stage_module_name}/{variant_idx} = {module_path} ({stage_role}, group={group_pct:.1f}%)]"
                        )
                        extracted_count += 1
                        extracted_task_dirs.append(output_path)
                        created_stages.append(stage_role)

                    if created_stages:
                        template_dir = write_dispatch_template(
                            args.out_dir,
                            args.model,
                            target_name,
                            available_stages=created_stages,
                        )
                        print(f"  ✓ Dispatch template saved to: {template_dir}")
                        continue
                    print(f"  Skipping {target_name}: no phase-specialized samples captured")
                    continue

            # Capture actual inputs to this sub-module by running the full model
            captured_args, captured_kwargs = capture_module_inputs(target_module, model, input_fn, run_fn)

            if not captured_args and not captured_kwargs:
                print(f"  Skipping {target_name}: No inputs captured")
                continue

            # Try to trace the module with captured inputs
            print(f"  Tracing {target_name} (caller={caller}, from {module_path}, group={group_pct:.1f}%)...")
            traced = tracer.trace_module(
                target_module,
                captured_args,
                module_name=target_name,
            )

            # Save task artifact
            task_dir = serializer.save_task(
                traced_module=traced,
                hotspot_info=hotspot,
                model_name=args.model,
                module_name=target_name,
                module_path=module_path,
                group_total_pct=group_pct,
            )
            annotate_task_metadata(task_dir, module=target_module, module_name=target_name)

            variant_idx = task_dir.name
            print(f"  ✓ Saved to: {task_dir}  [{target_name}/{variant_idx} = {module_path} (group={group_pct:.1f}%)]")
            extracted_count += 1
            extracted_task_dirs.append(task_dir)
            
        except Exception as fx_error:
            # FX trace failed, try dynamic extraction
            print(f"  ⚠ FX trace failed: {fx_error}")
            print(f"    Trying dynamic extraction...")
            
            try:
                dynamic_extractor = DynamicExtractor(num_capture_runs=3)
                extracted = dynamic_extractor.extract(
                    module=target_module,
                    input_fn=input_fn,
                    model=model,
                    run_fn=run_fn,
                )

                # Auto-increment variant index (same logic as TaskSerializer)
                base_dir = Path(args.out_dir) / args.model / target_name
                if base_dir.exists():
                    existing = [int(d.name) for d in base_dir.iterdir() if d.is_dir() and d.name.isdigit()]
                    dyn_variant_idx = max(existing, default=-1) + 1
                else:
                    dyn_variant_idx = 0
                output_path = base_dir / str(dyn_variant_idx)

                # Save using dynamic extractor's save method
                dynamic_extractor.save(extracted, output_path)

                # Patch saved metadata with module_path and group_total_pct
                import json as _json
                meta_path = output_path / "meta_data.json"
                with open(meta_path) as _f:
                    _meta = _json.load(_f)
                _meta["module_path"] = module_path
                _meta["group_total_pct"] = group_pct
                _meta["percentage"] = hotspot.total_percentage if hotspot else 0.0
                with open(meta_path, "w") as _f:
                    _json.dump(_meta, _f, indent=2)
                annotate_task_metadata(output_path, module=target_module, module_name=target_name)

                print(f"  ✓ Dynamic extraction saved to: {output_path}  [{target_name}/{dyn_variant_idx} = {module_path} (group={group_pct:.1f}%)]")
                extracted_count += 1
                extracted_task_dirs.append(output_path)
                
            except Exception as dyn_error:
                print(f"  ✗ Dynamic extraction also failed: {dyn_error}")
    
    print(f"\nExtraction complete: {extracted_count} unique module types extracted")
    print(f"Output directory: {args.out_dir}/{args.model}/")

    # Print variant index summary table
    import json as _json2
    model_dir = Path(args.out_dir) / args.model
    variant_rows = []
    if model_dir.exists():
        for mtype_dir in sorted(model_dir.iterdir()):
            if not mtype_dir.is_dir():
                continue
            for vdir in sorted(mtype_dir.iterdir(), key=lambda d: int(d.name) if d.name.isdigit() else -1):
                if not vdir.is_dir() or not vdir.name.isdigit():
                    continue
                meta_file = vdir / "meta_data.json"
                if meta_file.exists():
                    try:
                        m = _json2.loads(meta_file.read_text())
                        variant_rows.append({
                            "type": mtype_dir.name,
                            "idx": vdir.name,
                            "path": m.get("module_path", ""),
                            "group_pct": m.get("group_total_pct", 0.0),
                            "pct": m.get("percentage", 0.0),
                        })
                    except Exception:
                        pass
    if variant_rows:
        print(f"\n{'Variant':<35} {'Path':<40} {'Group%':>7} {'Inst%':>6}")
        print("-" * 92)
        for r in variant_rows:
            label = f"{r['type']}/{r['idx']}"
            print(f"{label:<35} {r['path']:<40} {r['group_pct']:>6.1f}% {r['pct']:>5.1f}%")
    
    # =========================================================================
    # Post-extraction Analysis: Shape Analysis & Theoretical Performance
    # =========================================================================
    print("\n" + "=" * 80)
    print("Post-Extraction Analysis")
    print("=" * 80)
    
    try:
        from llm4llm.extractor.shape_analyzer import ShapeAnalyzer, update_metadata_with_shape_analysis
        from llm4llm.optimizer.perf_analyzer import KernelPerfAnalyzer, update_metadata_with_perf_analysis
        from llm4llm.optimizer.hardware_specs import get_gpu_spec
        
        # Get GPU spec for the current device
        gpu_spec = get_gpu_spec()
        if gpu_spec:
            print(f"\nHardware: {gpu_spec.name}")
            print(f"  Peak Compute: {gpu_spec.tensor_bf16_tflops} TFLOPS (BF16 Tensor)")
            print(f"  Memory BW: {gpu_spec.memory_bandwidth_gbps} GB/s")
        
        shape_analyzer = ShapeAnalyzer()
        perf_analyzer = KernelPerfAnalyzer(gpu_spec=gpu_spec)
        
        # Analyze each extracted module
        model_dir = Path(args.out_dir) / args.model
        
        print("\nTheoretical Performance Analysis:")
        print("-" * 80)
        print(f"{'Module':<25} {'Bound':<10} {'Theoretical':>12} {'Achieved':>12} {'Efficiency':>10} {'Headroom':>10}")
        print("-" * 80)
        
        for module_dir in sorted(model_dir.iterdir()):
            if not module_dir.is_dir() or module_dir.name == "profile_data.json":
                continue
            
            # Check for sub-directories (kernel variants like 0, 1, 2)
            for variant_dir in sorted(module_dir.iterdir()):
                if not variant_dir.is_dir():
                    continue
                
                meta_path = variant_dir / "meta_data.json"
                if not meta_path.exists():
                    continue
                
                try:
                    # Run shape analysis
                    update_metadata_with_shape_analysis(variant_dir)
                    
                    # Run performance analysis
                    update_metadata_with_perf_analysis(variant_dir)
                    
                    # Display results
                    with open(meta_path, "r") as f:
                        metadata = json.load(f)
                    
                    module_name = metadata.get("module_name", module_dir.name)
                    perf = metadata.get("theoretical_perf", {})
                    
                    if perf:
                        bound = perf.get("roofline_bound", "?")
                        theoretical_us = perf.get("theoretical_time_us", 0)
                        achieved_us = perf.get("achieved_time_us", 0)
                        efficiency = perf.get("efficiency", 0)
                        headroom = perf.get("optimization_headroom_pct", 0)
                        
                        theoretical_str = f"{theoretical_us:.2f} µs" if theoretical_us else "N/A"
                        achieved_str = f"{achieved_us:.2f} µs" if achieved_us else "N/A"
                        efficiency_str = f"{efficiency:.1%}" if efficiency else "N/A"
                        headroom_str = f"{headroom:.1f}%" if headroom else "N/A"
                        
                        print(f"{module_name:<25} {bound:<10} {theoretical_str:>12} {achieved_str:>12} {efficiency_str:>10} {headroom_str:>10}")
                    else:
                        print(f"{module_name:<25} {'(unsupported)':<10}")
                        
                except Exception as e:
                    print(f"  Warning: Analysis failed for {variant_dir.name}: {e}")
        
        print("-" * 80)
        print("\nAnalysis complete. Metadata files updated with:")
        print("  - shape_analysis: Static/dynamic dimensions, benchmark configs")
        print("  - theoretical_perf: FLOPs, memory traffic, roofline analysis")
        
    except ImportError as e:
        print(f"\nNote: Post-extraction analysis skipped (missing module: {e})")
    except Exception as e:
        print(f"\nWarning: Post-extraction analysis failed: {e}")

    # =========================================================================
    # Phase 6: Inductor Baseline Benchmarking (optional)
    # =========================================================================
    if args.inductor_baseline and extracted_task_dirs:
        print("\n" + "=" * 80)
        print("Inductor Baseline Benchmarking")
        print("=" * 80)
        print(f"{'Module':<25} {'Eager ms':>10} {'Inductor ms':>12} {'vs Eager':>10}")
        print("-" * 60)
        for task_dir in extracted_task_dirs:
            meta_path = task_dir / "meta_data.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text())
            module_name_display = meta.get("module_name", task_dir.parent.name)
            print(f"  {module_name_display:<23}", end="", flush=True)
            try:
                result = _benchmark_inductor_baseline(task_dir, args.inductor_compile_mode)
                if result:
                    meta["inductor_baseline"] = result
                    meta_path.write_text(json.dumps(meta, indent=2))
                    vs = f"{result['vs_eager']:.2f}x" if result["vs_eager"] else "N/A"
                    print(f" {result['eager_ms']:>10.3f} {result['inductor_ms']:>12.3f} {vs:>10}")
                else:
                    print("  [failed]")
            except Exception as e:
                print(f"  [error: {e}]")
        print("-" * 60)
        print("Inductor baseline written to meta_data.json for each module.")


if __name__ == "__main__":
    main()
