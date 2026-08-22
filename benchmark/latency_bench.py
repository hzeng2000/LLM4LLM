#!/usr/bin/env python3
"""Latency benchmark: Compare Transformers (eager) vs torch.compile inference latency.

Usage:
    # Eager baseline only:
    python benchmark/latency_bench.py --model <path> --backend transformers

    # torch.compile only (inductor + default):
    python benchmark/latency_bench.py --model <path> --backend compile

    # Compare all (eager + compile):
    python benchmark/latency_bench.py --model <path> --backend all

    # torch.compile with specific backend/mode:
    python benchmark/latency_bench.py --model <path> --backend compile \
        --compile-backend inductor --compile-mode max-autotune

    # Sweep all compile modes:
    python benchmark/latency_bench.py --model <path> --backend compile \
        --compile-mode all

Supports:
    - Transformers (HuggingFace, with various attention implementations)
    - torch.compile (inductor/cudagraphs backends, multiple optimization modes)
    - Attention implementations: eager, sdpa, flash_attention_2
"""

import argparse
import time
import json
import os
from pathlib import Path
from dataclasses import dataclass, asdict
import gc
import statistics

import torch


COMPILE_MODES = [
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
]


@dataclass
class BenchmarkResult:
    """Result of a latency benchmark run."""
    backend: str
    model_name: str
    attn_impl: str
    prompt_tokens: int
    output_tokens: int
    num_runs: int
    # Timing (seconds)
    avg_latency: float
    min_latency: float
    max_latency: float
    std_latency: float
    # Throughput
    tokens_per_second: float
    # System info
    gpu_name: str
    gpu_memory_gb: float
    
    def to_dict(self) -> dict:
        return asdict(self)


def get_gpu_info(device_id: int = 0) -> tuple[str, float]:
    """Get GPU name and memory."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(device_id)
        gpu_memory = torch.cuda.get_device_properties(device_id).total_memory / (1024**3)
        return gpu_name, gpu_memory
    return "N/A", 0.0


def benchmark_transformers(
    model_name: str,
    prompt: str,
    max_new_tokens: int,
    num_runs: int,
    attn_impl: str,
    dtype: str = "auto",
    device: str = "cuda:0",
    use_compile: bool = False,
    compile_backend: str = "inductor",
    compile_mode: str = "default",
) -> BenchmarkResult:
    """Benchmark using HuggingFace Transformers, optionally with torch.compile."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    if use_compile:
        print(f"\n[Transformers + torch.compile] Loading model with attn_implementation={attn_impl}...")
        print(f"  compile_backend={compile_backend}, compile_mode={compile_mode}")
    else:
        print(f"\n[Transformers] Loading model with attn_implementation={attn_impl}...")
    
    # Load model
    model_kwargs = {
        "torch_dtype": dtype if dtype != "auto" else "auto",
        "device_map": device if device.startswith("cuda") else "auto",
        "attn_implementation": attn_impl,
        "trust_remote_code": True,
    }
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()
    
    # Apply torch.compile if requested
    if use_compile:
        print(f"[torch.compile] Compiling with backend={compile_backend}, mode={compile_mode}...")
        compile_kwargs = {"backend": compile_backend}
        if compile_backend == "inductor":
            compile_kwargs["mode"] = compile_mode
        model = torch.compile(model, **compile_kwargs)
    
    # Prepare input
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
    except Exception:
        text = prompt
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    prompt_tokens = model_inputs.input_ids.shape[1]
    
    # Warmup (more warmup for compile to let JIT finish)
    warmup_runs = 10 if use_compile else 3
    print(f"  Warming up ({warmup_runs} runs)...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model.generate(**model_inputs, max_new_tokens=10, do_sample=False)
    torch.cuda.synchronize()
    
    # Benchmark
    print(f"  Running {num_runs} benchmark iterations...")
    latencies = []
    
    for i in range(num_runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            outputs = model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        
        torch.cuda.synchronize()
        end = time.perf_counter()
        
        latency = end - start
        latencies.append(latency)
        
        output_tokens = outputs.shape[1] - prompt_tokens
        print(f"    Run {i+1}/{num_runs}: {latency:.3f}s ({output_tokens} tokens)")
    
    # Calculate stats
    avg_latency = statistics.mean(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)
    std_latency = statistics.stdev(latencies) if len(latencies) > 1 else 0.0
    
    output_tokens = outputs.shape[1] - prompt_tokens
    tokens_per_second = output_tokens / avg_latency
    
    device_id = int(device.split(":")[1]) if ":" in device else 0
    gpu_name, gpu_memory = get_gpu_info(device_id)
    
    # Build backend label
    if use_compile:
        if compile_backend == "inductor":
            backend_label = f"compile(inductor/{compile_mode})"
        else:
            backend_label = f"compile({compile_backend})"
    else:
        backend_label = "transformers(eager)"
    
    # Cleanup
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    
    return BenchmarkResult(
        backend=backend_label,
        model_name=model_name,
        attn_impl=attn_impl,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        num_runs=num_runs,
        avg_latency=avg_latency,
        min_latency=min_latency,
        max_latency=max_latency,
        std_latency=std_latency,
        tokens_per_second=tokens_per_second,
        gpu_name=gpu_name,
        gpu_memory_gb=gpu_memory,
    )


def print_comparison(results: list[BenchmarkResult]) -> None:
    """Print comparison table."""
    print("\n" + "=" * 100)
    print("LATENCY BENCHMARK RESULTS")
    print("=" * 100)
    
    # Header
    print(f"{'Backend':<40} {'Attn':<10} {'Avg Latency':>12} {'Tokens/s':>10} {'Speedup':>8}")
    print("-" * 100)
    
    # Find baseline (first result, usually eager)
    baseline_latency = results[0].avg_latency if results else 1.0
    
    for r in results:
        speedup = baseline_latency / r.avg_latency
        print(f"{r.backend:<40} {r.attn_impl:<10} {r.avg_latency:.3f}s        {r.tokens_per_second:>8.1f}   {speedup:>6.2f}x")
    
    print("=" * 100)
    if results:
        print(f"GPU: {results[0].gpu_name}")
        print(f"Model: {results[0].model_name}")
        print(f"Prompt tokens: {results[0].prompt_tokens}  |  Output tokens: {results[0].output_tokens}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark latency: Transformers eager vs torch.compile",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        help="Model name or path",
    )
    parser.add_argument(
        "--backend", "-b",
        type=str,
        choices=["transformers", "compile", "all"],
        default="all",
        help="Backend to benchmark: transformers (eager), compile (torch.compile), all (both)",
    )
    parser.add_argument(
        "--attn-impl", "-a",
        type=str,
        choices=["eager", "sdpa", "flash_attention_2"],
        default="eager",
        help="Attention implementation for transformers (default: eager)",
    )
    parser.add_argument(
        "--compile-backend",
        type=str,
        choices=["inductor", "cudagraphs"],
        default="inductor",
        help="torch.compile backend (default: inductor)",
    )
    parser.add_argument(
        "--compile-mode",
        type=str,
        choices=COMPILE_MODES + ["all"],
        default="default",
        help="torch.compile mode for inductor backend (default: default). "
             "Use 'all' to sweep all modes.",
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default="Give me a introduction to large language model.",
        help="Input prompt",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate (default: 256)",
    )
    parser.add_argument(
        "--num-runs", "-n",
        type=int,
        default=5,
        help="Number of benchmark runs (default: 5)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Model dtype (default: auto)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output JSON file for results",
    )
    parser.add_argument(
        "--compare-attn",
        action="store_true",
        help="Compare all attention implementations",
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="cuda:0",
        help="CUDA device to use (default: cuda:0)",
    )
    
    args = parser.parse_args()
    
    # Determine compile modes to run
    if args.compile_mode == "all":
        compile_modes = COMPILE_MODES
    else:
        compile_modes = [args.compile_mode]
    
    print("=" * 100)
    print("LLM4LLM Latency Benchmark")
    print("=" * 100)
    print(f"Model:            {args.model}")
    print(f"Backend:          {args.backend}")
    print(f"Attention:        {args.attn_impl}")
    if args.backend in ["compile", "all"]:
        print(f"Compile backend:  {args.compile_backend}")
        print(f"Compile mode(s):  {', '.join(compile_modes)}")
    print(f"Max tokens:       {args.max_tokens}")
    print(f"Runs:             {args.num_runs}")
    print(f"Device:           {args.device}")
    
    results = []
    
    common_kwargs = dict(
        model_name=args.model,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        num_runs=args.num_runs,
        attn_impl=args.attn_impl,
        dtype=args.dtype,
        device=args.device,
    )
    
    # Compare all attention implementations if requested
    if args.compare_attn:
        attn_impls = ["eager", "sdpa", "flash_attention_2"]
        for attn in attn_impls:
            try:
                print(f"\n--- Testing attention: {attn} ---")
                result = benchmark_transformers(
                    **{**common_kwargs, "attn_impl": attn},
                    use_compile=False,
                )
                results.append(result)
            except Exception as e:
                print(f"  [SKIP] {attn}: {e}")
    else:
        # 1. Eager baseline
        if args.backend in ["transformers", "all"]:
            try:
                result = benchmark_transformers(
                    **common_kwargs,
                    use_compile=False,
                )
                results.append(result)
            except Exception as e:
                print(f"[ERROR] Transformers eager benchmark failed: {e}")

        # 2. torch.compile
        if args.backend in ["compile", "all"]:
            for mode in compile_modes:
                try:
                    result = benchmark_transformers(
                        **common_kwargs,
                        use_compile=True,
                        compile_backend=args.compile_backend,
                        compile_mode=mode,
                    )
                    results.append(result)
                except Exception as e:
                    backend_label = f"{args.compile_backend}/{mode}"
                    print(f"[ERROR] torch.compile ({backend_label}) benchmark failed: {e}")
    
    # Print comparison
    if results:
        print_comparison(results)
        
        # Save to JSON
        output_path = args.output
        if output_path is None:
            # Auto-generate filename
            model_short = Path(args.model).name.replace("-", "_")
            output_path = f"benchmark/results/{model_short}_latency.json"
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump([r.to_dict() for r in results], f, indent=2)
        print(f"\nResults saved to: {output_path}")
    else:
        print("\n[ERROR] No benchmark results collected")


if __name__ == "__main__":
    main()
