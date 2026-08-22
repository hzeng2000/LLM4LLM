#!/usr/bin/env python3
"""Throughput benchmark: Measure tokens/second with real ShareGPT dataset.

Usage:
    # Eager baseline:
    python benchmark/throughput_bench.py --model <path> --backend transformers

    # torch.compile:
    python benchmark/throughput_bench.py --model <path> --backend compile

    # Compare all (eager + compile):
    python benchmark/throughput_bench.py --model <path> --backend all

    # Sweep all compile modes:
    python benchmark/throughput_bench.py --model <path> --backend compile \
        --compile-mode all

Measures:
    - Total tokens per second (throughput)
    - Requests per second
    - Percentile latencies (P50/P90/P99)
"""

import argparse
import time
import json
import os
from pathlib import Path
from dataclasses import dataclass, asdict
import gc
import random
import statistics

import torch


COMPILE_MODES = [
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
]


@dataclass
class ThroughputResult:
    """Result of a throughput benchmark run."""
    backend: str
    model_name: str
    num_prompts: int
    batch_size: int
    # Token counts
    total_input_tokens: int
    total_output_tokens: int
    avg_input_len: float
    avg_output_len: float
    # Throughput metrics
    total_time_s: float
    input_tokens_per_second: float
    output_tokens_per_second: float
    total_tokens_per_second: float
    requests_per_second: float
    # Latency metrics
    avg_latency_ms: float
    p50_latency_ms: float
    p90_latency_ms: float
    p99_latency_ms: float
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


def load_sharegpt_dataset(
    dataset_path: str,
    num_prompts: int,
    tokenizer,
    min_input_len: int = 4,
    max_input_len: int = 1024,
    min_output_len: int = 4,
    max_output_len: int = 1024,
) -> list[tuple[str, int]]:
    """Load ShareGPT dataset and extract conversations.
    
    Returns list of (prompt, expected_output_len) tuples.
    """
    print(f"Loading ShareGPT dataset from {dataset_path}...")
    
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    
    print(f"  Total conversations: {len(dataset)}")
    
    filtered_data = []
    
    for conv in dataset:
        conversations = conv.get("conversations", [])
        if len(conversations) < 2:
            continue
        
        for i in range(len(conversations) - 1):
            if conversations[i]["from"] == "human" and conversations[i + 1]["from"] == "gpt":
                human_msg = conversations[i]["value"].strip()
                gpt_msg = conversations[i + 1]["value"].strip()
                
                if not human_msg or not gpt_msg:
                    continue
                
                input_ids = tokenizer.encode(human_msg)
                output_ids = tokenizer.encode(gpt_msg)
                
                input_len = len(input_ids)
                output_len = len(output_ids)
                
                if (min_input_len <= input_len <= max_input_len and
                    min_output_len <= output_len <= max_output_len):
                    filtered_data.append((human_msg, output_len))
                    
                    if len(filtered_data) >= num_prompts * 3:
                        break
        
        if len(filtered_data) >= num_prompts * 3:
            break
    
    if len(filtered_data) > num_prompts:
        filtered_data = random.sample(filtered_data, num_prompts)
    
    print(f"  Filtered prompts: {len(filtered_data)}")
    
    if len(filtered_data) == 0:
        raise ValueError("No valid prompts found in dataset. Try adjusting length filters.")
    
    return filtered_data


def benchmark_transformers_throughput(
    model_name: str,
    prompts_with_lens: list[tuple[str, int]],
    batch_size: int = 16,
    max_output_len: int = 512,
    dtype: str = "auto",
    device: str = "cuda:0",
    attn_impl: str = "eager",
    use_compile: bool = False,
    compile_backend: str = "inductor",
    compile_mode: str = "default",
) -> ThroughputResult:
    """Benchmark Transformers throughput with batch processing on real data."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    if use_compile:
        print(f"\n[Transformers + torch.compile] Loading model on {device}...")
        print(f"  compile_backend={compile_backend}, compile_mode={compile_mode}")
    else:
        print(f"\n[Transformers] Loading model on {device}...")
    
    model_kwargs = {
        "torch_dtype": dtype if dtype != "auto" else "auto",
        "device_map": device if device.startswith("cuda") else "auto",
        "attn_implementation": attn_impl,
        "trust_remote_code": True,
    }
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left', trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()
    
    if use_compile:
        print(f"[torch.compile] Compiling with backend={compile_backend}, mode={compile_mode}...")
        compile_kwargs = {"backend": compile_backend}
        if compile_backend == "inductor":
            compile_kwargs["mode"] = compile_mode
        model = torch.compile(model, **compile_kwargs)
    
    # Format prompts with chat template
    formatted_prompts = []
    expected_output_lens = []
    
    for prompt, out_len in prompts_with_lens:
        messages = [{"role": "user", "content": prompt}]
        try:
            formatted = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            formatted = prompt
        formatted_prompts.append(formatted)
        expected_output_lens.append(min(out_len, max_output_len))
    
    # Warmup
    warmup_runs = 5 if use_compile else 2
    print(f"  Warming up ({warmup_runs} runs)...")
    warmup_batch = formatted_prompts[:min(batch_size, len(formatted_prompts))]
    warmup_inputs = tokenizer(
        warmup_batch, return_tensors="pt", padding=True, truncation=True, max_length=2048
    ).to(model.device)
    
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model.generate(
                **warmup_inputs, 
                max_new_tokens=32, 
                do_sample=False, 
                pad_token_id=tokenizer.pad_token_id
            )
    torch.cuda.synchronize()
    
    # Process in batches
    print(f"  Running throughput benchmark ({len(formatted_prompts)} prompts, batch_size={batch_size})...")
    
    device_id = int(device.split(":")[1]) if ":" in device else 0
    
    batch_latencies = []
    all_input_lens = []
    all_output_lens = []
    
    num_batches = (len(formatted_prompts) + batch_size - 1) // batch_size
    
    total_start = time.perf_counter()
    
    for batch_idx in range(num_batches):
        batch_start_idx = batch_idx * batch_size
        batch_end_idx = min(batch_start_idx + batch_size, len(formatted_prompts))
        batch_prompts = formatted_prompts[batch_start_idx:batch_end_idx]
        batch_expected_lens = expected_output_lens[batch_start_idx:batch_end_idx]
        
        batch_max_output = max(batch_expected_lens)
        
        inputs = tokenizer(
            batch_prompts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            max_length=2048,
        ).to(model.device)
        
        batch_input_lens = [
            (inputs.attention_mask[i] == 1).sum().item() 
            for i in range(len(batch_prompts))
        ]
        all_input_lens.extend(batch_input_lens)
        
        torch.cuda.synchronize()
        batch_start = time.perf_counter()
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=batch_max_output,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        
        torch.cuda.synchronize()
        batch_end = time.perf_counter()
        
        batch_latency = batch_end - batch_start
        batch_latencies.append(batch_latency)
        
        for i in range(len(batch_prompts)):
            output_len_i = outputs.shape[1] - inputs.input_ids.shape[1]
            all_output_lens.append(output_len_i)
        
        tokens_in_batch = sum(batch_input_lens) + output_len_i * len(batch_prompts)
        tps = tokens_in_batch / batch_latency if batch_latency > 0 else 0
        
        if (batch_idx + 1) % max(1, num_batches // 10) == 0 or batch_idx == num_batches - 1:
            print(f"    Batch {batch_idx+1}/{num_batches}: {batch_latency:.2f}s, {tps:.0f} tok/s")
    
    total_end = time.perf_counter()
    total_time = total_end - total_start
    
    # Calculate metrics
    total_input_tokens = sum(all_input_lens)
    total_output_tokens = sum(all_output_lens)
    total_tokens = total_input_tokens + total_output_tokens
    
    input_tps = total_input_tokens / total_time
    output_tps = total_output_tokens / total_time
    total_tps = total_tokens / total_time
    requests_per_second = len(formatted_prompts) / total_time
    
    per_sample_latencies = []
    for lat in batch_latencies:
        per_sample_latencies.extend([lat / batch_size * 1000] * batch_size)
    per_sample_latencies = per_sample_latencies[:len(formatted_prompts)]
    
    avg_latency_ms = statistics.mean(per_sample_latencies) if per_sample_latencies else 0
    p50_latency = statistics.median(per_sample_latencies) if per_sample_latencies else 0
    sorted_latencies = sorted(per_sample_latencies)
    p90_idx = int(len(sorted_latencies) * 0.9)
    p99_idx = int(len(sorted_latencies) * 0.99)
    p90_latency = sorted_latencies[min(p90_idx, len(sorted_latencies)-1)] if sorted_latencies else 0
    p99_latency = sorted_latencies[min(p99_idx, len(sorted_latencies)-1)] if sorted_latencies else 0
    
    gpu_name, gpu_memory = get_gpu_info(device_id)
    
    # Build backend label
    if use_compile:
        if compile_backend == "inductor":
            backend_label = f"compile(inductor/{compile_mode},bs={batch_size})"
        else:
            backend_label = f"compile({compile_backend},bs={batch_size})"
    else:
        backend_label = f"transformers(eager,bs={batch_size})"
    
    # Cleanup
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    
    return ThroughputResult(
        backend=backend_label,
        model_name=model_name,
        num_prompts=len(formatted_prompts),
        batch_size=batch_size,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        avg_input_len=total_input_tokens / len(formatted_prompts),
        avg_output_len=total_output_tokens / len(formatted_prompts),
        total_time_s=total_time,
        input_tokens_per_second=input_tps,
        output_tokens_per_second=output_tps,  
        total_tokens_per_second=total_tps,
        requests_per_second=requests_per_second,
        avg_latency_ms=avg_latency_ms,
        p50_latency_ms=p50_latency,
        p90_latency_ms=p90_latency,
        p99_latency_ms=p99_latency,
        gpu_name=gpu_name,
        gpu_memory_gb=gpu_memory,
    )


def print_results(results: list[ThroughputResult]) -> None:
    """Print throughput results."""
    print("\n" + "=" * 130)
    print("THROUGHPUT BENCHMARK RESULTS (ShareGPT Dataset)")
    print("=" * 130)
    
    # Header
    print(f"{'Backend':<45} {'Prompts':<8} {'In Tok':<10} {'Out Tok':<10} {'In TPS':<10} {'Out TPS':<10} {'Total TPS':<12} {'Req/s':<8}")
    print("-" * 130)
    
    for r in results:
        print(f"{r.backend:<45} {r.num_prompts:<8} {r.total_input_tokens:<10} {r.total_output_tokens:<10} "
              f"{r.input_tokens_per_second:,.0f}     {r.output_tokens_per_second:,.0f}     {r.total_tokens_per_second:,.0f}       {r.requests_per_second:.2f}")
    
    print("=" * 130)
    
    # Additional stats
    print("\nLatency Statistics:")
    for r in results:
        print(f"  {r.backend}: Avg={r.avg_latency_ms:.1f}ms  P50={r.p50_latency_ms:.1f}ms  P90={r.p90_latency_ms:.1f}ms  P99={r.p99_latency_ms:.1f}ms")
    
    print("\nToken Statistics:")
    for r in results:
        print(f"  {r.backend}: Avg Input={r.avg_input_len:.0f} tokens  Avg Output={r.avg_output_len:.0f} tokens")
    
    if results:
        print(f"\nGPU: {results[0].gpu_name}")
        print(f"Model: {results[0].model_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark throughput with ShareGPT dataset",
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
        "--dataset", "-D",
        type=str,
        default="benchmark/datasets/ShareGPT_V3_unfiltered_cleaned_split.json",
        help="Path to ShareGPT dataset",
    )
    parser.add_argument(
        "--num-prompts", "-n",
        type=int,
        default=128,
        help="Number of prompts to process (default: 128)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size (default: 16)",
    )
    parser.add_argument(
        "--max-input-len",
        type=int,
        default=1024,
        help="Maximum input length filter (default: 1024)",
    )
    parser.add_argument(
        "--max-output-len",
        type=int,
        default=512,
        help="Maximum output length (default: 512)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["auto", "float16", "bfloat16"],
        default="auto",
        help="Model dtype (default: auto)",
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="cuda:0",
        help="CUDA device (default: cuda:0)",
    )
    parser.add_argument(
        "--attn-impl",
        type=str,
        choices=["eager", "sdpa", "flash_attention_2"],
        default="eager",
        help="Attention implementation for transformers",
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
        "--output", "-o",
        type=str,
        default=None,
        help="Output JSON file for results",
    )
    
    args = parser.parse_args()
    
    # Determine compile modes to run
    if args.compile_mode == "all":
        compile_modes = COMPILE_MODES
    else:
        compile_modes = [args.compile_mode]
    
    print("=" * 130)
    print("LLM4LLM Throughput Benchmark (ShareGPT Dataset)")
    print("=" * 130)
    print(f"Model:            {args.model}")
    print(f"Backend:          {args.backend}")
    print(f"Dataset:          {args.dataset}")
    print(f"Prompts:          {args.num_prompts}")
    print(f"Batch size:       {args.batch_size}")
    print(f"Max input/output: {args.max_input_len}/{args.max_output_len} tokens")
    if args.backend in ["compile", "all"]:
        print(f"Compile backend:  {args.compile_backend}")
        print(f"Compile mode(s):  {', '.join(compile_modes)}")
    print(f"Device:           {args.device}")
    
    # Check dataset exists
    if not Path(args.dataset).exists():
        print(f"\n[ERROR] Dataset not found: {args.dataset}")
        print("Please download ShareGPT dataset to benchmark/datasets/")
        return
    
    # Load tokenizer for dataset filtering
    print("\nLoading tokenizer for dataset filtering...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    
    # Load dataset
    prompts_with_lens = load_sharegpt_dataset(
        args.dataset,
        args.num_prompts,
        tokenizer,
        max_input_len=args.max_input_len,
        max_output_len=args.max_output_len,
    )
    
    del tokenizer
    
    results = []
    
    common_kwargs = dict(
        model_name=args.model,
        prompts_with_lens=prompts_with_lens,
        batch_size=args.batch_size,
        max_output_len=args.max_output_len,
        dtype=args.dtype,
        device=args.device,
        attn_impl=args.attn_impl,
    )
    
    # 1. Eager baseline
    if args.backend in ["transformers", "all"]:
        try:
            result = benchmark_transformers_throughput(
                **common_kwargs,
                use_compile=False,
            )
            results.append(result)
        except Exception as e:
            print(f"[ERROR] Transformers eager benchmark failed: {e}")
            import traceback
            traceback.print_exc()

    # 2. torch.compile
    if args.backend in ["compile", "all"]:
        for mode in compile_modes:
            try:
                result = benchmark_transformers_throughput(
                    **common_kwargs,
                    use_compile=True,
                    compile_backend=args.compile_backend,
                    compile_mode=mode,
                )
                results.append(result)
            except Exception as e:
                backend_label = f"{args.compile_backend}/{mode}"
                print(f"[ERROR] torch.compile ({backend_label}) benchmark failed: {e}")
                import traceback
                traceback.print_exc()
    
    if results:
        print_results(results)
        
        # Save to JSON
        output_path = args.output
        if output_path is None:
            model_short = Path(args.model).name.replace("-", "_")
            output_path = f"benchmark/results/{model_short}_throughput.json"
        
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump([r.to_dict() for r in results], f, indent=2)
        print(f"\nResults saved to: {output_path}")
    else:
        print("\n[ERROR] No benchmark results collected")


if __name__ == "__main__":
    main()
