#!/usr/bin/env python3
"""Empirical GPU Benchmark for Speed-of-Light (SOL) Calibration.

This script measures the actual achievable compute and memory bandwidth
of the current GPU via micro-benchmarks, saving calibration data for
use in theoretical performance estimation.

Usage:
    python sol_benchmark.py --calibrate
    python sol_benchmark.py --show
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F


# Default cache directory for calibration data
CACHE_DIR = Path.home() / ".cache" / "llm4llm"


@dataclass
class CalibratedGPUSpec:
    """Empirically measured GPU performance specifications."""
    
    gpu_name: str
    
    # Compute throughput (TFLOPS) - empirically measured via GEMM
    empirical_fp32_tflops: float
    empirical_fp16_tflops: float
    empirical_bf16_tflops: float
    
    # TF32 TFLOPS (Tensor Cores with FP32 inputs, TF32 compute)
    # This is what cuDNN Conv uses by default on Ampere+
    empirical_tf32_tflops: float = 0.0
    
    # Conv2d TFLOPS (cuDNN uses TF32 by default)
    empirical_conv_tflops: float = 0.0
    
    # Conv3d TFLOPS (cuDNN uses TF32 by default)
    empirical_conv3d_tflops: float = 0.0
    
    # ConvTranspose2d TFLOPS (much lower than Conv2d due to scatter pattern)
    empirical_conv_transpose_tflops: float = 0.0
    
    # ConvTranspose3d TFLOPS
    empirical_conv_transpose3d_tflops: float = 0.0
    
    # Memory bandwidth (GB/s) - empirically measured via copy
    empirical_memory_bw_gbps: float = 0.0
    
    # Calibration metadata
    calibration_timestamp: str = ""
    torch_version: str = ""
    cuda_version: str = ""
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict) -> "CalibratedGPUSpec":
        return cls(**data)
    
    def save(self, path: Path | None = None) -> Path:
        """Save calibration to JSON file."""
        if path is None:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = self.gpu_name.replace(" ", "_").replace("/", "_")
            path = CACHE_DIR / f"gpu_calibration_{safe_name}.json"
        
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path
    
    @classmethod
    def load(cls, path: Path) -> "CalibratedGPUSpec":
        """Load calibration from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    @classmethod
    def load_for_current_gpu(cls, device: int = 0) -> "CalibratedGPUSpec | None":
        """Load calibration for the current GPU if available."""
        if not torch.cuda.is_available():
            return None
        
        gpu_name = torch.cuda.get_device_name(device)
        safe_name = gpu_name.replace(" ", "_").replace("/", "_")
        path = CACHE_DIR / f"gpu_calibration_{safe_name}.json"
        
        if path.exists():
            return cls.load(path)
        return None


def benchmark_gemm(
    dtype: torch.dtype,
    sizes: list[int] | None = None,
    warmup_iters: int = 10,
    bench_iters: int = 50,
    device: int = 0,
) -> float:
    """Benchmark GEMM to measure peak compute TFLOPS.
    
    Args:
        dtype: Data type (torch.float32, torch.float16, torch.bfloat16)
        sizes: List of matrix sizes to try
        warmup_iters: Warmup iterations
        bench_iters: Benchmark iterations
        device: CUDA device index
        
    Returns:
        Peak achieved TFLOPS
    """
    if sizes is None:
        sizes = [512, 1024, 2048, 4096, 6144, 8192]
    
    cuda_device = torch.device(f"cuda:{device}")
    peak_tflops = 0.0
    
    for size in sizes:
        try:
            # Create matrices
            A = torch.randn(size, size, dtype=dtype, device=cuda_device)
            B = torch.randn(size, size, dtype=dtype, device=cuda_device)
            
            # Warmup
            for _ in range(warmup_iters):
                C = torch.matmul(A, B)
            torch.cuda.synchronize()
            
            # Benchmark
            start_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
            end_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
            
            for i in range(bench_iters):
                start_events[i].record()
                C = torch.matmul(A, B)
                end_events[i].record()
            
            torch.cuda.synchronize()
            
            # Calculate average time
            times_ms = [start_events[i].elapsed_time(end_events[i]) for i in range(bench_iters)]
            avg_time_ms = sum(times_ms) / len(times_ms)
            
            # Calculate TFLOPS
            # GEMM FLOPs = 2 * M * N * K (multiply-accumulate)
            flops = 2 * size * size * size
            tflops = (flops / 1e12) / (avg_time_ms / 1000)
            
            peak_tflops = max(peak_tflops, tflops)
            
            # Free memory
            del A, B, C
            torch.cuda.empty_cache()
            
        except RuntimeError as e:
            # Out of memory, skip this size
            print(f"  Size {size}: OOM, skipping")
            torch.cuda.empty_cache()
            continue
    
    return peak_tflops


def benchmark_memory_bandwidth(
    warmup_iters: int = 10,
    bench_iters: int = 100,
    device: int = 0,
) -> float:
    """Benchmark memory bandwidth via tensor copy.
    
    Returns:
        Peak achieved memory bandwidth in GB/s
    """
    cuda_device = torch.device(f"cuda:{device}")
    
    # Use large tensor for accurate measurement
    # Try 1GB, 512MB, 256MB, 128MB
    tensor_sizes_mb = [1024, 512, 256, 128]
    peak_bw_gbps = 0.0
    
    for size_mb in tensor_sizes_mb:
        try:
            num_elements = (size_mb * 1024 * 1024) // 4  # FP32 = 4 bytes
            src = torch.randn(num_elements, dtype=torch.float32, device=cuda_device)
            
            # Warmup
            for _ in range(warmup_iters):
                dst = src.clone()
            torch.cuda.synchronize()
            
            # Benchmark
            start_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
            end_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
            
            for i in range(bench_iters):
                start_events[i].record()
                dst = src.clone()
                end_events[i].record()
            
            torch.cuda.synchronize()
            
            # Calculate average time
            times_ms = [start_events[i].elapsed_time(end_events[i]) for i in range(bench_iters)]
            avg_time_ms = sum(times_ms) / len(times_ms)
            
            # Calculate bandwidth
            # Copy reads and writes: 2 * size_bytes
            bytes_transferred = 2 * num_elements * 4
            bw_gbps = (bytes_transferred / 1e9) / (avg_time_ms / 1000)
            
            peak_bw_gbps = max(peak_bw_gbps, bw_gbps)
            
            # Free memory
            del src, dst
            torch.cuda.empty_cache()
            break  # Use largest size that fits
            
        except RuntimeError:
            torch.cuda.empty_cache()
            continue
    
    return peak_bw_gbps


def benchmark_conv2d(
    batch_size: int = 64,
    in_channels: int = 64,
    out_channels: int = 128,
    height: int = 128,
    kernel_size: int = 3,
    warmup_iters: int = 10,
    bench_iters: int = 50,
    device: int = 0,
) -> float:
    """Benchmark Conv2d to measure cuDNN TFLOPS (uses TF32 by default).
    
    Returns:
        Peak achieved TFLOPS
    """
    import torch.nn as nn
    cuda_device = torch.device(f"cuda:{device}")
    
    # Create conv layer and input
    conv = nn.Conv2d(in_channels, out_channels, kernel_size, bias=False).to(cuda_device)
    x = torch.randn(batch_size, in_channels, height, height, device=cuda_device)
    
    # Output shape
    h_out = height - kernel_size + 1
    
    # FLOPs for Conv2d
    # 2 * batch * out_channels * H_out * W_out * kernel_size^2 * in_channels
    flops = 2 * batch_size * out_channels * h_out * h_out * (kernel_size ** 2) * in_channels
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = conv(x)
    torch.cuda.synchronize()
    
    # Benchmark
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
    
    with torch.no_grad():
        for i in range(bench_iters):
            start_events[i].record()
            _ = conv(x)
            end_events[i].record()
    
    torch.cuda.synchronize()
    
    # Calculate average time
    times_ms = [start_events[i].elapsed_time(end_events[i]) for i in range(bench_iters)]
    avg_time_ms = sum(times_ms) / len(times_ms)
    
    tflops = (flops / 1e12) / (avg_time_ms / 1000)
    
    del conv, x
    torch.cuda.empty_cache()
    
    return tflops


def benchmark_conv3d(
    batch_size: int = 16,
    in_channels: int = 64,
    out_channels: int = 128,
    depth: int = 32,
    height: int = 32,
    width: int = 32,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    warmup_iters: int = 10,
    bench_iters: int = 50,
    device: int = 0,
) -> float:
    """Benchmark Conv3d to measure cuDNN TFLOPS.
    
    Returns:
        Peak achieved TFLOPS
    """
    import torch.nn as nn
    cuda_device = torch.device(f"cuda:{device}")
    
    # Create conv layer and input
    conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False).to(cuda_device)
    x = torch.randn(batch_size, in_channels, depth, height, width, device=cuda_device)
    
    # Calculate FLOPs: 2 * N * K * (D*H*W) * C * (R*S*T)
    # Output spatial dims
    d_out = depth + 2*padding - (kernel_size-1) - 1 + 1 
    h_out = height + 2*padding - (kernel_size-1) - 1 + 1
    w_out = width + 2*padding - (kernel_size-1) - 1 + 1
    
    flops = 2 * batch_size * out_channels * d_out * h_out * w_out * in_channels * (kernel_size**3)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = conv(x)
    torch.cuda.synchronize()
    
    # Benchmark
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
    
    with torch.no_grad():
        for i in range(bench_iters):
            start_events[i].record()
            _ = conv(x)
            end_events[i].record()
    
    torch.cuda.synchronize()
    
    # Calculate average time
    times_ms = [start_events[i].elapsed_time(end_events[i]) for i in range(bench_iters)]
    avg_time_ms = sum(times_ms) / len(times_ms)
    
    tflops = (flops / 1e12) / (avg_time_ms / 1000)
    
    del conv, x
    torch.cuda.empty_cache()
    
    return tflops


def benchmark_conv_transpose2d(
    batch_size: int = 128,
    in_channels: int = 64,  # Increased from 32
    out_channels: int = 128, # Increased from 64
    height: int = 64,       # Increased from 32
    kernel_size: int = 3,
    stride: int = 2,
    padding: int = 1,
    warmup_iters: int = 10,
    bench_iters: int = 50,
    device: int = 0,
) -> float:
    """Benchmark ConvTranspose2d to measure cuDNN TFLOPS.
    
    Note: ConvTranspose2d is much slower than Conv2d due to scatter access pattern.
    
    Returns:
        Peak achieved TFLOPS
    """
    import torch.nn as nn
    cuda_device = torch.device(f"cuda:{device}")
    
    # Create conv transpose layer and input
    conv_t = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, 
                                 stride=stride, padding=padding, bias=False).to(cuda_device)
    x = torch.randn(batch_size, in_channels, height, height, device=cuda_device)
    
    # FLOPs for ConvTranspose2d
    # Similar to Conv2d but based on input spatial size
    flops = 2 * batch_size * in_channels * height * height * out_channels * (kernel_size ** 2)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = conv_t(x)
    torch.cuda.synchronize()
    
    # Benchmark
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
    
    with torch.no_grad():
        for i in range(bench_iters):
            start_events[i].record()
            _ = conv_t(x)
            end_events[i].record()
    
    torch.cuda.synchronize()
    
    # Calculate average time
    times_ms = [start_events[i].elapsed_time(end_events[i]) for i in range(bench_iters)]
    avg_time_ms = sum(times_ms) / len(times_ms)
    
    tflops = (flops / 1e12) / (avg_time_ms / 1000)
    
    del conv_t, x
    torch.cuda.empty_cache()
    
    return tflops


def benchmark_conv_transpose3d(
    batch_size: int = 8,
    in_channels: int = 64,
    out_channels: int = 128,
    depth: int = 16,
    height: int = 16,
    width: int = 16,
    kernel_size: int = 3,
    stride: int = 2,
    padding: int = 1,
    warmup_iters: int = 10,
    bench_iters: int = 50,
    device: int = 0,
) -> float:
    """Benchmark ConvTranspose3d to measure cuDNN TFLOPS.
    
    Returns:
        Peak achieved TFLOPS
    """
    import torch.nn as nn
    cuda_device = torch.device(f"cuda:{device}")
    
    # Create conv transpose layer and input
    conv_t = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, 
                                stride=stride, padding=padding, bias=False).to(cuda_device)
    x = torch.randn(batch_size, in_channels, depth, height, width, device=cuda_device)
    
    # Calculate FLOPs: 2 * batch * in_c * in_spatial * kernel^3 * (out_c // groups)
    flops = 2 * batch_size * in_channels * depth * height * width * (kernel_size**3) * out_channels
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = conv_t(x)
    torch.cuda.synchronize()
    
    # Benchmark
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(bench_iters)]
    
    with torch.no_grad():
        for i in range(bench_iters):
            start_events[i].record()
            _ = conv_t(x)
            end_events[i].record()
    
    torch.cuda.synchronize()
    
    # Calculate average time
    times_ms = [start_events[i].elapsed_time(end_events[i]) for i in range(bench_iters)]
    avg_time_ms = sum(times_ms) / len(times_ms)
    
    tflops = (flops / 1e12) / (avg_time_ms / 1000)
    
    del conv_t, x
    torch.cuda.empty_cache()
    
    return tflops


def run_calibration(device: int = 0, verbose: bool = True) -> CalibratedGPUSpec:
    """Run full GPU calibration benchmark.
    
    Args:
        device: CUDA device index
        verbose: Print progress
        
    Returns:
        CalibratedGPUSpec with measured values
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    
    gpu_name = torch.cuda.get_device_name(device)
    
    if verbose:
        print("=" * 60)
        print(f"GPU Calibration Benchmark")
        print("=" * 60)
        print(f"GPU: {gpu_name}")
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA: {torch.version.cuda}")
        print()
    
    # FP32 GEMM (no TF32)
    if verbose:
        print("Benchmarking FP32 GEMM...")
    # Temporarily disable TF32 for pure FP32 measurement
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    fp32_tflops = benchmark_gemm(torch.float32, device=device)
    torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
    if verbose:
        print(f"  Peak FP32: {fp32_tflops:.2f} TFLOPS")
    
    # TF32 GEMM (enable TF32 for Tensor Cores)
    if verbose:
        print("Benchmarking TF32 GEMM (Tensor Cores)...")
    torch.backends.cuda.matmul.allow_tf32 = True
    tf32_tflops = benchmark_gemm(torch.float32, device=device)
    torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
    if verbose:
        print(f"  Peak TF32: {tf32_tflops:.2f} TFLOPS")
    
    # FP16 GEMM
    if verbose:
        print("Benchmarking FP16 GEMM...")
    fp16_tflops = benchmark_gemm(torch.float16, device=device)
    if verbose:
        print(f"  Peak FP16: {fp16_tflops:.2f} TFLOPS")
    
    # BF16 GEMM
    if verbose:
        print("Benchmarking BF16 GEMM...")
    bf16_tflops = benchmark_gemm(torch.bfloat16, device=device)
    if verbose:
        print(f"  Peak BF16: {bf16_tflops:.2f} TFLOPS")
    
    # Conv2d (cuDNN uses TF32 by default)
    if verbose:
        print("Benchmarking Conv2d (cuDNN)...")
    conv_tflops = benchmark_conv2d(device=device)
    if verbose:
        print(f"  Peak Conv2d: {conv_tflops:.2f} TFLOPS")
    
    # Conv3d
    if verbose:
        print("Benchmarking Conv3d (cuDNN)...")
    conv3d_tflops = benchmark_conv3d(device=device)
    if verbose:
        print(f"  Peak Conv3d: {conv3d_tflops:.2f} TFLOPS")
    
    # ConvTranspose2d (much slower than Conv2d due to scatter pattern)
    if verbose:
        print("Benchmarking ConvTranspose2d (cuDNN)...")
    conv_transpose_tflops = benchmark_conv_transpose2d(device=device)
    if verbose:
        print(f"  Peak ConvTranspose2d: {conv_transpose_tflops:.2f} TFLOPS")
    
    # ConvTranspose3d
    if verbose:
        print("Benchmarking ConvTranspose3d (cuDNN)...")
    conv_transpose3d_tflops = benchmark_conv_transpose3d(device=device)
    if verbose:
        print(f"  Peak ConvTranspose3d: {conv_transpose3d_tflops:.2f} TFLOPS")
    
    # Memory bandwidth
    if verbose:
        print("Benchmarking memory bandwidth...")
    mem_bw_gbps = benchmark_memory_bandwidth(device=device)
    if verbose:
        print(f"  Peak BW: {mem_bw_gbps:.1f} GB/s")
    
    # Create calibration spec
    spec = CalibratedGPUSpec(
        gpu_name=gpu_name,
        empirical_fp32_tflops=round(fp32_tflops, 2),
        empirical_fp16_tflops=round(fp16_tflops, 2),
        empirical_bf16_tflops=round(bf16_tflops, 2),
        empirical_tf32_tflops=round(tf32_tflops, 2),
        empirical_conv_tflops=round(conv_tflops, 2),
        empirical_conv3d_tflops=round(conv3d_tflops, 2),
        empirical_conv_transpose_tflops=round(conv_transpose_tflops, 2),
        empirical_conv_transpose3d_tflops=round(conv_transpose3d_tflops, 2),
        empirical_memory_bw_gbps=round(mem_bw_gbps, 1),
        calibration_timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda or "unknown",
    )
    
    if verbose:
        print()
        print("Calibration complete!")
    
    return spec


def main():
    parser = argparse.ArgumentParser(description="GPU Calibration Benchmark")
    parser.add_argument("--calibrate", action="store_true", help="Run calibration and save")
    parser.add_argument("--show", action="store_true", help="Show existing calibration")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    
    args = parser.parse_args()
    
    if args.show:
        spec = CalibratedGPUSpec.load_for_current_gpu(args.device)
        if spec:
            print("Loaded calibration:")
            print(json.dumps(spec.to_dict(), indent=2))
        else:
            print("No calibration found. Run with --calibrate first.")
        return
    
    if args.calibrate:
        spec = run_calibration(device=args.device, verbose=True)
        output_path = Path(args.output) if args.output else None
        saved_path = spec.save(output_path)
        print(f"\nSaved calibration to: {saved_path}")
        return
    
    # Default: show help
    parser.print_help()


if __name__ == "__main__":
    main()
