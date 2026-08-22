"""GPU Hardware Specifications for Performance Analysis.

This module provides hardware specifications for various GPUs to enable
roofline modeling and theoretical performance calculations.

Supported GPUs:
- NVIDIA A100 (PCIE and SXM4 variants)
- NVIDIA A800
- NVIDIA RTX 3090
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import Literal, Optional

import torch


@dataclass
class GPUSpec:
    """GPU hardware specifications."""
    name: str
    
    # Compute throughput (TFLOPS)
    fp16_tflops: float
    fp32_tflops: float
    bf16_tflops: float
    int8_tops: float
    
    # Tensor Core throughput (if available)
    tensor_fp16_tflops: Optional[float] = None
    tensor_bf16_tflops: Optional[float] = None
    
    # Memory specs
    memory_bandwidth_gbps: float = 0.0  # GB/s
    memory_size_gb: float = 0.0
    l2_cache_mb: float = 0.0
    
    # Architecture
    sm_count: int = 0
    cuda_cores: int = 0
    tensor_cores: int = 0
    
    # Generation info
    architecture: str = ""
    compute_capability: tuple[int, int] = (0, 0)


# GPU Specifications Database
GPU_SPECS: dict[str, GPUSpec] = {
    # NVIDIA A100 PCIE 80GB
    "A100-PCIE-80GB": GPUSpec(
        name="NVIDIA A100-PCIE-80GB",
        fp16_tflops=77.97,
        fp32_tflops=19.49,
        bf16_tflops=77.97,
        int8_tops=624.0,
        tensor_fp16_tflops=312.0,
        tensor_bf16_tflops=312.0,
        memory_bandwidth_gbps=1935.0,
        memory_size_gb=80.0,
        l2_cache_mb=40.0,
        sm_count=108,
        cuda_cores=6912,
        tensor_cores=432,
        architecture="Ampere",
        compute_capability=(8, 0),
    ),
    
    # NVIDIA A100 SXM4 80GB
    "A100-SXM4-80GB": GPUSpec(
        name="NVIDIA A100-SXM4-80GB",
        fp16_tflops=77.97,
        fp32_tflops=19.49,
        bf16_tflops=77.97,
        int8_tops=624.0,
        tensor_fp16_tflops=312.0,
        tensor_bf16_tflops=312.0,
        memory_bandwidth_gbps=2039.0,
        memory_size_gb=80.0,
        l2_cache_mb=40.0,
        sm_count=108,
        cuda_cores=6912,
        tensor_cores=432,
        architecture="Ampere",
        compute_capability=(8, 0),
    ),
    
    # NVIDIA A800 80GB (China variant of A100)
    "A800-80GB": GPUSpec(
        name="NVIDIA A800-80GB",
        fp16_tflops=77.97,
        fp32_tflops=19.49,
        bf16_tflops=77.97,
        int8_tops=624.0,
        tensor_fp16_tflops=312.0,
        tensor_bf16_tflops=312.0,
        memory_bandwidth_gbps=2039.0,  # Same as A100 SXM4
        memory_size_gb=80.0,
        l2_cache_mb=40.0,
        sm_count=108,
        cuda_cores=6912,
        tensor_cores=432,
        architecture="Ampere",
        compute_capability=(8, 0),
    ),
    
    # NVIDIA RTX 3090
    "RTX-3090": GPUSpec(
        name="NVIDIA GeForce RTX 3090",
        fp16_tflops=35.58,
        fp32_tflops=35.58,
        bf16_tflops=35.58,
        int8_tops=142.0,
        tensor_fp16_tflops=71.0,  # With sparsity: 142
        tensor_bf16_tflops=71.0,
        memory_bandwidth_gbps=936.0,
        memory_size_gb=24.0,
        l2_cache_mb=6.0,
        sm_count=82,
        cuda_cores=10496,
        tensor_cores=328,
        architecture="Ampere",
        compute_capability=(8, 6),
    ),
}

# Aliases for common naming conventions
GPU_ALIASES: dict[str, str] = {
    # A100 variants
    "NVIDIA A100-PCIE-80GB": "A100-PCIE-80GB",
    "NVIDIA A100 80GB PCIe": "A100-PCIE-80GB",
    "A100 PCIe": "A100-PCIE-80GB",
    "A100-80GB": "A100-SXM4-80GB",  # Default to SXM4 if unspecified
    "NVIDIA A100-SXM4-80GB": "A100-SXM4-80GB",
    "NVIDIA A100 80GB SXM": "A100-SXM4-80GB",
    "A100 SXM": "A100-SXM4-80GB",
    
    # A800 variants
    "NVIDIA A800 80GB PCIe": "A800-80GB",
    "NVIDIA A800-80GB-PCIe": "A800-80GB",
    "A800": "A800-80GB",
    
    # RTX 3090 variants
    "NVIDIA GeForce RTX 3090": "RTX-3090",
    "GeForce RTX 3090": "RTX-3090",
    "RTX 3090": "RTX-3090",
    "3090": "RTX-3090",
}


def get_current_gpu_name(device: int | str = 0) -> str:
    """Get the name of the current CUDA device.
    
    Args:
        device: CUDA device index or device string (e.g., "cuda:0").
        
    Returns:
        GPU name as reported by PyTorch.
    """
    if isinstance(device, str):
        if device.startswith("cuda:"):
            device = int(device.split(":")[1])
        elif device == "cuda":
            device = 0
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    
    return torch.cuda.get_device_name(device)


def normalize_gpu_name(gpu_name: str) -> str:
    """Normalize a GPU name to match our specs database.
    
    Args:
        gpu_name: Raw GPU name from the system.
        
    Returns:
        Normalized name matching GPU_SPECS keys.
    """
    # Check direct alias first
    if gpu_name in GPU_ALIASES:
        return GPU_ALIASES[gpu_name]
    
    # Try to match patterns
    name_lower = gpu_name.lower()
    
    # A100 detection
    if "a100" in name_lower:
        if "pcie" in name_lower or "pci" in name_lower:
            return "A100-PCIE-80GB"
        elif "sxm" in name_lower:
            return "A100-SXM4-80GB"
        else:
            # Default to SXM4 variant
            return "A100-SXM4-80GB"
    
    # A800 detection
    if "a800" in name_lower:
        return "A800-80GB"
    
    # RTX 3090 detection
    if "3090" in name_lower:
        return "RTX-3090"
    
    # No match found
    return gpu_name


def get_gpu_spec(device: int | str = 0) -> GPUSpec | None:
    """Get GPU specifications for the specified device.
    
    Args:
        device: CUDA device index or device string.
        
    Returns:
        GPUSpec object if the GPU is recognized, None otherwise.
    """
    try:
        gpu_name = get_current_gpu_name(device)
        normalized = normalize_gpu_name(gpu_name)
        return GPU_SPECS.get(normalized)
    except Exception:
        return None


@dataclass
class RooflineResult:
    """Result of roofline analysis."""
    theoretical_time_us: float
    achieved_time_us: float | None
    efficiency: float | None  # achieved / theoretical
    
    arithmetic_intensity: float  # FLOP/byte
    ridge_point: float  # FLOP/byte at which compute = memory bound
    
    bound: Literal["compute", "memory"]
    
    peak_compute_tflops: float
    peak_memory_bw_gbps: float
    
    # Detailed breakdown
    total_flops: int
    total_memory_bytes: int
    
    def optimization_headroom(self) -> float | None:
        """Calculate remaining optimization headroom as percentage."""
        if self.efficiency is None:
            return None
        return (1.0 - self.efficiency) * 100.0


def compute_roofline(
    flops: int,
    memory_bytes: int,
    gpu_spec: GPUSpec,
    dtype: str = "bf16",
    use_tensor_cores: bool = True,
    achieved_time_us: float | None = None,
) -> RooflineResult:
    """Compute roofline analysis for a kernel.
    
    Args:
        flops: Total floating-point operations.
        memory_bytes: Total memory traffic in bytes.
        gpu_spec: GPU specifications.
        dtype: Data type (fp16, bf16, fp32).
        use_tensor_cores: Whether tensor cores are used.
        achieved_time_us: Optional achieved runtime in microseconds.
        
    Returns:
        RooflineResult with theoretical bounds and efficiency.
    """
    # Get peak compute based on dtype and tensor core usage
    if dtype == "fp32":
        peak_tflops = gpu_spec.fp32_tflops
    elif dtype == "fp16":
        if use_tensor_cores and gpu_spec.tensor_fp16_tflops:
            peak_tflops = gpu_spec.tensor_fp16_tflops
        else:
            peak_tflops = gpu_spec.fp16_tflops
    elif dtype == "bf16":
        if use_tensor_cores and gpu_spec.tensor_bf16_tflops:
            peak_tflops = gpu_spec.tensor_bf16_tflops
        else:
            peak_tflops = gpu_spec.bf16_tflops
    else:
        peak_tflops = gpu_spec.fp16_tflops
    
    peak_bw_gbps = gpu_spec.memory_bandwidth_gbps
    
    # Compute arithmetic intensity (FLOP/byte)
    arithmetic_intensity = flops / memory_bytes if memory_bytes > 0 else float("inf")
    
    # Ridge point: where compute and memory lines intersect
    # peak_tflops / (peak_bw_gbps) = FLOP/byte at ridge
    ridge_point = (peak_tflops * 1e12) / (peak_bw_gbps * 1e9)
    
    # Determine if compute or memory bound
    if arithmetic_intensity >= ridge_point:
        bound = "compute"
        # Time limited by compute
        theoretical_time_s = flops / (peak_tflops * 1e12)
    else:
        bound = "memory"
        # Time limited by memory bandwidth
        theoretical_time_s = memory_bytes / (peak_bw_gbps * 1e9)
    
    theoretical_time_us = theoretical_time_s * 1e6
    
    # Calculate efficiency if achieved time is provided
    efficiency = None
    if achieved_time_us is not None and achieved_time_us > 0:
        efficiency = theoretical_time_us / achieved_time_us
        efficiency = min(efficiency, 1.0)  # Cap at 100%
    
    return RooflineResult(
        theoretical_time_us=theoretical_time_us,
        achieved_time_us=achieved_time_us,
        efficiency=efficiency,
        arithmetic_intensity=arithmetic_intensity,
        ridge_point=ridge_point,
        bound=bound,
        peak_compute_tflops=peak_tflops,
        peak_memory_bw_gbps=peak_bw_gbps,
        total_flops=flops,
        total_memory_bytes=memory_bytes,
    )


def theoretical_time(
    flops: int,
    memory_bytes: int,
    gpu_spec: GPUSpec,
    dtype: str = "bf16",
    use_tensor_cores: bool = True,
) -> float:
    """Calculate theoretical minimum execution time.
    
    Args:
        flops: Total floating-point operations.
        memory_bytes: Total memory traffic in bytes.
        gpu_spec: GPU specifications.
        dtype: Data type.
        use_tensor_cores: Whether tensor cores are used.
        
    Returns:
        Theoretical time in microseconds.
    """
    result = compute_roofline(
        flops=flops,
        memory_bytes=memory_bytes,
        gpu_spec=gpu_spec,
        dtype=dtype,
        use_tensor_cores=use_tensor_cores,
    )
    return result.theoretical_time_us


def list_supported_gpus() -> list[str]:
    """List all supported GPU models."""
    return list(GPU_SPECS.keys())


def print_gpu_spec(spec: GPUSpec) -> None:
    """Print GPU specifications in a readable format."""
    print(f"GPU: {spec.name}")
    print(f"  Architecture: {spec.architecture} (SM {spec.compute_capability[0]}.{spec.compute_capability[1]})")
    print(f"  SMs: {spec.sm_count}, CUDA Cores: {spec.cuda_cores}, Tensor Cores: {spec.tensor_cores}")
    print(f"  Memory: {spec.memory_size_gb} GB @ {spec.memory_bandwidth_gbps} GB/s")
    print(f"  L2 Cache: {spec.l2_cache_mb} MB")
    print(f"  FP32: {spec.fp32_tflops} TFLOPS")
    print(f"  FP16: {spec.fp16_tflops} TFLOPS (Tensor: {spec.tensor_fp16_tflops})")
    print(f"  BF16: {spec.bf16_tflops} TFLOPS (Tensor: {spec.tensor_bf16_tflops})")


if __name__ == "__main__":
    # Demo: print current GPU spec
    print("Supported GPUs:")
    for gpu_name in list_supported_gpus():
        print(f"  - {gpu_name}")
    
    print()
    
    if torch.cuda.is_available():
        gpu_name = get_current_gpu_name()
        print(f"Current GPU: {gpu_name}")
        
        spec = get_gpu_spec()
        if spec:
            print()
            print_gpu_spec(spec)
            
            # Example roofline analysis
            print()
            print("Example Roofline Analysis (Qwen2MLP-like):")
            print("  FLOPs: 17,596,416")
            print("  Memory: 43,982,848 bytes")
            
            roofline = compute_roofline(
                flops=17_596_416,
                memory_bytes=43_982_848,
                gpu_spec=spec,
                dtype="bf16",
                achieved_time_us=250.0,  # Example achieved time
            )
            
            print(f"  Arithmetic Intensity: {roofline.arithmetic_intensity:.2f} FLOP/byte")
            print(f"  Ridge Point: {roofline.ridge_point:.2f} FLOP/byte")
            print(f"  Bound: {roofline.bound}")
            print(f"  Theoretical Time: {roofline.theoretical_time_us:.2f} µs")
            print(f"  Achieved Time: {roofline.achieved_time_us:.2f} µs")
            print(f"  Efficiency: {roofline.efficiency:.1%}")
            print(f"  Headroom: {roofline.optimization_headroom():.1f}%")
        else:
            print(f"  (GPU not in database, normalized: {normalize_gpu_name(gpu_name)})")
