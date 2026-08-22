"""Theoretical Performance Analyzer for GPU Kernels.

This module computes theoretical performance bounds for common operations:
- FLOPs calculation (compute-bound analysis)
- Memory traffic calculation (memory-bound analysis)
- Roofline modeling integration

Supports common LLM operations:
- Linear / MatMul
- MLP (gate-up-down with SiLU)
- Attention (QKV projection, softmax, output)
- LayerNorm / RMSNorm
- Activation functions
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from llm4llm.optimizer.hardware_specs import (
    GPUSpec,
    RooflineResult,
    compute_roofline,
    get_gpu_spec,
)


# Bytes per element for different dtypes
DTYPE_BYTES = {
    "torch.float32": 4,
    "torch.float16": 2,
    "torch.bfloat16": 2,
    "torch.int8": 1,
    "torch.int32": 4,
    "torch.int64": 8,
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
}


@dataclass
class PerfAnalysis:
    """Performance analysis result for a kernel.
    
    Attributes:
        total_flops: Total floating-point operations.
        memory_read_bytes: Total bytes read from memory.
        memory_write_bytes: Total bytes written to memory.
        arithmetic_intensity: FLOP/byte ratio.
        roofline_bound: Whether compute or memory bound.
        theoretical_time_us: Theoretical minimum time in microseconds.
        achieved_time_us: Optional achieved time for efficiency calculation.
        efficiency: Ratio of theoretical to achieved (0-1).
    """
    total_flops: int
    memory_read_bytes: int
    memory_write_bytes: int
    
    arithmetic_intensity: float = 0.0
    roofline_bound: Literal["compute", "memory"] = "memory"
    theoretical_time_us: float = 0.0
    
    achieved_time_us: float | None = None
    efficiency: float | None = None
    
    # Hardware context
    gpu_name: str = ""
    dtype: str = "torch.bfloat16"
    
    @property
    def total_memory_bytes(self) -> int:
        return self.memory_read_bytes + self.memory_write_bytes
    
    def optimization_headroom(self) -> float | None:
        """Calculate remaining optimization headroom as percentage."""
        if self.efficiency is None:
            return None
        return (1.0 - self.efficiency) * 100.0
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "total_flops": self.total_flops,
            "memory_read_bytes": self.memory_read_bytes,
            "memory_write_bytes": self.memory_write_bytes,
            "total_memory_bytes": self.total_memory_bytes,
            "arithmetic_intensity": round(self.arithmetic_intensity, 4),
            "roofline_bound": self.roofline_bound,
            "theoretical_time_us": round(self.theoretical_time_us, 3),
            "achieved_time_us": round(self.achieved_time_us, 3) if self.achieved_time_us else None,
            "efficiency": round(self.efficiency, 4) if self.efficiency else None,
            "optimization_headroom_pct": round(self.optimization_headroom(), 2) if self.efficiency else None,
            "gpu": self.gpu_name,
            "dtype": self.dtype,
        }


class KernelPerfAnalyzer:
    """Analyze theoretical performance bounds for GPU kernels.
    
    Computes FLOPs, memory traffic, and roofline analysis for common
    LLM operations to guide optimization strategies.
    
    Example:
        >>> analyzer = KernelPerfAnalyzer()
        >>> result = analyzer.analyze_mlp(batch=1, seq=512, hidden=896, intermediate=4864)
        >>> print(f"Bound: {result.roofline_bound}, Efficiency: {result.efficiency}")
    """
    
    def __init__(self, gpu_spec: GPUSpec | None = None, device: int = 0):
        """Initialize the analyzer.
        
        Args:
            gpu_spec: GPU specifications. Auto-detected if None.
            device: CUDA device index for auto-detection.
        """
        self.gpu_spec = gpu_spec or get_gpu_spec(device)
    
    # =========================================================================
    # Linear / MatMul Operations
    # =========================================================================
    
    def compute_linear_flops(
        self,
        batch: int,
        seq: int,
        in_features: int,
        out_features: int,
        has_bias: bool = False,
    ) -> int:
        """Compute FLOPs for a Linear layer.
        
        Linear: Y = X @ W^T + b
        FLOPs = 2 * B * S * in * out (multiply-add)
        """
        # Multiply-accumulate: 2 ops per element
        flops = 2 * batch * seq * in_features * out_features
        if has_bias:
            flops += batch * seq * out_features
        return flops
    
    def compute_linear_memory(
        self,
        batch: int,
        seq: int,
        in_features: int,
        out_features: int,
        dtype: str = "torch.bfloat16",
        has_bias: bool = False,
    ) -> tuple[int, int]:
        """Compute memory traffic for a Linear layer.
        
        Returns:
            (read_bytes, write_bytes)
        """
        bytes_per_elem = DTYPE_BYTES.get(dtype, 2)
        
        # Read: input X + weight W (+ bias if present)
        input_bytes = batch * seq * in_features * bytes_per_elem
        weight_bytes = in_features * out_features * bytes_per_elem
        bias_bytes = out_features * bytes_per_elem if has_bias else 0
        read_bytes = input_bytes + weight_bytes + bias_bytes
        
        # Write: output Y
        write_bytes = batch * seq * out_features * bytes_per_elem
        
        return read_bytes, write_bytes
    
    def analyze_linear(
        self,
        batch: int,
        seq: int,
        in_features: int,
        out_features: int,
        dtype: str = "torch.bfloat16",
        has_bias: bool = False,
        achieved_time_us: float | None = None,
    ) -> PerfAnalysis:
        """Analyze a Linear layer."""
        flops = self.compute_linear_flops(batch, seq, in_features, out_features, has_bias)
        read_bytes, write_bytes = self.compute_linear_memory(
            batch, seq, in_features, out_features, dtype, has_bias
        )
        
        return self._create_analysis(flops, read_bytes, write_bytes, dtype, achieved_time_us)
    
    # =========================================================================
    # MLP Operations (LLM style: gate-up-down with SiLU)
    # =========================================================================
    
    def compute_mlp_flops(
        self,
        batch: int,
        seq: int,
        hidden_size: int,
        intermediate_size: int,
    ) -> int:
        """Compute FLOPs for an LLM MLP block.
        
        MLP structure:
        - gate_proj: X @ W_gate (hidden -> intermediate)
        - up_proj: X @ W_up (hidden -> intermediate)
        - SiLU activation on gate output
        - element-wise multiply: gate * up
        - down_proj: result @ W_down (intermediate -> hidden)
        
        Total: 3 matmuls + 1 activation + 1 mul
        """
        n_tokens = batch * seq
        
        # Gate projection: 2 * n * hidden * intermediate
        gate_flops = 2 * n_tokens * hidden_size * intermediate_size
        
        # Up projection: 2 * n * hidden * intermediate
        up_flops = 2 * n_tokens * hidden_size * intermediate_size
        
        # SiLU: sigmoid(x) * x = 4 ops per element (estimate)
        silu_flops = 4 * n_tokens * intermediate_size
        
        # Element-wise multiply: n * intermediate
        mul_flops = n_tokens * intermediate_size
        
        # Down projection: 2 * n * intermediate * hidden
        down_flops = 2 * n_tokens * intermediate_size * hidden_size
        
        return gate_flops + up_flops + silu_flops + mul_flops + down_flops
    
    def compute_mlp_memory(
        self,
        batch: int,
        seq: int,
        hidden_size: int,
        intermediate_size: int,
        dtype: str = "torch.bfloat16",
    ) -> tuple[int, int]:
        """Compute memory traffic for an LLM MLP block."""
        bytes_per_elem = DTYPE_BYTES.get(dtype, 2)
        n_tokens = batch * seq
        
        # Read:
        # - Input: n * hidden
        # - gate_proj weight: hidden * intermediate
        # - up_proj weight: hidden * intermediate
        # - down_proj weight: intermediate * hidden
        input_bytes = n_tokens * hidden_size * bytes_per_elem
        gate_weight = hidden_size * intermediate_size * bytes_per_elem
        up_weight = hidden_size * intermediate_size * bytes_per_elem
        down_weight = intermediate_size * hidden_size * bytes_per_elem
        
        read_bytes = input_bytes + gate_weight + up_weight + down_weight
        
        # Write: output (same size as input)
        write_bytes = n_tokens * hidden_size * bytes_per_elem
        
        # Note: intermediate activations are kept in registers/L2 ideally
        # If fused kernel, we don't count intermediate writes
        
        return read_bytes, write_bytes
    
    def analyze_mlp(
        self,
        batch: int,
        seq: int,
        hidden_size: int,
        intermediate_size: int,
        dtype: str = "torch.bfloat16",
        achieved_time_us: float | None = None,
    ) -> PerfAnalysis:
        """Analyze an LLM MLP block."""
        flops = self.compute_mlp_flops(batch, seq, hidden_size, intermediate_size)
        read_bytes, write_bytes = self.compute_mlp_memory(
            batch, seq, hidden_size, intermediate_size, dtype
        )
        
        return self._create_analysis(flops, read_bytes, write_bytes, dtype, achieved_time_us)
    
    # =========================================================================
    # Attention Operations
    # =========================================================================
    
    def compute_attention_flops(
        self,
        batch: int,
        seq_len: int,
        num_heads: int,
        head_dim: int,
        kv_seq_len: int | None = None,
    ) -> int:
        """Compute FLOPs for multi-head attention.
        
        Attention: softmax(Q @ K^T / sqrt(d)) @ V
        """
        if kv_seq_len is None:
            kv_seq_len = seq_len
        
        # Q @ K^T: 2 * B * H * S * S_kv * d
        qk_flops = 2 * batch * num_heads * seq_len * kv_seq_len * head_dim
        
        # Softmax: ~5 ops per element (exp, sum, div, etc.)
        softmax_flops = 5 * batch * num_heads * seq_len * kv_seq_len
        
        # Attention @ V: 2 * B * H * S * S_kv * d
        av_flops = 2 * batch * num_heads * seq_len * kv_seq_len * head_dim
        
        return qk_flops + softmax_flops + av_flops
    
    def compute_attention_memory(
        self,
        batch: int,
        seq_len: int,
        num_heads: int,
        head_dim: int,
        kv_seq_len: int | None = None,
        dtype: str = "torch.bfloat16",
    ) -> tuple[int, int]:
        """Compute memory traffic for attention (excluding QKV projection)."""
        if kv_seq_len is None:
            kv_seq_len = seq_len
        
        bytes_per_elem = DTYPE_BYTES.get(dtype, 2)
        
        # Read: Q, K, V tensors
        q_bytes = batch * num_heads * seq_len * head_dim * bytes_per_elem
        k_bytes = batch * num_heads * kv_seq_len * head_dim * bytes_per_elem
        v_bytes = batch * num_heads * kv_seq_len * head_dim * bytes_per_elem
        read_bytes = q_bytes + k_bytes + v_bytes
        
        # Write: output tensor
        write_bytes = batch * num_heads * seq_len * head_dim * bytes_per_elem
        
        # Note: attention scores are computed on-the-fly in FlashAttention
        
        return read_bytes, write_bytes
    
    def analyze_attention(
        self,
        batch: int,
        seq_len: int,
        num_heads: int,
        head_dim: int,
        kv_seq_len: int | None = None,
        dtype: str = "torch.bfloat16",
        achieved_time_us: float | None = None,
    ) -> PerfAnalysis:
        """Analyze attention operation."""
        flops = self.compute_attention_flops(batch, seq_len, num_heads, head_dim, kv_seq_len)
        read_bytes, write_bytes = self.compute_attention_memory(
            batch, seq_len, num_heads, head_dim, kv_seq_len, dtype
        )
        
        return self._create_analysis(flops, read_bytes, write_bytes, dtype, achieved_time_us)
    
    # =========================================================================
    # Normalization Operations
    # =========================================================================
    
    def compute_rmsnorm_flops(
        self,
        batch: int,
        seq: int,
        hidden_size: int,
    ) -> int:
        """Compute FLOPs for RMSNorm.
        
        RMSNorm: x / sqrt(mean(x^2) + eps) * gamma
        """
        n_tokens = batch * seq
        
        # Square: n * hidden
        # Mean: n * hidden (reduction)
        # Sqrt + add eps: n
        # Divide: n * hidden
        # Multiply by gamma: n * hidden
        
        return n_tokens * hidden_size * 4  # Approximate
    
    def compute_rmsnorm_memory(
        self,
        batch: int,
        seq: int,
        hidden_size: int,
        dtype: str = "torch.bfloat16",
    ) -> tuple[int, int]:
        """Compute memory traffic for RMSNorm."""
        bytes_per_elem = DTYPE_BYTES.get(dtype, 2)
        n_tokens = batch * seq
        
        # Read: input + gamma weights
        input_bytes = n_tokens * hidden_size * bytes_per_elem
        gamma_bytes = hidden_size * bytes_per_elem
        read_bytes = input_bytes + gamma_bytes
        
        # Write: output
        write_bytes = n_tokens * hidden_size * bytes_per_elem
        
        return read_bytes, write_bytes
    
    def analyze_rmsnorm(
        self,
        batch: int,
        seq: int,
        hidden_size: int,
        dtype: str = "torch.bfloat16",
        achieved_time_us: float | None = None,
    ) -> PerfAnalysis:
        """Analyze RMSNorm operation."""
        flops = self.compute_rmsnorm_flops(batch, seq, hidden_size)
        read_bytes, write_bytes = self.compute_rmsnorm_memory(batch, seq, hidden_size, dtype)
        
        return self._create_analysis(flops, read_bytes, write_bytes, dtype, achieved_time_us)
    
    # =========================================================================
    # Activation Functions
    # =========================================================================
    
    def compute_activation_flops(
        self,
        batch: int,
        seq: int,
        features: int,
        activation: str = "silu",
    ) -> int:
        """Compute FLOPs for activation functions."""
        n_elements = batch * seq * features
        
        # Approximate ops per element
        ops_per_elem = {
            "relu": 1,
            "silu": 4,  # sigmoid + mul
            "gelu": 5,  # erf approximation
            "sigmoid": 3,
            "tanh": 3,
            "softmax": 5,  # per row
        }
        
        return n_elements * ops_per_elem.get(activation, 3)
    
    def compute_activation_memory(
        self,
        batch: int,
        seq: int,
        features: int,
        dtype: str = "torch.bfloat16",
    ) -> tuple[int, int]:
        """Compute memory traffic for activation (element-wise)."""
        bytes_per_elem = DTYPE_BYTES.get(dtype, 2)
        n_elements = batch * seq * features
        
        read_bytes = n_elements * bytes_per_elem
        write_bytes = n_elements * bytes_per_elem
        
        return read_bytes, write_bytes
    
    def analyze_activation(
        self,
        batch: int,
        seq: int,
        features: int,
        activation: str = "silu",
        dtype: str = "torch.bfloat16",
        achieved_time_us: float | None = None,
    ) -> PerfAnalysis:
        """Analyze activation function."""
        flops = self.compute_activation_flops(batch, seq, features, activation)
        read_bytes, write_bytes = self.compute_activation_memory(batch, seq, features, dtype)
        
        return self._create_analysis(flops, read_bytes, write_bytes, dtype, achieved_time_us)
    
    # =========================================================================
    # Generic Analysis
    # =========================================================================
    
    def analyze_from_metadata(
        self,
        task_dir: str | Path,
        achieved_time_us: float | None = None,
    ) -> PerfAnalysis | None:
        """Analyze a kernel from its task directory metadata.
        
        Args:
            task_dir: Path to task artifact directory.
            achieved_time_us: Optional measured execution time.
            
        Returns:
            PerfAnalysis if module type is supported, None otherwise.
        """
        task_dir = Path(task_dir)
        meta_path = task_dir / "meta_data.json"
        
        with open(meta_path, "r") as f:
            metadata = json.load(f)
        
        module_name = metadata.get("module_name", "")
        config = metadata.get("config", {})
        input_shapes = metadata.get("input_shapes", [[1, 1, 1024]])
        input_dtypes = metadata.get("input_dtypes", ["torch.bfloat16"])
        
        # Use achieved time from metadata if not provided
        if achieved_time_us is None:
            avg_latency_ms = metadata.get("avg_latency_ms", 0)
            if avg_latency_ms > 0:
                achieved_time_us = avg_latency_ms * 1000
        
        dtype = input_dtypes[0] if input_dtypes else "torch.bfloat16"
        
        # Extract dimensions from input shapes
        shape = input_shapes[0] if input_shapes else [1, 1, 1024]
        batch = shape[0] if len(shape) > 0 else 1
        seq = shape[1] if len(shape) > 1 else 1
        hidden = shape[2] if len(shape) > 2 else config.get("hidden_size", 1024)
        
        # Dispatch based on module type
        module_lower = module_name.lower()
        
        if "mlp" in module_lower:
            intermediate = config.get("intermediate_size", hidden * 4)
            return self.analyze_mlp(batch, seq, hidden, intermediate, dtype, achieved_time_us)
        
        elif "rmsnorm" in module_lower or "layernorm" in module_lower:
            return self.analyze_rmsnorm(batch, seq, hidden, dtype, achieved_time_us)
        
        elif "attention" in module_lower:
            num_heads = config.get("num_attention_heads", config.get("num_heads", 16))
            head_dim = config.get("head_dim", hidden // num_heads if num_heads else 64)
            return self.analyze_attention(batch, seq, num_heads, head_dim, None, dtype, achieved_time_us)
        
        elif "linear" in module_lower:
            in_features = config.get("in_features", hidden)
            out_features = config.get("out_features", hidden)
            return self.analyze_linear(batch, seq, in_features, out_features, dtype, False, achieved_time_us)
        
        elif "activation" in module_lower or "silu" in module_lower or "gelu" in module_lower:
            activation = "silu" if "silu" in module_lower else "gelu"
            return self.analyze_activation(batch, seq, hidden, activation, dtype, achieved_time_us)
        
        # Unknown module type
        return None
    
    def _create_analysis(
        self,
        flops: int,
        read_bytes: int,
        write_bytes: int,
        dtype: str,
        achieved_time_us: float | None,
    ) -> PerfAnalysis:
        """Create a PerfAnalysis object with roofline analysis."""
        total_memory = read_bytes + write_bytes
        
        if self.gpu_spec:
            roofline = compute_roofline(
                flops=flops,
                memory_bytes=total_memory,
                gpu_spec=self.gpu_spec,
                dtype=dtype.replace("torch.", ""),
                use_tensor_cores=True,
                achieved_time_us=achieved_time_us,
            )
            
            return PerfAnalysis(
                total_flops=flops,
                memory_read_bytes=read_bytes,
                memory_write_bytes=write_bytes,
                arithmetic_intensity=roofline.arithmetic_intensity,
                roofline_bound=roofline.bound,
                theoretical_time_us=roofline.theoretical_time_us,
                achieved_time_us=achieved_time_us,
                efficiency=roofline.efficiency,
                gpu_name=self.gpu_spec.name,
                dtype=dtype,
            )
        else:
            # No GPU spec, just compute arithmetic intensity
            arith_intensity = flops / total_memory if total_memory > 0 else 0
            
            return PerfAnalysis(
                total_flops=flops,
                memory_read_bytes=read_bytes,
                memory_write_bytes=write_bytes,
                arithmetic_intensity=arith_intensity,
                roofline_bound="unknown",
                dtype=dtype,
            )


def analyze_task_dir(task_dir: str | Path, achieved_time_us: float | None = None) -> PerfAnalysis | None:
    """Convenience function to analyze a task directory."""
    analyzer = KernelPerfAnalyzer()
    return analyzer.analyze_from_metadata(task_dir, achieved_time_us)


def update_metadata_with_perf_analysis(task_dir: str | Path) -> None:
    """Update meta_data.json with theoretical performance analysis."""
    task_dir = Path(task_dir)
    meta_path = task_dir / "meta_data.json"
    
    analysis = analyze_task_dir(task_dir)
    if analysis is None:
        return
    
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    
    metadata["theoretical_perf"] = analysis.to_dict()
    
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        task_dir = Path(sys.argv[1])
    else:
        task_dir = Path("workspace/Qwen2.5_Omni_3B/Qwen2MLP/0")
    
    if task_dir.exists():
        print(f"Analyzing: {task_dir}")
        analysis = analyze_task_dir(task_dir)
        
        if analysis:
            print(f"\nTheoretical Performance Analysis:")
            print(f"  GPU: {analysis.gpu_name}")
            print(f"  Data type: {analysis.dtype}")
            print(f"\nCompute:")
            print(f"  Total FLOPs: {analysis.total_flops:,}")
            print(f"\nMemory:")
            print(f"  Read: {analysis.memory_read_bytes / 1e6:.2f} MB")
            print(f"  Write: {analysis.memory_write_bytes / 1e6:.2f} MB")
            print(f"  Total: {analysis.total_memory_bytes / 1e6:.2f} MB")
            print(f"\nRoofline:")
            print(f"  Arithmetic Intensity: {analysis.arithmetic_intensity:.2f} FLOP/byte")
            print(f"  Bound: {analysis.roofline_bound}")
            print(f"  Theoretical Time: {analysis.theoretical_time_us:.2f} µs")
            
            if analysis.achieved_time_us:
                print(f"\nActual Performance:")
                print(f"  Achieved Time: {analysis.achieved_time_us:.2f} µs")
                print(f"  Efficiency: {analysis.efficiency:.1%}")
                print(f"  Headroom: {analysis.optimization_headroom():.1f}%")
        else:
            print("Module type not supported for analysis")
    else:
        print(f"Task directory not found: {task_dir}")
