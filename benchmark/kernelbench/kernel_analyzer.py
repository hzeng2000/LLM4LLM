#!/usr/bin/env python3
"""Kernel Performance Analyzer for KernelBench Problems.

Analyzes KernelBench problem files to compute:
- FLOPs (floating-point operations)
- Memory traffic (read/write bytes)
- Theoretical SOL (Speed-of-Light) time with realistic fusion analysis

Usage:
    python kernel_analyzer.py third_party/KernelBench/KernelBench/level2/12_Gemm_Multiply_LeakyReLU.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn


@dataclass
class OpInfo:
    """Information about a single operation."""
    name: str
    op_type: str  # "gemm", "conv", "elementwise", "reduction", "pooling", "norm"
    flops: int = 0
    output_bytes: int = 0
    can_fuse_with_prev: bool = False  # Can this be fused into previous op's epilogue?
    stride: int = 1                  # Added for Conv/ConvTranspose calibration choice
    is_3d: bool = False              # Used to select 3D calibration values
    
    
@dataclass
class KernelAnalysis:
    """Analysis result for a KernelBench problem."""
    
    problem_id: int
    problem_name: str
    problem_path: str
    
    # Input/output info
    input_shapes: list[list[int]]
    input_dtypes: list[str]
    output_shapes: list[list[int]]
    
    # Performance metrics
    total_flops: int
    memory_read_bytes: int
    memory_write_bytes: int
    arithmetic_intensity: float  # FLOP/byte
    
    # Bound analysis
    bound: Literal["compute", "memory", "unknown"]
    
    # Theoretical SOL (if calibrated spec available)
    sol_time_ms: float | None = None          # Primary SOL (usually FP32 for fair comparison)
    sol_time_ms_tf32: float | None = None     # Optimized SOL using TF32 for Linear/Matmul
    
    # Detailed breakdown
    conv_flops: int = 0       # FLOPs from Conv (cuDNN TF32)
    conv_transpose_flops: int = 0 # FLOPs from ConvTranspose
    linear_flops: int = 0     # FLOPs from Linear/matmul (cuBLAS FP32)
    other_flops: int = 0      # FLOPs from elementwise/reduction
    intermediate_memory_bytes: int = 0  # Memory for non-fusable intermediate results
    
    # Operations detected
    operations: list[str] | None = None
    op_details: list[dict] | None = None
    
    @property
    def total_memory_bytes(self) -> int:
        return self.memory_read_bytes + self.memory_write_bytes
    
    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_memory_bytes"] = self.total_memory_bytes
        # Remove op_details from output to keep it clean
        if "op_details" in d:
            del d["op_details"]
        return d


def load_problem_module(problem_path: Path) -> Any:
    """Dynamically load a KernelBench problem file as a module."""
    spec = importlib.util.spec_from_file_location("problem_module", problem_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {problem_path}")
    
    module = importlib.util.module_from_spec(spec)
    sys.modules["problem_module"] = module
    spec.loader.exec_module(module)
    return module


def get_tensor_info(tensors: list[torch.Tensor]) -> tuple[list[list[int]], list[str]]:
    """Extract shapes and dtypes from tensors."""
    shapes = [list(t.shape) for t in tensors]
    dtypes = [str(t.dtype) for t in tensors]
    return shapes, dtypes


# Operations that can be fused into GEMM/Conv epilogue
FUSABLE_INTO_EPILOGUE = {
    "element_mul", "element_add", "element_sub", "element_div",
    "relu", "leaky_relu", "sigmoid", "tanh", "gelu", "silu", "hardswish", 
    "mish", "hardtanh", "hardsigmoid", "elu", "selu", "softplus", "clamp",
    "F.relu", "F.sigmoid", "F.tanh", "F.gelu", "F.silu", "F.leaky_relu",
    "F.mish", "F.hardswish", "ReLU", "LeakyReLU", "Sigmoid", "Tanh",
    "GELU", "SiLU", "Hardswish", "Mish", "Hardtanh", "Hardsigmoid",
}

# Operations that require separate memory passes (cannot be fused)
NON_FUSABLE_OPS = {
    "MaxPool1d", "MaxPool2d", "MaxPool3d",
    "AvgPool1d", "AvgPool2d", "AvgPool3d",
    "AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool3d",
    "AdaptiveMaxPool1d", "AdaptiveMaxPool2d", "AdaptiveMaxPool3d",
    "BatchNorm1d", "BatchNorm2d", "BatchNorm3d",
    "LayerNorm", "GroupNorm", "InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d",
    "Softmax", "LogSoftmax",
}


@dataclass
class FLOPsCounter:
    """Count FLOPs by registering forward hooks on modules."""
    
    total_flops: int = 0
    conv_flops: int = 0    # FLOPs from Conv2d/3d (cuDNN TF32 efficient)
    conv_transpose_flops: int = 0 # FLOPs from ConvTranspose (cuDNN inefficient)
    linear_flops: int = 0  # FLOPs from Linear/matmul (cuBLAS FP32)
    other_flops: int = 0   # FLOPs from non-GEMM ops
    
    op_sequence: list[OpInfo] = field(default_factory=list)
    operations: list[str] = field(default_factory=list)
    hooks: list[Any] = field(default_factory=list)
    
    scope_depth: int = 0 # Track nesting to avoid double counting with patches
    _output_bytes: int = 0
    
    def reset(self):
        self.total_flops = 0
        self.conv_flops = 0
        self.conv_transpose_flops = 0
        self.linear_flops = 0
        self.other_flops = 0
        self.operations = []
        self.op_sequence = []
        self.last_output_bytes = 0
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def _add_op(self, op_info: OpInfo):
        """Add operation to sequence."""
        self.op_sequence.append(op_info)
        self.total_flops += op_info.flops
        if op_info.op_type == "conv":
            self.conv_flops += op_info.flops
        elif op_info.op_type == "conv_transpose":
            self.conv_transpose_flops += op_info.flops
        elif op_info.op_type == "gemm":  # Linear/matmul
            self.linear_flops += op_info.flops
        else:
            self.other_flops += op_info.flops
        
        self.operations.append(f"{op_info.name} -> {op_info.flops} FLOPs")
    
    def _conv_flops(self, module, input, output):
        """Calculate FLOPs for Conv1d/Conv2d/Conv3d."""
        batch = input[0].shape[0]
        in_channels = module.in_channels
        out_channels = module.out_channels
        groups = module.groups
        
        output_spatial = 1
        for dim in output.shape[2:]:
            output_spatial *= dim
        
        kernel_elements = 1
        if isinstance(module.kernel_size, (tuple, list)):
            for k in module.kernel_size:
                kernel_elements *= k
        else:
            kernel_elements = module.kernel_size ** len(output.shape[2:])
        
        flops = 2 * batch * out_channels * output_spatial * kernel_elements * (in_channels // groups)
        if module.bias is not None:
            flops += batch * out_channels * output_spatial
        
        output_bytes = output.numel() * output.element_size()
        
        if isinstance(module.kernel_size, (tuple, list)):
            ks_str = "x".join(str(k) for k in module.kernel_size)
        else:
            ks_str = str(module.kernel_size)
        
        op_name = f"{type(module).__name__}({in_channels}, {out_channels}, k={ks_str})"
        self.operations.append(f"{op_name} -> {list(output.shape)}")
        
        self._add_op(OpInfo(
            name=op_name,
            op_type="conv",
            flops=flops,
            output_bytes=output_bytes,
            can_fuse_with_prev=False,
            is_3d=isinstance(module, nn.Conv3d)
        ))
        self.last_output_bytes = output_bytes
    
    def _conv_transpose_flops(self, module, input, output):
        """Calculate FLOPs for ConvTranspose1d/2d/3d."""
        batch = input[0].shape[0]
        in_channels = module.in_channels
        out_channels = module.out_channels
        groups = module.groups
        
        input_spatial = 1
        for dim in input[0].shape[2:]:
            input_spatial *= dim
        
        kernel_elements = 1
        if isinstance(module.kernel_size, (tuple, list)):
            for k in module.kernel_size:
                kernel_elements *= k
        else:
            kernel_elements = module.kernel_size ** len(input[0].shape[2:])
        
        flops = 2 * batch * in_channels * input_spatial * kernel_elements * (out_channels // groups)
        if module.bias is not None:
            output_spatial = 1
            for dim in output.shape[2:]:
                output_spatial *= dim
            flops += batch * out_channels * output_spatial
        
        output_bytes = output.numel() * output.element_size()
        
        if isinstance(module.kernel_size, (tuple, list)):
            ks_str = "x".join(str(k) for k in module.kernel_size)
        else:
            ks_str = str(module.kernel_size)
        
        op_name = f"{type(module).__name__}({in_channels}, {out_channels}, k={ks_str})"
        self.operations.append(f"{op_name} -> {list(output.shape)}")
        
        self._add_op(OpInfo(
            name=op_name,
            op_type="conv_transpose",
            flops=flops,
            output_bytes=output_bytes,
            can_fuse_with_prev=False,
            stride=module.stride if isinstance(module.stride, int) else module.stride[0],
            is_3d=isinstance(module, nn.ConvTranspose3d)
        ))
        self.last_output_bytes = output_bytes
    
    def _linear_flops(self, module, input, output):
        """Calculate FLOPs for Linear layer."""
        batch_size = 1
        for dim in input[0].shape[:-1]:
            batch_size *= dim
        
        flops = 2 * batch_size * module.in_features * module.out_features
        if module.bias is not None:
            flops += batch_size * module.out_features
        
        output_bytes = output.numel() * output.element_size()
        
        op_name = f"Linear({module.in_features}, {module.out_features})"
        self.operations.append(op_name)
        
        self._add_op(OpInfo(
            name=op_name,
            op_type="gemm",
            flops=flops,
            output_bytes=output_bytes,
            can_fuse_with_prev=False,
        ))
        self.last_output_bytes = output_bytes
    
    def _norm_flops(self, module, input, output):
        """Calculate FLOPs for normalization layers."""
        n_elements = input[0].numel()
        flops = 5 * n_elements
        output_bytes = num_elements * output.element_size() if 'num_elements' in locals() else n_elements * output.element_size()
        
        op_name = type(module).__name__
        
        # In eval mode, BatchNorm/LayerNorm are point-wise and can be fused
        # GroupNorm requires a reduction per group, so it's less likely to fuse as simple epilogue
        can_fuse = isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm))
        
        self._add_op(OpInfo(
            name=op_name,
            op_type="norm",
            flops=flops,
            output_bytes=output_bytes,
            can_fuse_with_prev=can_fuse,
        ))
        self.last_output_bytes = output_bytes
    
    def _activation_flops(self, module, input, output):
        """Calculate FLOPs for activation functions."""
        n_elements = input[0].numel()
        
        ops_per_elem = {
            nn.ReLU: 1, nn.LeakyReLU: 2, nn.PReLU: 2, nn.ELU: 3, nn.SELU: 3,
            nn.GELU: 8, nn.SiLU: 4, nn.Sigmoid: 4, nn.Tanh: 5,
            nn.Softplus: 4, nn.Softsign: 3, nn.Hardtanh: 2, nn.Hardsigmoid: 3,
            nn.Hardswish: 4, nn.Mish: 8,
        }
        
        ops = ops_per_elem.get(type(module), 2)
        flops = n_elements * ops
        output_bytes = output.numel() * output.element_size()
        
        op_name = type(module).__name__
        self.operations.append(op_name)
        
        # Activations CAN be fused into epilogue
        self._add_op(OpInfo(
            name=op_name,
            op_type="elementwise",
            flops=flops,
            output_bytes=output_bytes,
            can_fuse_with_prev=True,
        ))
        self.last_output_bytes = output_bytes
    
    def _pool_flops(self, module, input, output):
        """Calculate FLOPs for pooling layers."""
        output_elements = output.numel()
        
        # Handle adaptive pooling (no kernel_size attribute)
        if isinstance(module, (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d,
                              nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d)):
            pool_size = 1
            for i_dim, o_dim in zip(input[0].shape[2:], output.shape[2:]):
                pool_size *= max(1, i_dim // max(1, o_dim))
        elif hasattr(module, 'kernel_size'):
            if isinstance(module.kernel_size, (tuple, list)):
                pool_size = 1
                for k in module.kernel_size:
                    pool_size *= k
            else:
                pool_size = module.kernel_size ** len(output.shape[2:])
        else:
            pool_size = 1
        
        if isinstance(module, (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
                              nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d)):
            flops = output_elements * (pool_size - 1)
        else:
            flops = output_elements * pool_size
        
        output_bytes = output.numel() * output.element_size()
        
        op_name = type(module).__name__
        if hasattr(module, 'kernel_size'):
            op_name += f"(k={module.kernel_size})"
        self.operations.append(op_name)
        
        # Pooling CANNOT be fused into epilogue (requires different access pattern)
        self._add_op(OpInfo(
            name=op_name,
            op_type="pooling",
            flops=flops,
            output_bytes=output_bytes,
            can_fuse_with_prev=False,
        ))
        self.last_output_bytes = output_bytes
    
    def _softmax_flops(self, module, input, output):
        """Calculate FLOPs for Softmax."""
        n_elements = input[0].numel()
        flops = 5 * n_elements
        output_bytes = output.numel() * output.element_size()
        
        self.operations.append("Softmax")
        
        self._add_op(OpInfo(
            name="Softmax",
            op_type="reduction",
            flops=flops,
            output_bytes=output_bytes,
            can_fuse_with_prev=False,
        ))
        self.last_output_bytes = output_bytes
    
    def _make_pre_hook(self):
        def hook(module, input):
            self.scope_depth += 1
        return hook

    def _make_hook(self, handler):
        def hook(module, input, output):
            try:
                handler(module, input, output)
            finally:
                self.scope_depth -= 1
        return hook

    
    def register_hooks(self, model: nn.Module):
        """Register forward hooks on all supported modules."""
        for name, module in model.named_modules():
            if name == "":
                continue
            
            handler = None
            
            if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                handler = self._conv_flops
            elif isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
                handler = self._conv_transpose_flops
            elif isinstance(module, nn.Linear):
                handler = self._linear_flops
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                                     nn.LayerNorm, nn.GroupNorm,
                                     nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
                handler = self._norm_flops
            elif isinstance(module, (nn.ReLU, nn.LeakyReLU, nn.PReLU, nn.ELU, nn.SELU,
                                     nn.GELU, nn.SiLU, nn.Sigmoid, nn.Tanh,
                                     nn.Softplus, nn.Softsign, nn.Hardtanh, nn.Hardsigmoid,
                                     nn.Hardswish, nn.Mish)):
                handler = self._activation_flops
            elif isinstance(module, (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
                                     nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d,
                                     nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d,
                                     nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d)):
                handler = self._pool_flops
            elif isinstance(module, nn.Softmax):
                handler = self._softmax_flops
            
            if handler:
                # Pre-hook to claim scope
                pre_hook = module.register_forward_pre_hook(self._make_pre_hook())
                self.hooks.append(pre_hook)
                # Post-hook to count FLOPs and release scope
                hook = module.register_forward_hook(self._make_hook(handler))
                self.hooks.append(hook)

    def _patch_function(self, original_fn, handler_fn):
        """Create a wrapper for torch functions."""
        def wrapper(*args, **kwargs):
            # If inside a hooked module or another patched function, ignore
            if self.scope_depth > 0:
                return original_fn(*args, **kwargs)
                
            self.scope_depth += 1
            try:
                # Calculate result
                output = original_fn(*args, **kwargs)
                try:
                    handler_fn(args, kwargs, output)
                except Exception:
                    pass 
                return output
            finally:
                self.scope_depth -= 1
        return wrapper

    def patch_torch_functions(self):
        """Context manager to patch torch functions."""
        import torch.nn.functional as F
        
        # Store originals
        self._originals = {
            'matmul': torch.matmul,
            'bmm': torch.bmm,
            'mm': torch.mm,
            'addmm': torch.addmm,
            'linear': F.linear,
        }
        
        # Define handlers
        def handle_matmul(args, kwargs, output):
            # args[0] is input, args[1] is other
            if len(args) >= 2:
                lhs, rhs = args[0], args[1]
                self._manual_matmul_flops(lhs, rhs, output)
                
        def handle_linear(args, kwargs, output):
            # linear(input, weight, bias=None)
            if len(args) >= 2:
                input, weight = args[0], args[1]
                # F.linear weight is (out, in), input is (..., in)
                # Effectively input @ weight.T
                # We can simulate this as matmul for FLOPs
                self._manual_matmul_flops(input, weight.T, output)

        # Apply patches
        torch.matmul = self._patch_function(torch.matmul, handle_matmul)
        torch.bmm = self._patch_function(torch.bmm, handle_matmul)
        torch.mm = self._patch_function(torch.mm, handle_matmul)
        # torch.addmm is harder due to alpha/beta scaling, but main FLOPs is mat1 @ mat2
        # addmm(input, mat1, mat2, ...) -> input + alpha*(mat1@mat2)
        def handle_addmm(args, kwargs, output):
             if len(args) >= 3:
                 mat1, mat2 = args[1], args[2] # args[0] is input bias
                 self._manual_matmul_flops(mat1, mat2, output)
        torch.addmm = self._patch_function(torch.addmm, handle_addmm)
        F.linear = self._patch_function(F.linear, handle_linear)
        
        return self

    def unpatch_torch_functions(self):
        """Restore original torch functions."""
        import torch.nn.functional as F
        if hasattr(self, '_originals'):
            torch.matmul = self._originals['matmul']
            torch.bmm = self._originals['bmm']
            torch.mm = self._originals['mm']
            torch.addmm = self._originals['addmm']
            F.linear = self._originals['linear']

    def _manual_matmul_flops(self, lhs, rhs, output):
        """Calculate FLOPs for manual matmul calls."""
        # Standard matmul: M x K @ K x N -> M x N
        # FLOPs = 2 * M * N * K
        # If batched: B x M x K @ B x K x N -> B x M x N
        
        # Simplified: 
        # FLOPs = 2 * output.numel() * K
        # K is the contracting dimension.
        # lhs: (..., M, K), rhs: (..., K, N)
        if lhs.dim() < 1 or rhs.dim() < 1:
            return
            
        K = lhs.shape[-1]
        flops = 2 * output.numel() * K
        
        op_name = f"torch.matmul({list(lhs.shape)}, {list(rhs.shape)})"
        
        self.operations.append(f"{op_name} -> {list(output.shape)}")
        
        self._add_op(OpInfo(
             name=op_name,
             op_type="gemm",
             flops=flops,
             output_bytes=output.numel() * output.element_size(),
             can_fuse_with_prev=False # Conservative
        ))

    
    def calculate_intermediate_memory(self) -> int:
        """Calculate memory for intermediate results that cannot be fused.
        
        Returns bytes of intermediate memory that must be written to global memory
        between non-fusable operations.
        """
        if not self.op_sequence:
            return 0
        
        intermediate_bytes = 0
        prev_was_gemm_or_conv = False
        
        for i, op in enumerate(self.op_sequence):
            if op.op_type in ("gemm", "conv", "conv_transpose"):
                prev_was_gemm_or_conv = True
            elif not op.can_fuse_with_prev:
                # This op cannot be fused, so previous output must go to memory
                if i > 0:
                    intermediate_bytes += self.op_sequence[i-1].output_bytes
                prev_was_gemm_or_conv = False
            # If can_fuse_with_prev, it stays in registers
        
        return intermediate_bytes


def estimate_flops_with_hooks(
    model: nn.Module,
    inputs: list[torch.Tensor],
) -> tuple[FLOPsCounter, list[str]]:
    """Estimate FLOPs using forward hooks and patching."""
    counter = FLOPsCounter()
    counter.register_hooks(model)
    
    # Run forward pass to trigger hooks and patches
    try:
        counter.patch_torch_functions()
        with torch.no_grad():
            outputs = model(*inputs)
    finally:
        counter.unpatch_torch_functions()
    
    counter.remove_hooks()
    return counter, counter.operations, outputs


def estimate_memory_traffic(
    inputs: list[torch.Tensor],
    outputs: list[torch.Tensor],
    model: nn.Module,
) -> tuple[int, int]:
    """Estimate memory read and write bytes (for fully fused kernel)."""
    read_bytes = 0
    
    for t in inputs:
        read_bytes += t.numel() * t.element_size()
    
    for param in model.parameters():
        read_bytes += param.numel() * param.element_size()
    
    write_bytes = 0
    for t in outputs:
        if isinstance(t, torch.Tensor):
            write_bytes += t.numel() * t.element_size()
        elif isinstance(t, (list, tuple)):
            for sub_t in t:
                if isinstance(sub_t, torch.Tensor):
                    write_bytes += sub_t.numel() * sub_t.element_size()
    
    return read_bytes, write_bytes


def analyze_problem(
    problem_path: Path,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    calibrated_spec: Any | None = None,
) -> KernelAnalysis:
    """Analyze a KernelBench problem file."""
    problem_path = Path(problem_path)
    
    filename = problem_path.stem
    parts = filename.split("_", 1)
    problem_id = int(parts[0]) if parts[0].isdigit() else 0
    problem_name = filename
    
    module = load_problem_module(problem_path)
    
    get_inputs_fn = getattr(module, "get_inputs", None)
    get_init_inputs_fn = getattr(module, "get_init_inputs", None)
    Model_cls = getattr(module, "Model", None)
    
    if get_inputs_fn is None or Model_cls is None:
        raise ValueError(f"Problem file must have get_inputs() and Model class: {problem_path}")
    
    init_inputs = get_init_inputs_fn() if get_init_inputs_fn else []
    model = Model_cls(*init_inputs)
    model = model.to(device)
    model.eval()
    
    inputs = get_inputs_fn()
    inputs = [t.to(device).to(dtype) if isinstance(t, torch.Tensor) else t for t in inputs]
    
    tensor_inputs = [t for t in inputs if isinstance(t, torch.Tensor)]
    input_shapes, input_dtypes = get_tensor_info(tensor_inputs)
    
    # Estimate FLOPs using hooks
    counter, operations, outputs = estimate_flops_with_hooks(model, inputs)
    
    # Run model again to get output shapes -> Removed, usage outputs from above
    
    if not isinstance(outputs, (list, tuple)):
        outputs = [outputs]
    
    tensor_outputs = [t for t in outputs if isinstance(t, torch.Tensor)]
    output_shapes, _ = get_tensor_info(tensor_outputs)
    
    # Estimate memory traffic (fully fused case)
    read_bytes, write_bytes = estimate_memory_traffic(tensor_inputs, tensor_outputs, model)
    
    # Calculate intermediate memory for non-fusable ops
    intermediate_memory = counter.calculate_intermediate_memory()
    
    # Total memory including intermediates
    total_memory = read_bytes + write_bytes + intermediate_memory * 2  # read + write
    
    arith_intensity = counter.total_flops / total_memory if total_memory > 0 else 0
    
    # Determine bound
    RIDGE_POINT = 100
    if arith_intensity >= RIDGE_POINT:
        bound = "compute"
    else:
        bound = "memory"
    
    # Calculate SOL with realistic fusion analysis
    sol_time_ms = None
    sol_time_ms_tf32 = None
    
    if calibrated_spec is not None:
        # 1. Get TFLOPS for different op types
        
        # Conv2d / Conv3d uses cuDNN TF32 by default
        conv_tflops = getattr(calibrated_spec, 'empirical_conv_tflops', 0)
        conv3d_tflops = getattr(calibrated_spec, 'empirical_conv3d_tflops', conv_tflops)
        if conv_tflops == 0:
            conv_tflops = getattr(calibrated_spec, 'empirical_tf32_tflops', calibrated_spec.empirical_fp32_tflops)
            conv3d_tflops = conv_tflops
            
        # ConvTranspose2d / ConvTranspose3d is much slower (memory bound usually)
        conv_transpose_tflops = getattr(calibrated_spec, 'empirical_conv_transpose_tflops', 0)
        conv_transpose3d_tflops = getattr(calibrated_spec, 'empirical_conv_transpose3d_tflops', conv_transpose_tflops)
        if conv_transpose_tflops == 0:
            # Fallback: estimate based on Conv peak
            conv_transpose_tflops = conv_tflops * 0.1
            conv_transpose3d_tflops = conv3d_tflops * 0.1
            
        # Linear/Matmul: depends on whether we allow TF32
        fp32_tflops = calibrated_spec.empirical_fp32_tflops
        tf32_tflops = getattr(calibrated_spec, 'empirical_tf32_tflops', fp32_tflops)
        
        peak_bw_gbps = calibrated_spec.empirical_memory_bw_gbps
        
        # 2. Calculate Compute Time
        
        # Conv time (always TF32)
        conv_time_s = 0
        for op in counter.op_sequence:
            if op.op_type == "conv":
                eff_tflops = conv3d_tflops if op.is_3d else conv_tflops
                conv_time_s += op.flops / (eff_tflops * 1e12) if eff_tflops > 0 else 0
        
        # ConvTranspose time - depends on stride and dimensionality
        conv_transpose_time_s = 0
        for op in counter.op_sequence:
            if op.op_type == "conv_transpose":
                # Detect which peak calibration to use
                base_conv = conv3d_tflops if op.is_3d else conv_tflops
                base_conv_transpose = conv_transpose3d_tflops if op.is_3d else conv_transpose_tflops
                
                # Stride-1 ConvTranspose is as efficient as standard Conv
                eff_tflops = base_conv if op.stride == 1 else base_conv_transpose
                conv_transpose_time_s += op.flops / (eff_tflops * 1e12) if eff_tflops > 0 else 0
        
        # Linear time - Dual scenarios
        linear_time_fp32_s = counter.linear_flops / (fp32_tflops * 1e12) if fp32_tflops > 0 else 0
        linear_time_tf32_s = counter.linear_flops / (tf32_tflops * 1e12) if tf32_tflops > 0 else 0
        
        compute_time_fp32_s = conv_time_s + conv_transpose_time_s + linear_time_fp32_s
        compute_time_tf32_s = conv_time_s + conv_transpose_time_s + linear_time_tf32_s
        
        # 3. Calculate Memory Time
        # Includes Input + Output + Intermediate (non-fusable)
        total_mem_bytes = read_bytes + write_bytes + intermediate_memory * 2
        memory_time_s = total_mem_bytes / (peak_bw_gbps * 1e9) if peak_bw_gbps > 0 else 0
        
        # 4. Final SOL (Max of Compute and Memory)
        
        # Primary SOL: Fair comparison (FP32 Linear)
        sol_time_s = max(compute_time_fp32_s, memory_time_s)
        sol_time_ms = sol_time_s * 1000
        
        # Optimized SOL: Potential with TF32 (TF32 Linear)
        sol_time_tf32_s = max(compute_time_tf32_s, memory_time_s)
        sol_time_ms_tf32 = sol_time_tf32_s * 1000
    
    return KernelAnalysis(
        problem_id=problem_id,
        problem_name=problem_name,
        problem_path=str(problem_path),
        input_shapes=input_shapes,
        input_dtypes=[str(d) for d in input_dtypes],
        output_shapes=output_shapes,
        total_flops=counter.total_flops,
        memory_read_bytes=read_bytes,
        memory_write_bytes=write_bytes,
        arithmetic_intensity=round(arith_intensity, 2),
        bound=bound,
        sol_time_ms=round(sol_time_ms, 4) if sol_time_ms else None,
        sol_time_ms_tf32=round(sol_time_ms_tf32, 4) if sol_time_ms_tf32 else None,
        conv_flops=counter.conv_flops,
        conv_transpose_flops=counter.conv_transpose_flops,
        linear_flops=counter.linear_flops,
        other_flops=counter.other_flops,
        intermediate_memory_bytes=intermediate_memory,
        operations=counter.operations,
        op_details=[asdict(op) for op in counter.op_sequence],
    )


def main():
    parser = argparse.ArgumentParser(description="Kernel Performance Analyzer")
    parser.add_argument("problem_path", type=Path, help="Path to KernelBench problem file")
    parser.add_argument("--device", default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument("--use-calibration", action="store_true", help="Load and use GPU calibration")
    
    args = parser.parse_args()
    
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]
    
    calibrated_spec = None
    if args.use_calibration:
        from sol_benchmark import CalibratedGPUSpec
        calibrated_spec = CalibratedGPUSpec.load_for_current_gpu()
        if calibrated_spec is None:
            print("Warning: No calibration found. Run sol_benchmark.py --calibrate first.")
    
    analysis = analyze_problem(
        args.problem_path,
        device=args.device,
        dtype=dtype,
        calibrated_spec=calibrated_spec,
    )
    
    if args.json:
        print(json.dumps(analysis.to_dict(), indent=2))
    else:
        print(f"Problem: {analysis.problem_name}")
        print(f"Input shapes: {analysis.input_shapes}")
        print(f"Output shapes: {analysis.output_shapes}")
        print()
        print(f"Operations: {', '.join(analysis.operations or [])}")
        print()
        print(f"Total FLOPs: {analysis.total_flops:,}")
        print(f"  - Conv FLOPs (cuDNN TF32 ~87T): {analysis.conv_flops:,}")
        print(f"  - ConvTranspose FLOPs (Peak ~27T): {analysis.conv_transpose_flops:,}")
        print(f"  - Linear FLOPs (cuBLAS FP32 ~19T): {analysis.linear_flops:,}")
        print(f"  - Other FLOPs: {analysis.other_flops:,}")
        print()
        print(f"Memory (fully fused):")
        print(f"  - Read: {analysis.memory_read_bytes / 1e6:.2f} MB")
        print(f"  - Write: {analysis.memory_write_bytes / 1e6:.2f} MB")
        print(f"  - Intermediate (non-fusable): {analysis.intermediate_memory_bytes / 1e6:.2f} MB")
        print()
        print(f"Arithmetic Intensity: {analysis.arithmetic_intensity:.2f} FLOP/byte")
        print(f"Bound: {analysis.bound}")
        
        if analysis.sol_time_ms is not None:
            print()
            print(f"Theoretical SOL (FP32/Fair):   {analysis.sol_time_ms:.4f} ms")
            if analysis.sol_time_ms_tf32:
                print(f"Theoretical SOL (TF32/Optim):  {analysis.sol_time_ms_tf32:.4f} ms")


if __name__ == "__main__":
    main()
