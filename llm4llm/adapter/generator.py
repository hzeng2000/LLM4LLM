"""KernelBench benchmark wrapper generation.

Enhanced generator with:
- Multi-shape support for different inference scenarios
- Integration with shape analyzer
- Theoretical performance analysis
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import textwrap
import torch


_SAFE_EMPTY_ZERO_DTYPES = {
    "torch.int8",
    "torch.int16",
    "torch.int32",
    "torch.int64",
    "torch.uint8",
    "torch.bool",
    "torch.long",
    "torch.int",
}


def rewrite_safe_empty_initializers(source: str) -> str:
    """Replace uninitialized torch.empty() params with deterministic safe initializers.

    Float-like tensors become torch.randn(...), matching the benchmark wrapper
    materialization policy. Integer/bool tensors become torch.zeros(...).
    """
    lines: list[str] = []
    for line in source.splitlines():
        if "torch.empty(" not in line:
            lines.append(line)
            continue
        if any(dtype in line for dtype in _SAFE_EMPTY_ZERO_DTYPES):
            lines.append(line.replace("torch.empty(", "torch.zeros("))
            continue
        lines.append(line.replace("torch.empty(", "torch.randn("))
    return "\n".join(lines)


def _is_literal_value(value: Any) -> bool:
    """Return True for values that can be embedded as Python literals."""
    if isinstance(value, (type(None), bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_literal_value(v) for v in value)
    if isinstance(value, dict):
        return all(_is_literal_value(k) and _is_literal_value(v) for k, v in value.items())
    return False


def _serialize_captured_value(value: Any, name: str | None = None) -> dict[str, Any]:
    """Serialize a captured input value into a compact spec."""
    if isinstance(value, torch.Tensor):
        return {
            "kind": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "name": name,
        }
    if type(value).__name__ == "MambaCache":
        conv_states = getattr(value, "conv_states", None)
        ssm_states = getattr(value, "ssm_states", None)
        conv0 = conv_states[0] if isinstance(conv_states, list) and conv_states else None
        ssm0 = ssm_states[0] if isinstance(ssm_states, list) and ssm_states else None
        dtype = None
        if isinstance(conv0, torch.Tensor):
            dtype = str(conv0.dtype)
        elif isinstance(ssm0, torch.Tensor):
            dtype = str(ssm0.dtype)
        return {
            "kind": "mamba_cache",
            "name": name,
            "source_type": type(value).__name__,
            "max_batch_size": int(getattr(value, "max_batch_size", 1)),
            "intermediate_size": int(getattr(value, "intermediate_size", 0)),
            "ssm_state_size": int(getattr(value, "ssm_state_size", 0)),
            "conv_kernel_size": int(getattr(value, "conv_kernel_size", 0)),
            "num_hidden_layers": len(conv_states) if isinstance(conv_states, list) else 0,
            "dtype": dtype or "torch.float32",
        }
    if value is None:
        return {"kind": "none"}
    if isinstance(value, bool):
        return {"kind": "bool", "value": value}
    if isinstance(value, int):
        return {"kind": "int", "value": value}
    if isinstance(value, float):
        return {"kind": "float", "value": value}
    if isinstance(value, str):
        return {"kind": "str", "value": value}
    if isinstance(value, list):
        return {
            "kind": "list",
            "items": [_serialize_captured_value(v, name=name) for v in value],
        }
    if isinstance(value, tuple):
        return {
            "kind": "tuple",
            "items": [_serialize_captured_value(v, name=name) for v in value],
        }
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            if _is_literal_value(k):
                items.append({"key": k, "value": _serialize_captured_value(v, name=str(k))})
        return {"kind": "dict", "items": items}
    # DynamicCache / custom runtime objects are not reconstructable in KernelBench.
    return {"kind": "none", "source_type": type(value).__name__}


def _collect_tensor_metadata(value_spec: dict[str, Any], shapes: list[list[int]], dtypes: list[str]) -> None:
    """Collect tensor shapes/dtypes recursively from a serialized input spec."""
    kind = value_spec.get("kind")
    if kind == "tensor":
        shapes.append(list(value_spec.get("shape", [])))
        dtypes.append(value_spec.get("dtype", "torch.float32"))
        return
    if kind == "mamba_cache":
        # Keep INPUT_SHAPES / INPUT_DTYPES aligned. These metadata lists are
        # only for tensor-like fallback inputs; runtime cache objects are
        # reconstructed from CAPTURED_INPUT_SPEC instead.
        return
    if kind in {"list", "tuple"}:
        for item in value_spec.get("items", []):
            _collect_tensor_metadata(item, shapes, dtypes)
        return
    if kind == "dict":
        for item in value_spec.get("items", []):
            _collect_tensor_metadata(item.get("value", {}), shapes, dtypes)


def _build_fallback_input_spec(input_shapes: list[list[int]], input_dtypes: list[str]) -> list[dict[str, Any]]:
    """Build a best-effort spec from metadata when captured inputs are unavailable."""
    spec = []
    for i, (shape, dtype) in enumerate(zip(input_shapes, input_dtypes)):
        spec.append({
            "role": "arg",
            "name": f"arg{i}",
            "value": {
                "kind": "tensor",
                "shape": list(shape),
                "dtype": dtype,
                "name": f"arg{i}",
            },
        })
    return spec


def _load_captured_input_spec(task_dir: Path) -> list[dict[str, Any]]:
    """Load the first captured input sample and convert it to a flat wrapper spec."""
    input_path = task_dir / "input_tensors.pt"
    if not input_path.exists():
        return []

    raw = torch.load(input_path, map_location="cpu", weights_only=False)
    args: Any
    kwargs: dict[str, Any]

    if isinstance(raw, (list, tuple)) and len(raw) > 0:
        first = raw[0]
        if isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[1], dict):
            args, kwargs = first
        else:
            args, kwargs = raw, {}
    else:
        args, kwargs = [raw], {}

    if not isinstance(args, (list, tuple)):
        args = [args]

    spec: list[dict[str, Any]] = []
    for i, arg in enumerate(args):
        spec.append({
            "role": "arg",
            "name": f"arg{i}",
            "value": _serialize_captured_value(arg, name=f"arg{i}"),
        })
    for key, value in kwargs.items():
        spec.append({
            "role": "kwarg",
            "name": key,
            "value": _serialize_captured_value(value, name=key),
        })
    return spec


def _infer_eval_dtype(captured_input_spec: list[dict[str, Any]], fallback_dtypes: list[str]) -> str:
    """Infer a floating-point eval dtype from captured inputs, falling back to metadata."""
    shapes: list[list[int]] = []
    dtypes: list[str] = []
    for entry in captured_input_spec:
        _collect_tensor_metadata(entry.get("value", {}), shapes, dtypes)

    for dtype in dtypes + list(fallback_dtypes):
        if dtype in {"torch.bfloat16", "torch.float16", "torch.float32", "torch.float64"}:
            return dtype
    return "torch.float32"


# Template for KernelBench-compatible benchmark file
BENCHMARK_TEMPLATE = '''"""Auto-generated benchmark case for KernelBench.

Model: {model_name}
Module: {module_name}
Kernel ID: {kernel_id}

This file conforms to the KernelBench API and can be evaluated using:
    eval_kernel_against_ref(ref_arch_src, custom_kernel_src)
"""

import torch
import torch.nn as nn
import math
from typing import Any
from pathlib import Path

# Import the extracted module
{import_statement}

# Task directory for loading inputs
TASK_DIR = Path(__file__).parent


def get_inputs() -> list[torch.Tensor]:
    """Load input tensors for the benchmark.
    
    Returns:
        List of input tensors on CUDA device.
    """
    input_path = TASK_DIR / "input_tensors.pt"
    inputs = torch.load(input_path, map_location="cuda", weights_only=True)
    
    # Ensure inputs are on CUDA and have correct dtype
    processed = []
    for inp in inputs:
        if isinstance(inp, torch.Tensor):
            processed.append(inp.cuda().contiguous())
        else:
            processed.append(inp)
    
    return processed


def get_init_inputs() -> list[Any]:
    """Get initialization inputs for the module.
    
    Returns:
        Empty list (module uses saved weights instead of init args).
    """
    return []


class Model(nn.Module):
    """Wrapper model for KernelBench evaluation."""
    
    def __init__(self):
        super().__init__()
        # Initialize the extracted module
        self.module = {class_name}()
        
        # Load saved weights
        weight_path = TASK_DIR / "module_state.pt"
        if weight_path.exists():
            state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)
            
            # Infer dtype from saved weights
            dtype = None
            for v in state_dict.values():
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    dtype = v.dtype
                    break
            
            # Convert module to correct dtype before loading state dict
            if dtype is not None:
                self.module = self.module.to(dtype)
            
            self.module.load_state_dict(state_dict, strict=False)
    
    def forward(self, *args):
        return _llm4llm_primary_output(self.module(*args))


if __name__ == "__main__":
    # Test the benchmark setup
    import time
    
    model = Model().cuda().eval()
    inputs = get_inputs()
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(*inputs)
    
    torch.cuda.synchronize()
    
    # Benchmark
    num_runs = 100
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(*inputs)
            torch.cuda.synchronize()
    end = time.perf_counter()
    
    avg_time_ms = (end - start) / num_runs * 1000
    print(f"Average time: {{avg_time_ms:.3f}} ms")
'''


# Template that inlines the extracted source for KernelBench exec() compatibility
BENCHMARK_TEMPLATE_INLINE = '''"""Auto-generated benchmark case for KernelBench.

Model: {model_name}
Module: {module_name}
Kernel ID: {kernel_id}

This file conforms to the KernelBench API and can be evaluated using:
    eval_kernel_against_ref(ref_arch_src, custom_kernel_src, backend="triton")
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Any, Optional, Tuple, Union, Callable

# ============================================================================
# Extracted Module (inlined from extract_source.py)
# ============================================================================
{extract_source}

# ============================================================================
# KernelBench Interface
# ============================================================================

# Flattened captured-call structure. Each top-level entry becomes one positional
# input to the wrapper Model.forward(), which then reconstructs args/kwargs.
CAPTURED_INPUT_SPEC = {captured_input_spec}

# Input specs from extraction metadata
INPUT_SHAPES = {input_shapes}
INPUT_DTYPES = {input_dtypes}
EVAL_DTYPE = {eval_dtype}

_INT_DTYPES = {{torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}}

for _name in (
    "is_fast_path_available",
    "selective_state_update",
    "selective_scan_fn",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "mamba_split_conv1d_scan_combined",
    "mamba_chunk_scan_combined",
):
    globals().setdefault(_name, None)
globals()["is_fast_path_available"] = bool(globals().get("is_fast_path_available", False))


def _infer_adapter_rank(module: nn.Module) -> int | None:
    for attr in (
        "linear_q_adapter_list",
        "linear_k_adapter_list",
        "linear_v_adapter_list",
        "gate_up_proj_adapter_list",
    ):
        adapters = getattr(module, attr, None)
        if not isinstance(adapters, nn.ModuleList):
            continue
        for adapter in adapters:
            if isinstance(adapter, nn.Sequential):
                for sub in adapter:
                    if isinstance(sub, nn.Linear):
                        return min(sub.in_features, sub.out_features)
    return None


def _repair_legacy_module(module: nn.Module) -> None:
    if hasattr(module, "layer_block_map") and not hasattr(module, "layer_dic"):
        block_map = getattr(module, "layer_block_map")
        if isinstance(block_map, (list, tuple)):
            module.layer_dic = {{value: index for index, value in enumerate(block_map)}}
    if not hasattr(module, "layer_dic"):
        for attr in ("linear_q_adapter_list", "gate_up_proj_adapter_list"):
            adapters = getattr(module, attr, None)
            if isinstance(adapters, nn.ModuleList):
                module.layer_dic = {{i: i for i in range(len(adapters))}}
                break

    cfg = getattr(module, "config", None)
    if cfg is not None:
        if not hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = "eager"
        if not hasattr(cfg, "use_shared_attention_adapter"):
            cfg.use_shared_attention_adapter = any(
                hasattr(module, name)
                for name in ("linear_q_adapter_list", "gate_up_proj_adapter_list")
            )
        if not hasattr(cfg, "use_mem_rope"):
            cfg.use_mem_rope = False
        if not hasattr(cfg, "hybrid_layer_ids") and hasattr(module, "layer_block_map"):
            cfg.hybrid_layer_ids = list(getattr(module, "layer_block_map"))
        if not hasattr(cfg, "num_mem_blocks"):
            hybrid_ids = getattr(cfg, "hybrid_layer_ids", None)
            if isinstance(hybrid_ids, (list, tuple)) and hybrid_ids:
                cfg.num_mem_blocks = len(hybrid_ids)
            else:
                cfg.num_mem_blocks = max(1, int(getattr(module, "num_fwd_mem_blocks", 1)))
        if not hasattr(cfg, "adapter_rank"):
            rank = _infer_adapter_rank(module)
            if rank is not None:
                cfg.adapter_rank = rank
        if not hasattr(cfg, "attention_hidden_size"):
            q_proj = getattr(module, "q_proj", None)
            if isinstance(q_proj, nn.Linear):
                cfg.attention_hidden_size = q_proj.in_features
        if not hasattr(cfg, "attention_head_dim") and hasattr(module, "head_dim"):
            cfg.attention_head_dim = getattr(module, "head_dim")
        if not hasattr(cfg, "hidden_size"):
            for attr in ("o_proj", "down_proj", "out_proj"):
                proj = getattr(module, attr, None)
                if isinstance(proj, nn.Linear):
                    cfg.hidden_size = proj.out_features
                    break
        if not hasattr(cfg, "intermediate_size") and hasattr(module, "intermediate_size"):
            cfg.intermediate_size = getattr(module, "intermediate_size")
        if not hasattr(cfg, "num_attention_heads"):
            q_proj = getattr(module, "q_proj", None)
            head_dim = getattr(module, "head_dim", None)
            if isinstance(q_proj, nn.Linear) and isinstance(head_dim, int) and head_dim > 0:
                cfg.num_attention_heads = q_proj.out_features // head_dim
        if not hasattr(cfg, "num_key_value_heads") and hasattr(cfg, "num_attention_heads"):
            cfg.num_key_value_heads = cfg.num_attention_heads
        if not hasattr(cfg, "attention_dropout"):
            cfg.attention_dropout = float(getattr(module, "attention_dropout", 0.0))
        if not hasattr(cfg, "max_position_embeddings"):
            cfg.max_position_embeddings = 4096
        if not hasattr(cfg, "add_bias_linear"):
            gate_up_proj = getattr(module, "gate_up_proj", None)
            if isinstance(gate_up_proj, nn.Linear):
                cfg.add_bias_linear = gate_up_proj.bias is not None
            else:
                cfg.add_bias_linear = False
        if not hasattr(cfg, "hidden_act"):
            cfg.hidden_act = "gelu"

    for child in module.children():
        _repair_legacy_module(child)


def _materialize_value(spec: dict[str, Any]) -> Any:
    kind = spec.get("kind")
    if kind == "tensor":
        shape = spec.get("shape", [])
        dtype = getattr(torch, spec.get("dtype", "torch.float32").replace("torch.", ""))
        name = (spec.get("name") or "").lower()
        if dtype == torch.bool:
            return torch.zeros(shape, dtype=dtype, device="cuda")
        if dtype in _INT_DTYPES:
            if "mask" in name:
                return torch.ones(shape, dtype=dtype, device="cuda")
            if "position" in name and shape:
                base = torch.arange(shape[-1], dtype=dtype, device="cuda")
                view_shape = [1] * max(0, len(shape) - 1) + [shape[-1]]
                return base.view(*view_shape).expand(*shape).contiguous()
            return torch.randint(0, 128, shape, dtype=dtype, device="cuda")
        if "mask" in name:
            if len(shape) == 4 and len(shape) >= 2 and shape[-1] == shape[-2] and shape[-1] > 1:
                mask = torch.zeros(shape, dtype=dtype, device="cuda")
                causal = torch.triu(
                    torch.full((shape[-2], shape[-1]), torch.finfo(dtype).min, dtype=dtype, device="cuda"),
                    diagonal=1,
                )
                return mask + causal.view(*([1] * (len(shape) - 2)), shape[-2], shape[-1])
            return torch.zeros(shape, dtype=dtype, device="cuda")
        return torch.randn(shape, dtype=dtype, device="cuda")
    if kind == "mamba_cache":
        from transformers.models.mamba.modeling_mamba import MambaCache

        cfg = type(
            "_MambaCacheConfig",
            (),
            {{
                "intermediate_size": int(spec.get("intermediate_size", 0)),
                "state_size": int(spec.get("ssm_state_size", 0)),
                "conv_kernel": int(spec.get("conv_kernel_size", 0)),
                "num_hidden_layers": int(spec.get("num_hidden_layers", 0)),
            }},
        )()
        dtype = getattr(torch, str(spec.get("dtype", "torch.float32")).replace("torch.", ""))
        return MambaCache(
            config=cfg,
            max_batch_size=int(spec.get("max_batch_size", 1)),
            dtype=dtype,
            device="cuda",
        )
    if kind == "none":
        return None
    if kind == "bool":
        return bool(spec.get("value"))
    if kind == "int":
        return int(spec.get("value"))
    if kind == "float":
        return float(spec.get("value"))
    if kind == "str":
        return str(spec.get("value"))
    if kind == "list":
        return [_materialize_value(item) for item in spec.get("items", [])]
    if kind == "tuple":
        return tuple(_materialize_value(item) for item in spec.get("items", []))
    if kind == "dict":
        return {{
            item["key"]: _materialize_value(item["value"])
            for item in spec.get("items", [])
        }}
    return None


def get_inputs() -> list[Any]:
    """Generate wrapper inputs that reconstruct the captured call signature."""
    if CAPTURED_INPUT_SPEC:
        return [_materialize_value(entry["value"]) for entry in CAPTURED_INPUT_SPEC]

    # Fallback for legacy metadata-only tasks.
    inputs = []
    for shape, dtype_str in zip(INPUT_SHAPES, INPUT_DTYPES):
        dtype = getattr(torch, dtype_str.replace("torch.", ""))
        if dtype == torch.bool:
            tensor = torch.zeros(shape, dtype=dtype, device="cuda")
        elif dtype in _INT_DTYPES:
            tensor = torch.randint(0, 128, shape, dtype=dtype, device="cuda")
        else:
            tensor = torch.randn(shape, dtype=dtype, device="cuda")
        inputs.append(tensor)
    return inputs


def get_init_inputs() -> list[Any]:
    """Get initialization inputs for the module.
    
    Note: KernelBench uses the same random seed for both Model and ModelNew,
    so weights are initialized identically for fair comparison.
    """
    return []


def _llm4llm_primary_output(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            selected = _llm4llm_primary_output(item)
            if isinstance(selected, torch.Tensor):
                return selected
        return value[0] if len(value) > 0 else value
    if isinstance(value, dict):
        for item in value.values():
            selected = _llm4llm_primary_output(item)
            if isinstance(selected, torch.Tensor):
                return selected
        return next(iter(value.values())) if value else value
    return value


class Model(nn.Module):
    """Wrapper that reconstructs the original args/kwargs call signature."""

    def __init__(self):
        super().__init__()
        self.module = {class_name}()
        _repair_legacy_module(self.module)
        if EVAL_DTYPE is not None:
            self.module = self.module.to(dtype=EVAL_DTYPE)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        try:
            return self.module.load_state_dict(state_dict, strict=strict, assign=assign)
        except Exception:
            if isinstance(state_dict, dict):
                unwrapped = {{
                    (k[len("module."):] if k.startswith("module.") else k): v
                    for k, v in state_dict.items()
                }}
                return self.module.load_state_dict(unwrapped, strict=False, assign=assign)
            raise

    def forward(self, *flat_inputs):
        if CAPTURED_INPUT_SPEC and len(flat_inputs) != len(CAPTURED_INPUT_SPEC):
            raise TypeError(
                f"Expected {{len(CAPTURED_INPUT_SPEC)}} inputs, got {{len(flat_inputs)}}"
            )
        args = []
        kwargs = {{}}
        for entry, value in zip(CAPTURED_INPUT_SPEC, flat_inputs):
            if entry.get("role") == "kwarg":
                kwargs[entry["name"]] = value
            else:
                args.append(value)

        if CAPTURED_INPUT_SPEC:
            return _llm4llm_primary_output(self.module(*args, **kwargs))
        return _llm4llm_primary_output(self.module(*flat_inputs))


if __name__ == "__main__":
    import time

    model = Model().cuda().eval()
    inputs = get_inputs()

    with torch.no_grad():
        for _ in range(3):
            _ = model(*inputs)
    torch.cuda.synchronize()

    num_runs = 100
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(*inputs)
            torch.cuda.synchronize()
    end = time.perf_counter()

    print(f"Average time: {{(end - start) / num_runs * 1000:.3f}} ms")


'''


MULTI_SHAPE_BENCHMARK_TEMPLATE = '''"""Auto-generated multi-shape benchmark case for KernelBench.

Model: {model_name}
Module: {module_name}
Kernel ID: {kernel_id}

Supports multiple shape configurations for different inference scenarios:
- decode_single: batch=1, seq=1
- prefill_short: batch=1, seq=512
- prefill_long: batch=1, seq=2048
- decode_batch: batch=8, seq=1

Usage:
    python benchmark_case.py                 # Use observed/default shape
    python benchmark_case.py --config decode_single
    python benchmark_case.py --config prefill_long
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import argparse
import time
from pathlib import Path
from typing import Any

# Import Model from the inline KernelBench benchmark file.
# NOTE: This file MUST be saved with a name OTHER than benchmark_case.py
# (e.g. benchmark_multi_shape.py) to avoid circular self-import.
try:
    from benchmark_case import Model
except ImportError:
    raise ImportError("Could not import Model from benchmark_case.py. Ensure you are running this from the adapter_output directory.")

# Task directory (Parent of adapter_output)
TASK_DIR = Path(__file__).parent.parent

# Shape configurations
SHAPE_CONFIGS = {shape_configs}

# Module configuration
MODULE_CONFIG = {module_config}


def get_inputs(config_name: str = "observed") -> list[torch.Tensor]:
    """Generate input tensors for the specified configuration.
    
    Args:
        config_name: Name of the shape configuration.
        
    Returns:
        List of input tensors on CUDA device.
    """
    if config_name == "observed":
        # Load actual captured inputs
        input_path = TASK_DIR / "input_tensors.pt"
        if input_path.exists():
            inputs = torch.load(input_path, map_location="cuda", weights_only=True)
            return [inp.cuda().contiguous() if isinstance(inp, torch.Tensor) else inp for inp in inputs]
    
    # Generate synthetic inputs based on config
    config = SHAPE_CONFIGS.get(config_name, SHAPE_CONFIGS.get("observed", {{}}))
    
    batch_size = config.get("batch_size", 1)
    seq_len = config.get("seq_len", 1)
    hidden_size = config.get("hidden_size", MODULE_CONFIG.get("hidden_size", 1024))
    
    # Generate input tensor
    dtype = {dtype_str}
    x = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device="cuda")
    
    return [x]








def benchmark(model: nn.Module, inputs: list, num_warmup: int = 10, num_runs: int = 100) -> float:
    """Run benchmark and return average time in milliseconds."""
    model = model.cuda().eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(*inputs)
    torch.cuda.synchronize()
    
    # Benchmark
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(*inputs)
            torch.cuda.synchronize()
    end = time.perf_counter()
    
    return (end - start) / num_runs * 1000


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark {module_name}")
    parser.add_argument("--config", type=str, default="observed",
                       choices=list(SHAPE_CONFIGS.keys()),
                       help="Shape configuration to use")
    parser.add_argument("--all", action="store_true",
                       help="Benchmark all configurations")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup runs")
    parser.add_argument("--runs", type=int, default=100, help="Benchmark runs")
    args = parser.parse_args()
    
    model = Model()
    
    if args.all:
        print(f"Benchmarking {module_name} across all configurations:\\n")
        print(f"{{'Config':<15}} {{'Time (ms)':<12}} {{'Shape'}}")
        print("-" * 50)
        
        for config_name, config in SHAPE_CONFIGS.items():
            inputs = get_inputs(config_name)
            avg_time = benchmark(model, inputs, args.warmup, args.runs)
            shape = inputs[0].shape if inputs else "N/A"
            print(f"{{config_name:<15}} {{avg_time:<12.3f}} {{shape}}")
    else:
        inputs = get_inputs(args.config)
        avg_time = benchmark(model, inputs, args.warmup, args.runs)
        print(f"Config: {{args.config}}")
        print(f"Input shape: {{inputs[0].shape if inputs else 'N/A'}}")
        print(f"Average time: {{avg_time:.3f}} ms")
'''


TRITON_WRAPPER_TEMPLATE = '''"""Triton kernel wrapper for KernelBench evaluation.

Model: {model_name}
Module: {module_name}

This file wraps a Triton kernel for evaluation.
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl
from pathlib import Path

TASK_DIR = Path(__file__).parent

{triton_kernel_code}


def _llm4llm_primary_output(value):
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            selected = _llm4llm_primary_output(item)
            if isinstance(selected, torch.Tensor):
                return selected
        return value[0] if len(value) > 0 else value
    if isinstance(value, dict):
        for item in value.values():
            selected = _llm4llm_primary_output(item)
            if isinstance(selected, torch.Tensor):
                return selected
        return next(iter(value.values())) if value else value
    return value


class Model(nn.Module):
    """Triton kernel wrapper for KernelBench."""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, *args):
        return _llm4llm_primary_output(triton_forward(*args))


def get_inputs() -> list[torch.Tensor]:
    """Load input tensors."""
    input_path = TASK_DIR / "input_tensors.pt"
    inputs = torch.load(input_path, map_location="cuda", weights_only=True)
    return [inp.cuda().contiguous() if isinstance(inp, torch.Tensor) else inp for inp in inputs]


def get_init_inputs() -> list:
    """Get initialization inputs."""
    return []


def get_model() -> nn.Module:
    """Get the model instance."""
    return Model()


if __name__ == "__main__":
    import time
    
    model = get_model().cuda().eval()
    inputs = get_inputs()
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(*inputs)
    torch.cuda.synchronize()
    
    # Benchmark
    num_runs = 100
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(*inputs)
            torch.cuda.synchronize()
    end = time.perf_counter()
    
    print(f"Average time: {{(end - start) / num_runs * 1000:.3f}} ms")
'''


class BenchmarkGenerator:
    """Generate KernelBench-compatible benchmark files.
    
    Reads task artifacts and generates wrapper files that conform
    to the KernelBench evaluation API.
    
    Features:
    - Multi-shape support for different inference scenarios
    - Integration with shape analyzer
    - Weight loading for stateful modules
    
    Example:
        >>> generator = BenchmarkGenerator()
        >>> generator.generate(task_dir="./workspace/llama3/LlamaAttention/0")
        >>> generator.generate_multi_shape(task_dir, with_analysis=True)
    """
    
    def __init__(self, kernelbench_path: str | Path | None = None):
        """Initialize the generator.
        
        Args:
            kernelbench_path: Path to the KernelBench installation (optional).
        """
        self.kernelbench_path = Path(kernelbench_path) if kernelbench_path else None
    
    def generate(
        self,
        task_dir: str | Path,
        output_name: str = "benchmark_case.py",
    ) -> Path:
        """Generate a simple KernelBench-compatible benchmark file.
        
        Inlines the extracted module source to work with KernelBench's exec()-based loader.
        
        Args:
            task_dir: Path to the task artifact directory.
            output_name: Name of the output file.
            
        Returns:
            Path to the generated benchmark file.
        """
        task_dir = Path(task_dir)
        
        # Create adapter output folder
        output_dir = task_dir / "adapter_output"
        output_dir.mkdir(exist_ok=True)
        
        # Load metadata
        meta_path = task_dir / "meta_data.json"
        with open(meta_path, "r") as f:
            metadata = json.load(f)
        
        model_name = metadata.get("model_name", "model")
        module_name = metadata.get("module_name", metadata.get("module_type", "Module"))
        kernel_id = metadata.get("kernel_id", 0)
        input_shapes = metadata.get("input_shapes", [[1, 1, 896]])
        input_dtypes = metadata.get("input_dtypes", ["torch.float32"])
        
        # Generate class name
        class_name = f"Extracted{module_name}"

        # Read extracted source and inline it
        source_path = task_dir / "extract_source.py"
        with open(source_path, "r") as f:
            extract_source = f.read()
        
        # Remove duplicate imports that conflict with template
        lines_to_remove = [
            'from __future__ import annotations',
            'import torch',
            'from torch import Tensor',
            'import inspect',
            'import torch.nn as nn',
            'import torch.nn.functional as F',
            'import math',
            'from typing import Optional, Tuple',
            'from typing import Optional, Tuple, Any',
            'from typing import Optional, Tuple, Any, Union',
            'from typing import Optional, Tuple, Any, Union, Callable',
            'from pathlib import Path',
            'import json',
        ]
        lines = extract_source.split('\n')
        filtered_lines = []
        # Track when we hit the helper functions section — strip everything after
        in_helpers = False
        for line in lines:
            stripped = line.strip()
            # Remove exact import matches
            if stripped in lines_to_remove:
                continue
            # Remove old-style _Original imports (backwards compat)
            if stripped.startswith('from ') and ' as _Original' in stripped:
                continue
            # Stop at helper functions section (not needed for KernelBench)
            if stripped == '# HELPER FUNCTIONS TO LOAD AND TEST':
                in_helpers = True
            if in_helpers:
                continue
            # Also stop at standalone load/test functions
            if stripped.startswith('def load_original_module('):
                in_helpers = True
                continue
            filtered_lines.append(line)

        extract_source = '\n'.join(filtered_lines)

        # Avoid prompt/reference drift from uninitialized direct parameters such as
        # Mamba A_log/D: both benchmark generation and prompt-side reference should
        # see the same safe initializer rewrite.
        extract_source = rewrite_safe_empty_initializers(extract_source)

        # Build a wrapper input spec from captured inputs when available.
        captured_input_spec = _load_captured_input_spec(task_dir)
        if not captured_input_spec:
            captured_input_spec = _build_fallback_input_spec(input_shapes, input_dtypes)

        # Refresh shape/dtype metadata from the captured spec so kwargs-only modules
        # still expose a meaningful interface and precision.
        spec_shapes: list[list[int]] = []
        spec_dtypes: list[str] = []
        for entry in captured_input_spec:
            _collect_tensor_metadata(entry.get("value", {}), spec_shapes, spec_dtypes)
        if spec_shapes:
            input_shapes = spec_shapes
        if spec_dtypes:
            input_dtypes = spec_dtypes

        eval_dtype = _infer_eval_dtype(captured_input_spec, input_dtypes)

        # Generate benchmark file with inlined source
        content = BENCHMARK_TEMPLATE_INLINE.format(
            model_name=model_name,
            module_name=module_name,
            kernel_id=kernel_id,
            class_name=class_name,
            extract_source=extract_source,
            captured_input_spec=repr(captured_input_spec),
            input_shapes=repr(input_shapes),
            input_dtypes=repr(input_dtypes),
            eval_dtype=eval_dtype,
        )
        
        output_path = output_dir / output_name
        with open(output_path, "w") as f:
            f.write(content)
        
        return output_path
    
    def generate_multi_shape(
        self,
        task_dir: str | Path,
        output_name: str = "benchmark_case.py",
        with_analysis: bool = True,
    ) -> Path:
        """Generate a multi-shape benchmark file.
        
        Args:
            task_dir: Path to the task artifact directory.
            output_name: Name of the output file.
            with_analysis: Run shape analysis to generate configs.
            
        Returns:
            Path to the generated benchmark file.
        """
        task_dir = Path(task_dir)
        
        # Load metadata
        meta_path = task_dir / "meta_data.json"
        with open(meta_path, "r") as f:
            metadata = json.load(f)
        
        model_name = metadata.get("model_name", "model")
        module_name = metadata.get("module_name", metadata.get("module_type", "Module"))
        kernel_id = metadata.get("kernel_id", 0)
        config = metadata.get("config", {})
        input_dtypes = metadata.get("input_dtypes", ["torch.float16"])
        
        # Get shape configurations
        if with_analysis:
            shape_configs = self._get_shape_configs_from_analysis(task_dir, metadata)
        else:
            shape_configs = self._get_default_shape_configs(metadata)
        
        # Generate class name
        class_name = f"Extracted{module_name}"
        import_statement = f"from extract_source import {class_name}"
        
        # Determine dtype
        dtype_str = self._get_dtype_str(input_dtypes[0] if input_dtypes else "torch.float16")
        
        # Generate benchmark file
        content = MULTI_SHAPE_BENCHMARK_TEMPLATE.format(
            model_name=model_name,
            module_name=module_name,
            kernel_id=kernel_id,
            class_name=class_name,
            import_statement=import_statement,
            shape_configs=json.dumps(shape_configs, indent=4),
            module_config=json.dumps(config, indent=4),
            dtype_str=dtype_str,
        )
        
        # Create adapter output folder
        output_dir = task_dir / "adapter_output"
        output_dir.mkdir(exist_ok=True)
        
        output_path = output_dir / output_name
        with open(output_path, "w") as f:
            f.write(content)
        
        return output_path
    
    def _get_shape_configs_from_analysis(
        self,
        task_dir: Path,
        metadata: dict,
    ) -> dict[str, dict]:
        """Get shape configurations from shape analysis."""
        try:
            from llm4llm.extractor.shape_analyzer import analyze_task_dir
            analysis = analyze_task_dir(task_dir)
            
            # Convert benchmark configs to dict
            configs = {}
            for config in analysis.benchmark_configs:
                name = config.pop("name", f"config_{len(configs)}")
                configs[name] = config
            
            return configs
            
        except Exception:
            # Fallback to default configs
            return self._get_default_shape_configs(metadata)
    
    def _get_default_shape_configs(self, metadata: dict) -> dict[str, dict]:
        """Get default shape configurations."""
        config = metadata.get("config", {})
        input_shapes = metadata.get("input_shapes", [[1, 1, 1024]])
        
        hidden_size = config.get("hidden_size", input_shapes[0][-1] if input_shapes else 1024)
        
        return {
            "observed": {
                "batch_size": input_shapes[0][0] if input_shapes else 1,
                "seq_len": input_shapes[0][1] if input_shapes and len(input_shapes[0]) > 1 else 1,
                "hidden_size": hidden_size,
            },
            "decode_single": {
                "batch_size": 1,
                "seq_len": 1,
                "hidden_size": hidden_size,
            },
            "prefill_short": {
                "batch_size": 1,
                "seq_len": 512,
                "hidden_size": hidden_size,
            },
            "prefill_long": {
                "batch_size": 1,
                "seq_len": 2048,
                "hidden_size": hidden_size,
            },
            "decode_batch": {
                "batch_size": 8,
                "seq_len": 1,
                "hidden_size": hidden_size,
            },
        }
    
    def _get_dtype_str(self, dtype: str) -> str:
        """Convert dtype string to torch dtype expression."""
        dtype_map = {
            "torch.float16": "torch.float16",
            "torch.float32": "torch.float32",
            "torch.bfloat16": "torch.bfloat16",
            "torch.int8": "torch.int8",
        }
        return dtype_map.get(dtype, "torch.float16")
    
    def generate_triton_wrapper(
        self,
        task_dir: str | Path,
        triton_kernel_code: str,
        output_name: str = "triton_benchmark.py",
    ) -> Path:
        """Generate a Triton kernel wrapper for KernelBench.
        
        Args:
            task_dir: Path to the task artifact directory.
            triton_kernel_code: The Triton kernel code to wrap.
            output_name: Name of the output file.
            
        Returns:
            Path to the generated wrapper file.
        """
        task_dir = Path(task_dir)
        
        # Load metadata
        meta_path = task_dir / "meta_data.json"
        with open(meta_path, "r") as f:
            metadata = json.load(f)
        
        model_name = metadata.get("model_name", "model")
        module_name = metadata.get("module_name", metadata.get("module_type", "Module"))
        
        # Generate wrapper
        content = TRITON_WRAPPER_TEMPLATE.format(
            model_name=model_name,
            module_name=module_name,
            triton_kernel_code=triton_kernel_code,
        )
        
        output_path = task_dir / output_name
        with open(output_path, "w") as f:
            f.write(content)
        
        return output_path
    
    def validate_structure(self, task_dir: str | Path) -> dict[str, bool]:
        """Validate that a task directory has all required files.
        
        Args:
            task_dir: Path to the task directory.
            
        Returns:
            Dictionary of file presence checks.
        """
        task_dir = Path(task_dir)
        
        required_files = [
            "input_tensors.pt",
            "meta_data.json",
            "extract_source.py",
        ]
        
        return {
            f: (task_dir / f).exists()
            for f in required_files
        }
    
    def create_kernelbench_compatible_dir(
        self,
        task_dir: str | Path,
        output_dir: str | Path | None = None,
        multi_shape: bool = True,
    ) -> Path:
        """Create a directory that looks like a native KernelBench example.
        
        Args:
            task_dir: Source task directory.
            output_dir: Output directory (defaults to task_dir/kernelbench).
            multi_shape: Generate multi-shape benchmark.
            
        Returns:
            Path to the KernelBench-compatible directory.
        """
        task_dir = Path(task_dir)
        output_dir = Path(output_dir) if output_dir else task_dir / "kernelbench"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        import shutil
        
        # Copy required files
        for file in ["input_tensors.pt", "meta_data.json", "extract_source.py", "module_state.pt"]:
            src = task_dir / file
            if src.exists():
                shutil.copy2(src, output_dir / file)
        
        # Generate benchmark file
        if multi_shape:
            self.generate_multi_shape(output_dir, "benchmark_case.py")
        else:
            self.generate(output_dir, "benchmark_case.py")
        
        return output_dir
