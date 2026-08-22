"""Dynamic module extraction using hooks-based capture and source inspection.

This module provides extraction for complex modules (like Attention, FeedForward)
that cannot be traced by torch.fx due to dynamic control flow.

Strategy:
1. Use forward hooks to capture actual inputs/outputs
2. Use inspect.getsource() to get the actual forward code
3. Inline all dependencies (methods, external functions, custom classes)
4. Produce a self-contained nn.Module subclass with explicit forward()
"""

from __future__ import annotations

import torch
from torch import nn
from dataclasses import dataclass
from typing import Any
from pathlib import Path
import json
import copy
import inspect
import textwrap
import re
import ast
import sys
import builtins
import math


@dataclass
class ExtractedModule:
    """Result of dynamic extraction."""
    module: nn.Module
    module_type: str
    captured_inputs: list[tuple]
    captured_outputs: list[Any]
    config: dict[str, Any]
    source_code: str
    class_source: str  # Full class source code


# Standard nn modules that don't need custom class inlining
_STANDARD_NN_MODULES = {
    # Linear & Conv
    nn.Linear, nn.Bilinear,
    nn.Conv1d, nn.Conv2d, nn.Conv3d,
    nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d,
    # Normalization
    nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
    nn.GroupNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
    nn.RMSNorm,
    # Pooling — must list explicitly to avoid inlining private _MaxPoolNd base class
    nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
    nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d,
    nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d,
    nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d,
    # Embedding
    nn.Embedding, nn.EmbeddingBag,
    # Dropout
    nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout,
    # Activations
    nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.PReLU, nn.ELU, nn.CELU, nn.SELU,
    nn.SiLU, nn.GELU, nn.Mish, nn.Tanh, nn.Sigmoid, nn.Softmax, nn.LogSoftmax,
    nn.Hardswish, nn.Hardsigmoid, nn.Hardtanh,
    # Padding
    nn.ZeroPad2d, nn.ReflectionPad1d, nn.ReflectionPad2d, nn.ReplicationPad1d, nn.ReplicationPad2d,
    nn.ConstantPad1d, nn.ConstantPad2d, nn.ConstantPad3d,
    # Containers
    nn.ModuleList, nn.Sequential, nn.ModuleDict,
    nn.Identity,
    # Recurrent
    nn.LSTM, nn.GRU, nn.RNN,
}


def _strip_logger_calls(source: str) -> str:
    """Replace logger.*(…) calls with 'pass', handling multi-line calls and ')' inside strings.

    The naive regex ``r'logger\\.\\w+\\s*\\([^)]*\\)'`` breaks when string
    arguments contain ')' (for example
    ``logger.warning_once("one of `(name1, name2)` is None")``).
    This function uses balanced-parenthesis scanning instead.
    """
    _LOGGER_CALL = re.compile(r'([ \t]*)logger\.\w+\s*\(')
    out_lines = []
    lines = source.split('\n')
    i = 0
    while i < len(lines):
        m = _LOGGER_CALL.match(lines[i])
        if m:
            indent = m.group(1)
            # Count parens to find the end of this call
            depth = 0
            j = i
            while j < len(lines):
                for ch in lines[j]:
                    if ch == '(':
                        depth += 1
                    elif ch == ')':
                        depth -= 1
                        if depth == 0:
                            break
                if depth == 0:
                    break
                j += 1
            out_lines.append(f'{indent}pass')
            i = j + 1
        else:
            out_lines.append(lines[i])
            i += 1
    return '\n'.join(out_lines)


def _simplify_fast_path_available(source: str) -> str:
    """Replace `is_fast_path_available = all((…))` with `is_fast_path_available = False`.

    Mamba's forward() does:
        is_fast_path_available = all(
            (selective_state_update, selective_scan_fn, causal_conv1d_fn, …)
        )
    These names are module-level globals that are None without the mamba-ssm package.
    Since we always want the pure-Python slow path, replace the whole expression with False.
    """
    pattern = re.compile(r'is_fast_path_available\s*=\s*all\s*\(')
    lines = source.split('\n')
    out_lines = []
    i = 0
    while i < len(lines):
        m = pattern.search(lines[i])
        if m:
            indent = re.match(r'(\s*)', lines[i]).group(1)
            # Consume until the balanced closing ')' of all(...)
            depth = 0
            j = i
            while j < len(lines):
                for ch in lines[j]:
                    if ch == '(':
                        depth += 1
                    elif ch == ')':
                        depth -= 1
                        if depth == 0:
                            break
                if depth == 0:
                    break
                j += 1
            out_lines.append(f'{indent}is_fast_path_available = False  # external CUDA kernels not available')
            i = j + 1
        else:
            out_lines.append(lines[i])
            i += 1
    out = '\n'.join(out_lines)
    if 'is_fast_path_available' in out and 'is_fast_path_available =' not in out:
        out = 'is_fast_path_available = False  # external CUDA kernels not available\n' + out
    return out


def _is_literal_value(value: Any) -> bool:
    """Return True for values that can be embedded safely as Python literals."""
    if isinstance(value, (type(None), bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_literal_value(v) for v in value)
    if isinstance(value, dict):
        return all(_is_literal_value(k) and _is_literal_value(v) for k, v in value.items())
    return False

def _python_literal_expr(value: Any) -> str:
    """Serialize a Python literal, preserving inf/nan inside nested containers."""
    if value is None or isinstance(value, (bool, int, str)):
        return repr(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "float('nan')"
        if math.isinf(value):
            return "float('inf')" if value > 0 else "-float('inf')"
        return repr(value)
    if isinstance(value, list):
        return '[' + ', '.join(_python_literal_expr(v) for v in value) + ']'
    if isinstance(value, tuple):
        if len(value) == 1:
            return '(' + _python_literal_expr(value[0]) + ',)'
        return '(' + ', '.join(_python_literal_expr(v) for v in value) + ')'
    if isinstance(value, dict):
        items = ', '.join(f"{_python_literal_expr(k)}: {_python_literal_expr(v)}" for k, v in value.items())
        return '{' + items + '}'
    return repr(value)


def _collect_literal_attrs(obj: Any) -> dict[str, Any]:
    """Collect non-private literal attributes from an object."""
    attrs: dict[str, Any] = {}
    for attr_name in dir(obj):
        if attr_name.startswith("_"):
            continue
        try:
            value = getattr(obj, attr_name)
        except Exception:
            continue
        if callable(value):
            continue
        if _is_literal_value(value):
            attrs[attr_name] = value
    return attrs


def _build_config_stub_expr(config_obj: Any) -> str | None:
    """Build a minimal executable config stub expression from a config-like object."""
    if config_obj is None:
        return None
    attrs = _collect_literal_attrs(config_obj)
    if not attrs:
        return None
    attrs_repr = ", ".join(f"{repr(k)}: {repr(v)}" for k, v in sorted(attrs.items()))
    return f"type('_Config', (), {{{attrs_repr}}})()"


def _serialize_captured_value(value: Any, name: str | None = None) -> dict[str, Any]:
    """Serialize a captured input value for metadata/debugging."""
    if isinstance(value, torch.Tensor):
        return {
            "kind": "tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "name": name,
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
        return {"kind": "list", "items": [_serialize_captured_value(v, name=name) for v in value]}
    if isinstance(value, tuple):
        return {"kind": "tuple", "items": [_serialize_captured_value(v, name=name) for v in value]}
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            if _is_literal_value(k):
                items.append({"key": k, "value": _serialize_captured_value(v, name=str(k))})
        return {"kind": "dict", "items": items}
    return {"kind": "none", "source_type": type(value).__name__}


def _collect_tensor_metadata(value_spec: dict[str, Any], shapes: list[list[int]], dtypes: list[str]) -> None:
    """Collect tensor shapes/dtypes recursively from a captured-value spec."""
    kind = value_spec.get("kind")
    if kind == "tensor":
        shapes.append(list(value_spec.get("shape", [])))
        dtypes.append(value_spec.get("dtype", "torch.float32"))
        return
    if kind in {"list", "tuple"}:
        for item in value_spec.get("items", []):
            _collect_tensor_metadata(item, shapes, dtypes)
        return
    if kind == "dict":
        for item in value_spec.get("items", []):
            _collect_tensor_metadata(item.get("value", {}), shapes, dtypes)


class DynamicExtractor:
    """Extract complex modules using runtime capture and source inspection.

    Produces self-contained extract_source.py files where:
    - The class inherits from nn.Module (not the original class)
    - The forward() method is actual executable code
    - All private helper methods are included as class methods
    - External function dependencies are inlined at module level
    - Custom child module class definitions are inlined at module level
    """

    def __init__(self, num_capture_runs: int = 3):
        self.num_capture_runs = num_capture_runs

    def _get_module_config(self, module: nn.Module) -> dict[str, Any]:
        """Extract configuration from module attributes."""
        config = {}

        config_attrs = [
            "hidden_size", "num_attention_heads", "num_key_value_heads",
            "head_dim", "num_key_value_groups", "scaling", "attention_dropout",
            "is_causal", "layer_idx", "sliding_window", "rope_theta",
            "intermediate_size", "hidden_act", "eps", "rms_norm_eps",
        ]

        for attr in config_attrs:
            if hasattr(module, attr):
                val = getattr(module, attr)
                if isinstance(val, (int, float, str, bool, type(None))):
                    config[attr] = val

        if hasattr(module, "config"):
            cfg = module.config
            for attr in config_attrs:
                if hasattr(cfg, attr) and attr not in config:
                    val = getattr(cfg, attr)
                    if isinstance(val, (int, float, str, bool, type(None))):
                        config[attr] = val

        return config

    def _get_class_source(self, module: nn.Module) -> str:
        """Get the full class source code."""
        try:
            return inspect.getsource(type(module))
        except (TypeError, OSError):
            return "# Source code not available"

    def _get_forward_source(self, module: nn.Module) -> str:
        """Get the forward method source code."""
        try:
            return inspect.getsource(module.forward)
        except (TypeError, OSError):
            try:
                return inspect.getsource(type(module).forward)
            except (TypeError, OSError):
                return "# Forward source not available"

    def _get_submodule_info(self, module: nn.Module) -> dict[str, str]:
        """Get info about all submodules."""
        submodules = {}
        for name, child in module.named_modules():
            if name == "":
                continue
            child_type = type(child).__name__
            if hasattr(child, "weight") and hasattr(child.weight, "shape"):
                shape_str = str(tuple(child.weight.shape))
                submodules[name] = f"{child_type}{shape_str}"
            else:
                submodules[name] = child_type
        return submodules

    def _capture_inputs_outputs(
        self,
        module: nn.Module,
        input_fn: callable = None,
        model: nn.Module | None = None,
        run_fn: callable = None,
    ) -> tuple[list[tuple], list[Any]]:
        """Capture actual inputs and outputs during forward passes."""
        captured_inputs = []
        captured_outputs = []

        def capture_hook(mod, args, kwargs, output):
            cloned_args = tuple(
                a.detach().clone().cpu() if isinstance(a, torch.Tensor) else a
                for a in args
            )
            cloned_kwargs = {
                k: v.detach().clone().cpu() if isinstance(v, torch.Tensor) else v
                for k, v in kwargs.items()
            }

            if isinstance(output, torch.Tensor):
                cloned_output = output.detach().clone().cpu()
            elif isinstance(output, tuple):
                cloned_output = tuple(
                    o.detach().clone().cpu() if isinstance(o, torch.Tensor) else o
                    for o in output
                )
            else:
                cloned_output = output

            captured_inputs.append((cloned_args, cloned_kwargs))
            captured_outputs.append(cloned_output)

        handle = module.register_forward_hook(capture_hook, with_kwargs=True)

        try:
            for _ in range(self.num_capture_runs):
                with torch.no_grad():
                    if run_fn is not None:
                        _ = run_fn(model)
                    elif model is not None:
                        inputs = input_fn()
                        if hasattr(inputs, "keys"):
                            _ = model(**dict(inputs))
                        elif isinstance(inputs, torch.Tensor):
                            _ = model(inputs)
                        else:
                            _ = model(*inputs)
                    else:
                        inputs = input_fn()
                        if hasattr(inputs, "keys"):
                            _ = module(**dict(inputs))
                        elif isinstance(inputs, tuple):
                            _ = module(*inputs)
                        else:
                            _ = module(inputs)
        finally:
            handle.remove()

        return captured_inputs, captured_outputs

    # ================================================================
    # Dependency collection helpers
    # ================================================================

    def _collect_class_methods(self, module: nn.Module) -> dict[str, str]:
        """Get all non-dunder methods defined on the module's class (not inherited from nn.Module).

        Returns dict of {method_name: dedented_source_code}.
        """
        cls = type(module)
        nn_module_methods = set(dir(nn.Module))
        methods = {}

        for name, func in inspect.getmembers(cls, predicate=inspect.isfunction):
            # Skip dunder methods
            if name.startswith("__") and name.endswith("__"):
                continue
            # Skip forward (handled separately)
            if name == "forward":
                continue
            # Skip known noise/external-dependency-only methods
            if name in self._SKIP_METHODS:
                continue
            # Skip methods inherited from nn.Module
            if name in nn_module_methods:
                # But include it if it's overridden in this class or its non-nn.Module parents
                if name not in cls.__dict__:
                    # Check MRO: is it defined in a class between cls and nn.Module?
                    found_in_custom = False
                    for parent in cls.__mro__[1:]:
                        if parent is nn.Module:
                            break
                        if name in parent.__dict__:
                            found_in_custom = True
                            break
                    if not found_in_custom:
                        continue

            try:
                source = inspect.getsource(func)
                source = textwrap.dedent(source)
                methods[name] = source
            except (TypeError, OSError):
                continue

        return methods

    # Stdlib module prefixes — never inline these
    _STDLIB_MODULES = frozenset({
        "functools", "collections", "itertools", "operator", "abc",
        "typing", "types", "copy", "enum", "dataclasses", "contextlib",
        "warnings", "logging", "os", "sys", "io", "re", "json",
        "math", "random", "pathlib", "inspect", "importlib",
    })

    # Known no-op / utility functions that should NOT be inlined
    _SKIP_FUNCTIONS = frozenset({
        "deprecate", "deprecation_message", "deprecate_kwarg",
        "is_torch_npu_available", "is_torch_version", "is_torch_available",
        "is_torchdynamo_compiling", "is_torch_xla_available",
        "is_xformers_available", "_xformers_available",
        "is_flash_attn_available", "is_flash_attn_greater_or_equal",
        "is_flash_attn_greater_or_equal_2_10",
        "logger", "logging", "get_logger",
        "add_start_docstrings", "add_start_docstrings_to_model_forward",
        "add_code_sample_docstrings", "replace_return_docstrings",
        "requires_backends",
        # Attention dispatch machinery — keep ALL_ATTENTION_FUNCTIONS dict stub out,
        # but allow eager_attention_forward to be inlined (it's a regular function)
        "ALL_ATTENTION_FUNCTIONS", "flash_attention_forward",
        # Mamba / SSM external CUDA kernel stubs — not available without mamba-ssm package
        "_lazy_load_causal_conv1d", "is_causal_conv1d_available", "is_kernels_available",
        "is_mambapy_available", "selective_state_update", "selective_scan_fn",
        "mamba_inner_fn", "causal_conv1d_fn", "causal_conv1d_update",
        "_causal_conv1d_cache", "_kernels_available", "_is_package_available",
        # pscan (mambapy parallel scan) — external package
        "pscan",
    })

    # Methods that should never be inlined (noise / external-dependency-only methods)
    _SKIP_METHODS = frozenset({
        "warn_slow_implementation",  # Mamba: logger.warning_once only, not needed for inference
    })

    def _collect_external_functions(
        self,
        module: nn.Module,
        forward_source: str,
        method_sources: dict[str, str],
    ) -> dict[str, str]:
        """Find and collect external function/constant dependencies.

        Only collects functions and constants (NOT classes — those go through
        _collect_child_class_sources). Exception: torch.autograd.Function subclasses
        are converted to standalone forward functions.

        Filters out stdlib, torch internals, and known no-op utility functions.
        """
        all_source = forward_source + "\n" + "\n".join(method_sources.values())

        # Find all function-call-like names: name(
        call_pattern = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*\(')
        name_pattern = re.compile(r'\b([A-Z_][A-Z0-9_]{2,})\b')  # CONSTANTS
        # Also detect bare function name assignments: `x = func_name` or `x: Type = func_name`
        assign_pattern = re.compile(r'=\s+([a-z_][a-z0-9_]+)\s*(?:#|$)', re.MULTILINE)

        candidates = (set(call_pattern.findall(all_source))
                      | set(name_pattern.findall(all_source))
                      | set(assign_pattern.findall(all_source)))

        # Filter out known names
        skip_names = {
            "self", "super", "torch", "nn", "F", "math", "print", "len", "range",
            "int", "float", "str", "bool", "list", "tuple", "dict", "set",
            "isinstance", "hasattr", "getattr", "setattr", "type", "zip", "enumerate",
            "min", "max", "abs", "sum", "any", "all", "map", "filter", "sorted",
            "None", "True", "False", "not", "and", "or", "if", "else", "for",
            "return", "import", "from", "class", "def", "raise", "try", "except",
            "Optional", "Tuple", "Any", "Union", "List", "Dict",
            "Tensor", "Parameter", "Callable",
            "partial",  # functools.partial — always skip
            "contiguous", "clone", "detach", "view", "reshape", "permute",
            "transpose", "unsqueeze", "squeeze", "expand", "chunk", "cat",
            "zeros", "ones", "empty", "randn", "arange", "zeros_like",
        }
        builtin_names = set(dir(builtins))

        candidates -= skip_names
        candidates -= builtin_names
        candidates -= self._SKIP_FUNCTIONS

        # Also skip method names we already collected
        candidates -= set(method_sources.keys())

        # Look up candidates in the module's source module
        cls = type(module)
        source_module_name = cls.__module__
        source_mod = sys.modules.get(source_module_name)

        collected = {}
        visited = set()

        def _is_stdlib(obj) -> bool:
            """Check if an object comes from stdlib."""
            mod = getattr(obj, "__module__", "") or ""
            return any(mod == prefix or mod.startswith(prefix + ".")
                       for prefix in self._STDLIB_MODULES)

        def _collect_recursive(name: str, depth: int = 0):
            if depth > 2 or name in visited:
                return
            visited.add(name)

            obj = None
            if source_mod and hasattr(source_mod, name):
                obj = getattr(source_mod, name)

            if obj is None:
                return

            # Skip torch/nn builtins
            obj_module = getattr(obj, "__module__", "") or ""
            if obj_module.startswith(("torch.", "torch_")) and not obj_module.startswith("torch.autograd"):
                return

            # Skip stdlib
            if _is_stdlib(obj):
                return

            try:
                # Handle autograd.Function → extract just the forward
                if inspect.isclass(obj) and issubclass(obj, torch.autograd.Function):
                    try:
                        fwd_src = inspect.getsource(obj.forward)
                        fwd_src = textwrap.dedent(fwd_src)
                        func_name = f"_{name}_forward"
                        fwd_src = re.sub(r'@staticmethod\s*\n\s*', '', fwd_src)
                        fwd_src = re.sub(r'def forward\(ctx,\s*', f'def {func_name}(', fwd_src)
                        fwd_src = re.sub(r'\s*ctx\.save_for_backward\(.*?\)\n', '\n', fwd_src)
                        fwd_src = re.sub(r'\s*ctx\.\w+\s*=.*?\n', '\n', fwd_src)
                        collected[func_name] = fwd_src
                        collected[f"# {name}.apply → {func_name}"] = ""
                    except (TypeError, OSError):
                        pass
                    return

                # Skip ALL other classes — they're handled by _collect_child_class_sources
                if inspect.isclass(obj):
                    return

                # Constants
                if isinstance(obj, (int, float, str, bool)):
                    collected[name] = f"{name} = {repr(obj)}"
                    return

                # Functions only
                if not (inspect.isfunction(obj) or inspect.isbuiltin(obj)):
                    return

                src = inspect.getsource(obj)
                src = textwrap.dedent(src)
                collected[name] = src

                # Recurse into this function's dependencies (1 more level)
                if depth < 2:
                    sub_calls = set(call_pattern.findall(src)) | set(name_pattern.findall(src))
                    sub_calls -= skip_names
                    sub_calls -= builtin_names
                    sub_calls -= self._SKIP_FUNCTIONS
                    sub_calls -= visited
                    for sub_name in sub_calls:
                        _collect_recursive(sub_name, depth + 1)

            except (TypeError, OSError):
                pass

        for name in candidates:
            _collect_recursive(name)

        return collected

    def _strip_decorators(self, source: str) -> str:
        """Strip decorator lines from a class or function source."""
        lines = source.split("\n")
        result = []
        i = 0
        while i < len(lines):
            stripped = lines[i].lstrip()
            if stripped.startswith("@"):
                # Skip this decorator line (and any continuation lines)
                # Handle multi-line decorators: @decorator(\n    arg\n)
                paren_depth = stripped.count("(") - stripped.count(")")
                i += 1
                while paren_depth > 0 and i < len(lines):
                    paren_depth += lines[i].count("(") - lines[i].count(")")
                    i += 1
                continue
            result.append(lines[i])
            i += 1
        return "\n".join(result)

    def _collect_child_class_sources(self, module: nn.Module) -> dict[str, str]:
        """Get source code for custom (non-standard) child module classes.

        Walks module.named_modules() and for types not in _STANDARD_NN_MODULES,
        gets inspect.getsource(type(child)). Deduplicates by class name.
        Strips decorators since they often reference unavailable imports.
        Filters out stdlib classes (functools.partial, etc.).

        Returns dict of {ClassName: source_code}.
        """
        collected = {}

        def _is_stdlib_class(cls) -> bool:
            mod = getattr(cls, "__module__", "") or ""
            return any(mod == prefix or mod.startswith(prefix + ".")
                       for prefix in self._STDLIB_MODULES)

        for name, child in module.named_modules():
            if name == "":
                continue
            child_cls = type(child)
            cls_name = child_cls.__name__

            if child_cls in _STANDARD_NN_MODULES:
                continue
            if cls_name in collected:
                continue
            if _is_stdlib_class(child_cls):
                continue

            try:
                src = inspect.getsource(child_cls)
                src = textwrap.dedent(src)
                src = self._strip_decorators(src)
                collected[cls_name] = src
            except (TypeError, OSError):
                collected[cls_name] = f"# Source not available for {cls_name}"

        # Also check non-module callable attributes (processor objects, etc.)
        for attr_name, val in module.__dict__.items():
            if attr_name.startswith("_"):
                continue
            if val is None or isinstance(val, (int, float, bool, str, torch.Tensor)):
                continue
            if isinstance(val, nn.Module):
                continue
            if callable(val) and hasattr(val, "__class__"):
                cls = type(val)
                cls_name = cls.__name__
                if cls_name in collected or cls_name == "function":
                    continue
                if _is_stdlib_class(cls):
                    continue
                try:
                    src = inspect.getsource(cls)
                    src = textwrap.dedent(src)
                    src = self._strip_decorators(src)
                    collected[cls_name] = src
                except (TypeError, OSError):
                    pass

        return collected

    # ================================================================
    # Submodule reconstruction
    # ================================================================

    def _reconstruct_submodule(
        self,
        name: str,
        child: nn.Module,
        custom_classes: dict[str, str],
        indent: str = "        ",
    ) -> list[str]:
        """Generate __init__ lines to reconstruct a single submodule.

        Returns list of code lines (without leading indent - caller adds it).
        """
        lines = []

        if isinstance(child, nn.Linear):
            bias = child.bias is not None
            lines.append(
                f"self.{name} = nn.Linear({child.in_features}, {child.out_features}, bias={bias})"
            )
        elif isinstance(child, nn.Conv1d):
            bias = child.bias is not None
            lines.append(
                f"self.{name} = nn.Conv1d({child.in_channels}, {child.out_channels}, "
                f"{child.kernel_size}, stride={child.stride}, padding={child.padding}, "
                f"dilation={child.dilation}, groups={child.groups}, bias={bias})"
            )
        elif isinstance(child, nn.Conv2d):
            bias = child.bias is not None
            lines.append(
                f"self.{name} = nn.Conv2d({child.in_channels}, {child.out_channels}, "
                f"{child.kernel_size}, stride={child.stride}, padding={child.padding}, "
                f"dilation={child.dilation}, groups={child.groups}, bias={bias})"
            )
        elif isinstance(child, nn.Conv3d):
            bias = child.bias is not None
            lines.append(
                f"self.{name} = nn.Conv3d({child.in_channels}, {child.out_channels}, "
                f"{child.kernel_size}, stride={child.stride}, padding={child.padding}, "
                f"dilation={child.dilation}, groups={child.groups}, bias={bias})"
            )
        elif isinstance(child, nn.LayerNorm):
            lines.append(
                f"self.{name} = nn.LayerNorm({list(child.normalized_shape)}, eps={child.eps})"
            )
        elif isinstance(child, nn.BatchNorm1d):
            lines.append(
                f"self.{name} = nn.BatchNorm1d({child.num_features}, eps={child.eps}, "
                f"momentum={child.momentum})"
            )
        elif isinstance(child, nn.BatchNorm2d):
            lines.append(
                f"self.{name} = nn.BatchNorm2d({child.num_features}, eps={child.eps}, "
                f"momentum={child.momentum})"
            )
        elif isinstance(child, nn.GroupNorm):
            lines.append(
                f"self.{name} = nn.GroupNorm({child.num_groups}, {child.num_channels}, eps={child.eps})"
            )
        elif isinstance(child, nn.Embedding):
            lines.append(
                f"self.{name} = nn.Embedding({child.num_embeddings}, {child.embedding_dim})"
            )
        elif isinstance(child, nn.Dropout):
            lines.append(f"self.{name} = nn.Dropout(p={child.p})")
        elif isinstance(child, (nn.Dropout2d, nn.Dropout3d)):
            cls_name = type(child).__name__
            lines.append(f"self.{name} = nn.{cls_name}(p={child.p})")
        elif isinstance(child, nn.ReLU):
            lines.append(f"self.{name} = nn.ReLU()")
        elif isinstance(child, nn.SiLU):
            lines.append(f"self.{name} = nn.SiLU()")
        elif isinstance(child, nn.GELU):
            approx = getattr(child, "approximate", "none")
            if approx != "none":
                lines.append(f"self.{name} = nn.GELU(approximate={repr(approx)})")
            else:
                lines.append(f"self.{name} = nn.GELU()")
        elif isinstance(child, nn.Tanh):
            lines.append(f"self.{name} = nn.Tanh()")
        elif isinstance(child, nn.Sigmoid):
            lines.append(f"self.{name} = nn.Sigmoid()")
        elif isinstance(child, nn.Softmax):
            lines.append(f"self.{name} = nn.Softmax(dim={child.dim})")
        elif isinstance(child, nn.Identity):
            lines.append(f"self.{name} = nn.Identity()")
        elif isinstance(child, nn.ZeroPad2d):
            lines.append(f"self.{name} = nn.ZeroPad2d({child.padding})")
        elif isinstance(child, (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d)):
            cls_name = type(child).__name__
            lines.append(
                f"self.{name} = nn.{cls_name}({child.kernel_size}, stride={child.stride}, "
                f"padding={child.padding}, dilation={child.dilation}, "
                f"ceil_mode={child.ceil_mode})"
            )
        elif isinstance(child, (nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d)):
            cls_name = type(child).__name__
            lines.append(
                f"self.{name} = nn.{cls_name}({child.kernel_size}, stride={child.stride}, "
                f"padding={child.padding}, ceil_mode={child.ceil_mode}, "
                f"count_include_pad={child.count_include_pad})"
            )
        elif isinstance(child, (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d,
                                nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d)):
            cls_name = type(child).__name__
            lines.append(f"self.{name} = nn.{cls_name}({child.output_size})")
        elif isinstance(child, nn.ModuleList):
            # Recursively reconstruct each element
            list_items = []
            for i, sub in enumerate(child):
                sub_lines = self._reconstruct_submodule(
                    f"_tmp_{i}", sub, custom_classes, indent
                )
                if sub_lines:
                    # Extract the RHS of self._tmp_i = ...
                    rhs = sub_lines[0].replace(f"self._tmp_{i} = ", "")
                    list_items.append(rhs)
                else:
                    list_items.append(f"# {type(sub).__name__}()")

            if len(list_items) <= 3:
                items_str = ", ".join(list_items)
                lines.append(f"self.{name} = nn.ModuleList([{items_str}])")
            else:
                lines.append(f"self.{name} = nn.ModuleList([")
                for item in list_items:
                    lines.append(f"    {item},")
                lines.append("])")
        elif isinstance(child, nn.Sequential):
            seq_items = []
            for name_child, sub in child.named_children():
                sub_lines = self._reconstruct_submodule(
                    f"_tmp_{name_child}", sub, custom_classes, indent
                )
                if sub_lines:
                    rhs = sub_lines[0].replace(f"self._tmp_{name_child} = ", "")
                    seq_items.append(f"('{name_child}', {rhs})")
                else:
                    seq_items.append(f"# ('{name_child}', {type(sub).__name__}())")

            if len(seq_items) <= 3:
                items_str = ", ".join(seq_items)
                lines.append(f"self.{name} = nn.Sequential(OrderedDict([{items_str}]))")
            else:
                lines.append(f"self.{name} = nn.Sequential(OrderedDict([")
                for item in seq_items:
                    lines.append(f"    {item},")
                lines.append("]))")
        else:
            # Custom module — try to use inlined class definition
            cls_name = type(child).__name__
            if cls_name in custom_classes:
                # Try to figure out constructor args
                init_args = self._guess_custom_init_args(child)
                lines.append(f"self.{name} = {cls_name}({init_args})")
            elif (hasattr(child, "weight") and isinstance(getattr(child, "weight", None), nn.Parameter)
                  and child.weight.dim() == 1):
                # Norm-like module with 1D weight — inline class is available
                dim = child.weight.shape[0]
                eps = getattr(child, "eps", 1e-6)
                if cls_name in custom_classes:
                    lines.append(f"self.{name} = {cls_name}({dim}, eps={eps})")
                else:
                    lines.append(f"self.{name} = {cls_name}({dim}, eps={eps})  # class defined above")
            else:
                lines.append(
                    f"# self.{name}: {cls_name} — needs manual reconstruction"
                )

        return lines

    def _guess_custom_init_args(self, child: nn.Module) -> str:
        """Best-effort guess at constructor arguments for a custom module.

        Strategy:
        1. Direct attribute match on the module
        2. Parse __init__ source for nn.Linear(param, ...) patterns
        3. Infer from child Linear/Conv modules
        4. Fall back to empty string
        """
        cls = type(child)

        try:
            sig = inspect.signature(cls.__init__)
            params = list(sig.parameters.items())
            params = [(n, p) for n, p in params if n != "self"]

            if not params:
                return ""

            # Collect child Linear and Conv2d modules for dimension inference
            child_linears = []
            child_convs = []
            for sub_name, sub in child.named_children():
                if isinstance(sub, nn.Linear):
                    child_linears.append(sub)
                elif isinstance(sub, nn.Conv2d):
                    child_convs.append((sub_name, sub))

            # Try to parse __init__ source for param→submodule mappings
            # e.g., nn.Linear(dim_in, dim_out * 2) → dim_in=in_features, dim_out=out_features//2
            param_to_value = {}
            try:
                init_src = inspect.getsource(cls.__init__)
                # Look for nn.Linear(param_name, ...) patterns
                for linear in child_linears:
                    # Match: nn.Linear(X, Y, ...) where X or Y might be param names
                    lin_match = re.search(
                        r'nn\.Linear\(\s*(\w+)\s*,\s*(\w+(?:\s*\*\s*\d+)?)\s*',
                        init_src
                    )
                    if lin_match:
                        in_expr = lin_match.group(1).strip()
                        out_expr = lin_match.group(2).strip()

                        # Map param name → actual value from the Linear
                        if in_expr in [n for n, _ in params]:
                            param_to_value[in_expr] = linear.in_features
                        if out_expr in [n for n, _ in params]:
                            param_to_value[out_expr] = linear.out_features

                        # Handle dim_out * 2 → dim_out = out_features // 2
                        mult_match = re.match(r'(\w+)\s*\*\s*(\d+)', out_expr)
                        if mult_match:
                            pname = mult_match.group(1)
                            mult = int(mult_match.group(2))
                            if pname in [n for n, _ in params]:
                                param_to_value[pname] = linear.out_features // mult
                        break  # use first Linear match
            except (TypeError, OSError):
                pass

            args = []
            for param_name, param in params:
                if param_name in ("args", "kwargs"):
                    continue
                if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                    continue

                if param_name == "config":
                    cfg_expr = _build_config_stub_expr(getattr(child, "config", None))
                    if cfg_expr is not None:
                        args.append(cfg_expr)
                        continue

                # 1) Source-parsed mapping
                if param_name in param_to_value:
                    args.append(repr(param_to_value[param_name]))
                    continue

                # 2) Direct attribute match
                val = getattr(child, param_name, None)
                if val is not None and _is_literal_value(val):
                    args.append(repr(val))
                    continue

                # 2b) Bool flag inferred from presence of a Parameter attribute
                # e.g. bias=True if child.bias is an nn.Parameter (not None)
                if (param.default is not param.empty
                        and isinstance(param.default, bool)
                        and param.default is False
                        and isinstance(val, nn.Parameter)):
                    args.append('True')
                    continue

                # 3) Has a default → skip
                if param.default is not param.empty:
                    continue

                # 4) Heuristic: dimension-like params
                if param_name in ("dim", "hidden_size", "d_model", "embed_dim",
                                  "num_features", "normalized_shape", "dim_in",
                                  "in_features", "in_channels"):
                    # Try direct weight
                    if hasattr(child, "weight") and isinstance(getattr(child, "weight", None), nn.Parameter):
                        w = child.weight
                        if w.dim() == 1:
                            args.append(repr(w.shape[0]))
                            continue
                        else:
                            args.append(repr(w.shape[-1]))
                            continue
                    # Try child Linear in_features
                    if child_linears:
                        args.append(repr(child_linears[0].in_features))
                        continue
                    # Try child Conv2d in_channels (if channels = k * in_channels, try first depthwise)
                    if child_convs:
                        first_name, first_conv = child_convs[0]
                        ic = first_conv.in_channels
                        # If first conv is depthwise (in_channels == groups), actual "in_channels"
                        # might be ic // k where init uses channels = k * in_channels
                        if first_conv.in_channels == first_conv.groups and ic % 3 == 0:
                            args.append(repr(ic // 3))
                        else:
                            args.append(repr(ic))
                        continue
                    # Try known attrs
                    for attr in ["hidden_size", "dim", "in_features",
                                 "num_features", "embed_dim", "d_model"]:
                        if hasattr(child, attr):
                            args.append(repr(getattr(child, attr)))
                            break
                    else:
                        args.append("None")
                    continue

                if param_name == "kernel_size":
                    if child_convs:
                        _, first_conv = child_convs[0]
                        ks = first_conv.kernel_size
                        args.append(repr(ks[0] if isinstance(ks, tuple) else ks))
                        continue
                    args.append("None")
                    continue

                if param_name in ("num_attention_heads", "num_heads", "n_heads"):
                    # Look for grouped Conv2d: groups = k * num_heads, try last grouped conv
                    for _, conv in reversed(child_convs):
                        if conv.groups > 1 and conv.groups % 3 == 0:
                            args.append(repr(conv.groups // 3))
                            break
                        elif conv.groups > 1:
                            args.append(repr(conv.groups))
                            break
                    else:
                        args.append("None")
                    continue

                if param_name in ("dim_out", "out_features", "out_channels"):
                    if child_linears:
                        # Use last Linear's out_features as approximation
                        args.append(repr(child_linears[-1].out_features))
                        continue
                    if child_convs:
                        _, last_conv = child_convs[-1]
                        args.append(repr(last_conv.out_channels))
                        continue
                    val2 = getattr(child, param_name, None)
                    if val2 is not None:
                        args.append(repr(val2))
                        continue

                # 5) Fallback
                args.append("None")

            return ", ".join(args)
        except (ValueError, TypeError):
            return ""

    # ================================================================
    # Forward / method source handling
    # ================================================================

    def _extract_method_source(self, source: str) -> str:
        """Extract a method body from inspect.getsource() output.

        Strips decorators, dedents the source, and returns clean method code.
        """
        source = textwrap.dedent(source)

        # Strip decorators above 'def'
        lines = source.split("\n")
        start = 0
        for i, line in enumerate(lines):
            stripped = line.lstrip()
            if stripped.startswith("def "):
                start = i
                break

        return "\n".join(lines[start:])

    def _indent_method(self, source: str, indent: str = "    ") -> str:
        """Re-indent a method to be a class method (4-space indent)."""
        lines = source.split("\n")
        # The source is already dedented, so just add the class-body indent
        return "\n".join(indent + line if line.strip() else "" for line in lines)

    # ================================================================
    # Inference simplifications
    # ================================================================

    def _apply_inference_simplifications(self, source: str) -> str:
        """Apply inference-time simplifications to source code.

        Replaces compile/trace guards with constants, removes deprecation calls,
        simplifies autograd.Function.apply to direct computation.
        """
        # Compile/trace guards → False
        source = re.sub(r'is_torchdynamo_compiling\(\)', 'False', source)
        source = re.sub(r'torch\.jit\.is_tracing\(\)', 'False', source)
        source = re.sub(r'isinstance\([^,]+,\s*torch\.fx\.Proxy\)', 'False', source)

        # Hardware / feature availability checks → False
        source = re.sub(r'is_torch_npu_available\(\)', 'False', source)
        source = re.sub(r'is_torch_xla_available\(\)', 'False', source)
        source = re.sub(r'is_xformers_available\(\)', 'False', source)

        # numbers.Integral → int (avoids needing `import numbers`)
        source = source.replace('numbers.Integral', 'int')

        # is_torch_version("<", "X.Y.Z") → False (assume modern torch)
        source = re.sub(r'is_torch_version\([^)]*\)', 'False', source)

        # SqrtBoundDerivative.apply(expr) → torch.sqrt(expr)
        source = re.sub(r'SqrtBoundDerivative\.apply\(', 'torch.sqrt(', source)

        # Remove deprecate() call statements (entire line)
        source = re.sub(r'^\s*deprecate\([^)]*\)\s*$', '', source, flags=re.MULTILINE)

        # Replace ALL_ATTENTION_FUNCTIONS lookup with comment (eager_attention_forward is inlined instead)
        source = re.sub(
            r'attention_interface\s*=\s*ALL_ATTENTION_FUNCTIONS\[.*?\]',
            'pass  # using eager_attention_forward (inlined)',
            source,
        )

        # Replace logger.* calls with pass (logger not available).
        # Use balanced-paren scanning to handle multi-line calls and strings with ')' inside.
        source = _strip_logger_calls(source)

        # Remove deprecation_message variable assignments
        source = re.sub(r'^\s*deprecation_message\s*=\s*["\'].*?["\']\s*$', '', source, flags=re.MULTILINE)

        # Mamba / SSM: stub out external CUDA kernel fast-path dispatch
        # _lazy_load_causal_conv1d() always returns (None, None) without the package
        source = re.sub(r'_lazy_load_causal_conv1d\(\)', '(None, None)', source)
        # is_fast_path_available = all((name1, name2, ...)) where names may be None → False
        source = _simplify_fast_path_available(source)

        # Remove `if len(args) > 0 or kwargs.get("scale", None) is not None:` deprecation blocks
        # These are 2-3 line blocks that just call deprecate()
        source = re.sub(
            r'^\s*if len\(args\) > 0 or kwargs\.get\("scale".*?\n'
            r'(?:\s+deprecation_message\s*=.*?\n)?'
            r'(?:\s+deprecate\(.*?\n)?',
            '', source, flags=re.MULTILINE
        )

        return source

    # ================================================================
    # Main source file generation
    # ================================================================

    def _generate_source_file(
        self,
        module: nn.Module,
        config: dict[str, Any],
        submodules: dict[str, str],
        forward_source: str,
        class_source: str,
        sample_input: tuple[tuple, dict],
        module_type_override: str | None = None,
    ) -> str:
        """Generate source file with a self-contained Extracted{module_type} class.

        The output file contains:
        - External function definitions (inlined)
        - Custom module class definitions (inlined)
        - The Extracted{module_type}(nn.Module) class with:
          - Complete __init__ with all submodules/params/attrs
          - Explicit forward() method (real code, not inherited)
          - All private helper methods
        - Helper functions for loading and testing
        """
        module_type = module_type_override or type(module).__name__
        try:
            module_file = inspect.getfile(type(module))
        except (TypeError, OSError):
            module_file = "<dynamic>"

        args, kwargs = sample_input
        input_info = []
        for i, arg in enumerate(args):
            if isinstance(arg, torch.Tensor):
                input_info.append(f"arg{i}: Tensor{list(arg.shape)}, dtype={arg.dtype}")
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                input_info.append(f"{k}: Tensor{list(v.shape)}, dtype={v.dtype}")

        # ----- Collect dependencies -----
        method_sources = self._collect_class_methods(module)
        external_funcs = self._collect_external_functions(module, forward_source, method_sources)
        custom_classes = self._collect_child_class_sources(module)

        # ----- Build __init__ body: submodules -----
        submodule_lines = []
        for name, child in module.named_children():
            sub_lines = self._reconstruct_submodule(name, child, custom_classes)
            submodule_lines.extend(sub_lines)

        # ----- Build __init__ body: direct nn.Parameter attributes -----
        param_lines = []
        for pname, param in module.named_parameters(recurse=False):
            shape = list(param.shape)
            dtype = param.dtype
            param_lines.append(
                f"self.{pname} = nn.Parameter(torch.empty({shape}, dtype={dtype}))"
            )

        # ----- Build __init__ body: direct nn.Buffer attributes -----
        _FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
        buffer_lines = []
        for bname, buf in module.named_buffers(recurse=False):
            # Check it's truly a direct buffer (not from submodule)
            if "." not in bname:
                shape = list(buf.shape)
                dtype = buf.dtype
                # Integer/bool buffers (e.g. num_batches_tracked) must use zeros —
                # torch.randn/empty don't work on non-float dtypes.
                init_fn = "torch.randn" if dtype in _FLOAT_DTYPES else "torch.zeros"
                buffer_lines.append(
                    f"self.register_buffer('{bname}', {init_fn}({shape}, dtype={dtype}))"
                )

        # ----- Build __init__ body: scalar attributes -----
        attr_lines = []
        # Skip nn.Module built-in attributes
        _nn_module_attrs = {"training", "dump_patches"}
        for attr_name, val in module.__dict__.items():
            if attr_name.startswith("_"):
                continue
            if attr_name in _nn_module_attrs:
                continue
            if isinstance(val, (int, float, bool)):
                attr_lines.append(f"self.{attr_name} = {_python_literal_expr(val)}")
            elif isinstance(val, str):
                attr_lines.append(f"self.{attr_name} = {_python_literal_expr(val)}")
            elif val is None:
                attr_lines.append(f"self.{attr_name} = None")
            elif isinstance(val, torch.Tensor) and not isinstance(val, nn.Parameter):
                # Tensor-valued runtime state (e.g. recurrent_states) — init as None
                attr_lines.append(f"self.{attr_name} = None  # runtime state, shape={list(val.shape)}")
            elif _is_literal_value(val):
                attr_lines.append(f"self.{attr_name} = {_python_literal_expr(val)}")
            elif (callable(val) and not isinstance(val, (nn.Module, type))
                  and type(val).__name__ not in ("function", "builtin_function_or_method", "method")):
                # Non-Module callable (e.g. AttnProcessor2_0, SanaMultiscaleAttnProcessor2_0)
                cls_name = type(val).__name__
                if cls_name in custom_classes:
                    attr_lines.append(f"self.{attr_name} = {cls_name}()")

        # If the module has a .config, provide a minimal stand-in
        if hasattr(module, "config"):
            cfg_expr = _build_config_stub_expr(module.config)
            if cfg_expr is None:
                cfg_expr = "type('_Config', (), {'_attn_implementation': 'eager'})()"
            attr_lines.append(f"self.config = {cfg_expr}")

        # ----- Build forward method -----
        forward_clean = self._extract_method_source(forward_source)
        forward_clean = self._apply_inference_simplifications(forward_clean)
        forward_indented = self._indent_method(forward_clean)

        # ----- Build helper methods -----
        method_block = ""
        for mname, msource in method_sources.items():
            clean = self._extract_method_source(msource)
            clean = self._apply_inference_simplifications(clean)
            method_block += "\n" + self._indent_method(clean) + "\n"

        # ----- Build external functions block (with inference simplifications) -----
        ext_func_block = ""
        if external_funcs:
            for fname, fsource in external_funcs.items():
                if fname.startswith("# "):
                    ext_func_block += f"\n{fname}\n"
                elif fsource:
                    fsource = self._apply_inference_simplifications(fsource)
                    ext_func_block += f"\n{fsource}\n"
                else:
                    ext_func_block += f"\n{fname}\n"

        # ----- Build custom classes block (with inference simplifications) -----
        custom_class_block = ""
        if custom_classes:
            for cname, csource in custom_classes.items():
                if csource.startswith("#"):
                    custom_class_block += f"\n{csource}\n"
                else:
                    csource = self._apply_inference_simplifications(csource)
                    custom_class_block += f"\n{csource}\n"

        # ----- Assemble __init__ body -----
        indent8 = "\n        "
        all_init_lines = []
        if submodule_lines:
            all_init_lines.append("# ---- Submodules ----")
            all_init_lines.extend(submodule_lines)
        if param_lines:
            all_init_lines.append("")
            all_init_lines.append("# ---- Direct Parameters ----")
            all_init_lines.extend(param_lines)
        if buffer_lines:
            all_init_lines.append("")
            all_init_lines.append("# ---- Buffers ----")
            all_init_lines.extend(buffer_lines)
        if attr_lines:
            all_init_lines.append("")
            all_init_lines.append("# ---- Scalar Attributes ----")
            all_init_lines.extend(attr_lines)

        if not all_init_lines:
            all_init_lines.append("pass")

        init_block = indent8.join(all_init_lines)

        # ----- Final assembly -----
        code = f'''"""Extracted {module_type} module (self-contained).

Source file: {module_file}
Module type: {module_type}

=== Input Shapes ===
{chr(10).join(input_info) if input_info else "N/A"}

=== Config ===
{json.dumps(config, indent=2)}

=== Submodules ===
{json.dumps(submodules, indent=2)}
"""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import math
import inspect
from typing import Optional, Tuple, Any, Union, Callable
from pathlib import Path
import json
from collections import OrderedDict

'''

        # Add external functions
        if ext_func_block.strip():
            code += "# ============================================================\n"
            code += "# EXTERNAL FUNCTIONS (inlined from original source)\n"
            code += "# ============================================================\n"
            code += ext_func_block + "\n\n"

        # Add custom classes
        if custom_class_block.strip():
            code += "# ============================================================\n"
            code += "# CUSTOM MODULE CLASSES (inlined from original source)\n"
            code += "# ============================================================\n"
            code += custom_class_block + "\n\n"

        # Add the main extracted class
        code += f'''
class Extracted{module_type}(nn.Module):
    """Self-contained extracted {module_type} module.

    All submodules, parameters, and attributes are reconstructed in __init__.
    The forward() method and helper methods are inlined from the original class.
    Call load_state_dict(strict=False) after instantiation to restore weights.
    """

    def __init__(self):
        super().__init__()
        {init_block}

{forward_indented}
{method_block}

# ============================================================
# HELPER FUNCTIONS TO LOAD AND TEST
# ============================================================

def load_original_module(checkpoint_dir: str, device: str = "cuda") -> nn.Module:
    """Load the extracted module with saved state_dict."""
    ckpt_dir = Path(checkpoint_dir)
    state_dict = torch.load(ckpt_dir / "module_state.pt", map_location=device)

    module = Extracted{module_type}()
    module.load_state_dict(state_dict, strict=False)
    module.to(device)
    module.eval()

    return module


def load_test_inputs(checkpoint_dir: str, device: str = "cuda") -> list:
    """Load captured test inputs."""
    ckpt_dir = Path(checkpoint_dir)
    inputs = torch.load(ckpt_dir / "input_tensors.pt", map_location=device)
    outputs = torch.load(ckpt_dir / "output_tensors.pt", map_location=device)
    return list(zip(inputs, outputs))


def run_test(checkpoint_dir: str, device: str = "cuda"):
    """Run the extracted module with captured inputs and verify outputs."""
    module = load_original_module(checkpoint_dir, device)
    test_data = load_test_inputs(checkpoint_dir, device)

    print(f"Loaded {{len(test_data)}} test samples")

    for i, ((args, kwargs), expected_output) in enumerate(test_data):
        args = tuple(a.to(device) if isinstance(a, torch.Tensor) else a for a in args)
        kwargs = {{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}}

        with torch.no_grad():
            actual_output = module(*args, **kwargs)

        if isinstance(expected_output, tuple):
            expected = expected_output[0].to(device)
            actual = actual_output[0] if isinstance(actual_output, tuple) else actual_output
        else:
            expected = expected_output.to(device)
            actual = actual_output

        if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
            max_diff = (actual - expected).abs().max().item()
            print(f"Sample {{i}}: max_diff = {{max_diff:.6f}}")
        else:
            print(f"Sample {{i}}: output type = {{type(actual)}}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        run_test(sys.argv[1])
    else:
        print("Usage: python extract_source.py <checkpoint_dir>")
        print("\\nThis file contains a self-contained {module_type} module.")
'''
        return code

    def capture_samples(
        self,
        module: nn.Module,
        input_fn: callable = None,
        model: nn.Module | None = None,
        run_fn: callable = None,
    ) -> tuple[list[tuple], list[Any]]:
        """Capture concrete inputs/outputs for one module without serializing yet."""
        return self._capture_inputs_outputs(module, input_fn, model, run_fn)

    def build_extracted(
        self,
        module: nn.Module,
        captured_inputs: list[tuple],
        captured_outputs: list[Any],
        module_type_override: str | None = None,
    ) -> ExtractedModule:
        """Build an ExtractedModule from pre-captured samples."""
        module_type = module_type_override or type(module).__name__
        if not captured_inputs:
            raise RuntimeError(f"Failed to capture any inputs for {module_type}")

        config = self._get_module_config(module)
        forward_source = self._get_forward_source(module)
        class_source = self._get_class_source(module)
        submodules = self._get_submodule_info(module)

        cloned_module = copy.deepcopy(module)
        cloned_module.eval()
        cloned_module.cpu()

        source_code = self._generate_source_file(
            module,
            config,
            submodules,
            forward_source,
            class_source,
            captured_inputs[0],
            module_type_override=module_type,
        )

        return ExtractedModule(
            module=cloned_module,
            module_type=module_type,
            captured_inputs=captured_inputs,
            captured_outputs=captured_outputs,
            config=config,
            source_code=source_code,
            class_source=class_source,
        )

    def extract(
        self,
        module: nn.Module,
        input_fn: callable = None,
        model: nn.Module | None = None,
        run_fn: callable = None,
    ) -> ExtractedModule:
        """Extract a module with captured inputs/outputs and source code."""
        captured_inputs, captured_outputs = self.capture_samples(
            module, input_fn=input_fn, model=model, run_fn=run_fn
        )
        return self.build_extracted(module, captured_inputs, captured_outputs)

    def save(
        self,
        extracted: ExtractedModule,
        output_dir: str | Path,
    ) -> Path:
        """Save extracted module to disk."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save module state
        torch.save(
            extracted.module.state_dict(),
            output_dir / "module_state.pt"
        )

        # Save captured inputs/outputs
        torch.save(extracted.captured_inputs, output_dir / "input_tensors.pt")
        torch.save(extracted.captured_outputs, output_dir / "output_tensors.pt")

        # Record the first captured sample in a serializable form. This is used by
        # downstream wrappers to rebuild args/kwargs-heavy call signatures.
        first_args, first_kwargs = extracted.captured_inputs[0]
        captured_input_spec = []
        for i, arg in enumerate(first_args if isinstance(first_args, (list, tuple)) else [first_args]):
            captured_input_spec.append({
                "role": "arg",
                "name": f"arg{i}",
                "value": _serialize_captured_value(arg, name=f"arg{i}"),
            })
        for key, value in first_kwargs.items():
            captured_input_spec.append({
                "role": "kwarg",
                "name": key,
                "value": _serialize_captured_value(value, name=key),
            })

        input_shapes = []
        input_dtypes = []
        for entry in captured_input_spec:
            _collect_tensor_metadata(entry["value"], input_shapes, input_dtypes)

        # Save metadata
        metadata = {
            "module_type": extracted.module_type,
            "module_name": extracted.module_type,  # alias expected by adapter
            "config": extracted.config,
            "num_samples": len(extracted.captured_inputs),
            "torch_version": torch.__version__,
            "input_shapes": input_shapes,
            "input_dtypes": input_dtypes,
            "captured_input_spec": captured_input_spec,
        }
        with open(output_dir / "meta_data.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Save source code
        with open(output_dir / "extract_source.py", "w") as f:
            f.write(extracted.source_code)

        # Save raw class source
        with open(output_dir / "original_class.py", "w") as f:
            f.write(f"# Original source for {extracted.module_type}\n\n")
            f.write(extracted.class_source)

        # Generate standalone test script
        self._generate_test_script(output_dir, extracted)

        return output_dir

    def _generate_test_script(self, output_dir: Path, extracted: ExtractedModule) -> None:
        """Generate a standalone test script that uses the self-contained extract_source.py."""
        module_type = extracted.module_type
        class_name = f"Extracted{module_type}"

        test_script = f'''#!/usr/bin/env python3
"""Test script for {module_type}.

This script loads the extracted module weights and runs inference
with the captured test inputs to verify correctness.

Usage:
    python test_module.py [--device cuda|cpu]
"""

import sys
import copy
import torch
import json
import argparse
from pathlib import Path

# Get the directory containing this script
SCRIPT_DIR = Path(__file__).parent
MODULE_TYPE = "{module_type}"

# Add script dir to path so we can import extract_source
sys.path.insert(0, str(SCRIPT_DIR))
from extract_source import {class_name}


def load_inputs(device: str = "cuda"):
    """Load captured input tensors."""
    # weights_only=False needed for complex objects like DynamicCache
    inputs = torch.load(SCRIPT_DIR / "input_tensors.pt", map_location=device, weights_only=False)
    return inputs


def load_outputs(device: str = "cuda"):
    """Load captured output tensors."""
    outputs = torch.load(SCRIPT_DIR / "output_tensors.pt", map_location=device, weights_only=False)
    return outputs


def load_metadata():
    """Load module metadata."""
    with open(SCRIPT_DIR / "meta_data.json") as f:
        return json.load(f)


def load_module(device: str = "cuda"):
    """Load the module with saved weights."""
    # Load state dict first to infer dtype
    state_dict = torch.load(SCRIPT_DIR / "module_state.pt", map_location="cpu", weights_only=True)

    # Infer dtype from saved weights
    dtype = None
    for v in state_dict.values():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            dtype = v.dtype
            break

    module = {class_name}()

    # Convert module to correct dtype before loading state dict
    if dtype is not None:
        module = module.to(dtype)

    module.load_state_dict(state_dict, strict=False)
    module.to(device)
    module.eval()

    return module


def run_inference(module, inputs, device: str = "cuda"):
    """Run inference with the module."""
    args, kwargs = inputs

    # Move to device
    args = tuple(
        a.to(device) if isinstance(a, torch.Tensor) else a
        for a in args
    )

    # Handle kwargs - move tensors to device
    new_kwargs = {{}}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            new_kwargs[k] = v.to(device)
        elif isinstance(v, tuple):
            new_kwargs[k] = tuple(
                t.to(device) if isinstance(t, torch.Tensor) else t
                for t in v
            )
        elif k == "past_key_values":
            # Reset cache to empty if it already contains tokens (captured during generation).
            # A non-empty cache means kv_len > q_len which breaks the captured attention_mask.
            if v is not None and hasattr(v, 'get_seq_length') and v.get_seq_length() > 0:
                new_kwargs[k] = None
            elif v is not None:
                new_kwargs[k] = copy.deepcopy(v)
            else:
                new_kwargs[k] = None
        elif k == "use_cache":
            new_kwargs[k] = False
        else:
            new_kwargs[k] = v

    with torch.no_grad():
        output = module(*args, **new_kwargs)

    return output


def compare_outputs(actual, expected, device: str = "cuda"):
    """Compare actual output with expected output."""
    if isinstance(expected, tuple):
        expected = expected[0]
    if isinstance(actual, tuple):
        actual = actual[0]

    if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
        expected = expected.to(device)
        max_diff = (actual - expected).abs().max().item()
        mean_diff = (actual - expected).abs().mean().item()
        return {{"max_diff": max_diff, "mean_diff": mean_diff, "match": max_diff < 1e-3}}
    else:
        return {{"type": str(type(actual)), "match": False}}


def main():
    parser = argparse.ArgumentParser(description=f"Test {{MODULE_TYPE}} module")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run on")
    parser.add_argument("--sample", type=int, default=None, help="Specific sample to test (0-indexed)")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"

    print(f"Loading {{MODULE_TYPE}} module...")
    module = load_module(device)
    print(f"  Module loaded successfully")

    print(f"\\nLoading test inputs...")
    all_inputs = load_inputs(device)
    all_outputs = load_outputs(device)
    print(f"  Loaded {{len(all_inputs)}} test samples")

    samples_to_test = [args.sample] if args.sample is not None else range(len(all_inputs))

    print(f"\\nRunning inference...")
    for i in samples_to_test:
        if i >= len(all_inputs):
            print(f"  Sample {{i}} out of range (max: {{len(all_inputs)-1}})")
            continue

        inputs = all_inputs[i]
        expected = all_outputs[i]

        args_shapes = [list(a.shape) if isinstance(a, torch.Tensor) else type(a).__name__ for a in inputs[0]]
        print(f"  Sample {{i}}: input shapes = {{args_shapes}}")

        actual = run_inference(module, inputs, device)

        result = compare_outputs(actual, expected, device)
        if result.get("match", False):
            print(f"    PASS (max_diff={{result['max_diff']:.6f}}, mean_diff={{result['mean_diff']:.6f}})")
        else:
            print(f"    FAIL ({{result}})")

    print("\\nTest complete!")


if __name__ == "__main__":
    main()
'''

        with open(output_dir / "test_module.py", "w") as f:
            f.write(test_script)
