"""FX Graph capture and code generation using torch.fx."""

from __future__ import annotations

import torch
from torch import nn
import torch.fx as fx
from torch.fx import symbolic_trace, GraphModule, Graph, Node
from dataclasses import dataclass, field
from typing import Any, Callable
import textwrap
import re
import math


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


def _buffer_init_expr(buf: torch.Tensor) -> str:
    """Choose a safe initializer expression for a buffer."""
    shape = list(buf.shape)
    dtype_str = str(buf.dtype).replace("torch.", "")
    if buf.dtype in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
        return f"torch.randn({shape}, dtype=torch.{dtype_str})"
    return f"torch.zeros({shape}, dtype=torch.{dtype_str})"


@dataclass
class CapturedInput:
    """Captured input tensor information."""
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    stride: tuple[int, ...]
    device: str
    requires_grad: bool = False
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": str(self.dtype),
            "stride": list(self.stride),
            "device": self.device,
            "requires_grad": self.requires_grad,
        }


@dataclass
class TracedModule:
    """Result of FX tracing a module."""
    graph_module: GraphModule
    captured_inputs: list[CapturedInput]
    input_tensors: list[torch.Tensor]
    original_module: nn.Module
    config: dict[str, Any] = field(default_factory=dict)
    
    @property
    def graph(self) -> Graph:
        return self.graph_module.graph


class FXTracer:
    """Trace PyTorch modules using torch.fx for graph capture.
    
    Provides in-situ tracing of modules with input capture and
    clean PyTorch code reconstruction from the FX graph.
    
    Example:
        >>> tracer = FXTracer()
        >>> traced = tracer.trace_module(module, sample_inputs)
        >>> source_code = tracer.generate_source(traced)
    """
    
    def __init__(
        self,
        flatten_nested: bool = True,
        capture_config: bool = True,
    ):
        """Initialize the tracer.
        
        Args:
            flatten_nested: Whether to flatten nested sub-modules into a single graph.
            capture_config: Whether to capture module configuration (hidden_size, etc).
        """
        self.flatten_nested = flatten_nested
        self.capture_config = capture_config
        self._input_capture_hook = None
        self._captured_inputs: list[torch.Tensor] = []
    
    def _make_concrete_args(
        self, 
        module: nn.Module, 
        inputs: tuple[torch.Tensor, ...]
    ) -> dict[str, Any] | None:
        """Create concrete args for tracing if needed."""
        return None
    
    def _extract_config(self, module: nn.Module) -> dict[str, Any]:
        """Extract configuration from module (e.g., hidden_size, num_heads)."""
        config = {}
        
        # Common LLM module attributes
        config_attrs = [
            "hidden_size", "num_heads", "num_attention_heads", 
            "head_dim", "num_key_value_heads", "intermediate_size",
            "rms_norm_eps", "eps", "layer_norm_eps",
            "max_position_embeddings", "rope_theta",
        ]
        
        for attr in config_attrs:
            if hasattr(module, attr):
                val = getattr(module, attr)
                if isinstance(val, (int, float, str, bool)):
                    config[attr] = val
        
        # Try to get from config attribute
        if hasattr(module, "config"):
            module_config = module.config
            for attr in config_attrs:
                if hasattr(module_config, attr) and attr not in config:
                    val = getattr(module_config, attr)
                    if isinstance(val, (int, float, str, bool)):
                        config[attr] = val
        
        return config
    
    def trace_module(
        self,
        module: nn.Module,
        sample_inputs: tuple[torch.Tensor, ...],
        module_name: str = "TracedModule",
    ) -> TracedModule:
        """Trace a module and capture its graph.
        
        Args:
            module: The PyTorch module to trace.
            sample_inputs: Sample input tensors for tracing.
            module_name: Name for the traced module.
            
        Returns:
            TracedModule containing the graph and captured information.
        """
        module.eval()
        
        # Capture input information
        captured_inputs = []
        for i, inp in enumerate(sample_inputs):
            if isinstance(inp, torch.Tensor):
                captured_inputs.append(CapturedInput(
                    name=f"input_{i}",
                    shape=tuple(inp.shape),
                    dtype=inp.dtype,
                    stride=tuple(inp.stride()),
                    device=str(inp.device),
                    requires_grad=inp.requires_grad,
                ))
        
        # Extract config
        config = self._extract_config(module) if self.capture_config else {}
        
        # Clone inputs for storage
        input_tensors = [
            inp.detach().clone().cpu() if isinstance(inp, torch.Tensor) else inp
            for inp in sample_inputs
        ]
        
        # Perform FX tracing
        try:
            graph_module = symbolic_trace(module)
        except Exception as e:
            # Fallback: try with concrete args or use interpreter
            graph_module = self._trace_with_interpreter(module, sample_inputs)
        
        # Optionally flatten nested modules
        if self.flatten_nested:
            graph_module = self._flatten_graph(graph_module)
        
        return TracedModule(
            graph_module=graph_module,
            captured_inputs=captured_inputs,
            input_tensors=input_tensors,
            original_module=module,
            config=config,
        )
    
    def _trace_with_interpreter(
        self, 
        module: nn.Module, 
        inputs: tuple[torch.Tensor, ...]
    ) -> GraphModule:
        """Fallback tracing using FX Interpreter for complex modules."""
        # Create a simple wrapper if direct tracing fails
        class Wrapper(nn.Module):
            def __init__(self, mod):
                super().__init__()
                self.mod = mod
            
            def forward(self, *args):
                return self.mod(*args)
        
        try:
            wrapper = Wrapper(module)
            return symbolic_trace(wrapper)
        except Exception:
            # Last resort: return the module as-is wrapped in GraphModule
            graph = Graph()
            # Create placeholder nodes for inputs
            placeholders = []
            for i in range(len(inputs)):
                placeholders.append(graph.placeholder(f"x_{i}"))
            
            # Create a call to the module
            graph.call_module("mod", tuple(placeholders))
            graph.output(graph.nodes[-1])
            
            gm = GraphModule({"mod": module}, graph)
            return gm
    
    def _flatten_graph(self, graph_module: GraphModule) -> GraphModule:
        """Flatten nested submodule calls into a single graph."""
        # For now, return as-is. Full implementation would inline submodules.
        return graph_module
    
    def generate_source(
        self,
        traced: TracedModule,
        class_name: str = "ExtractedModule",
        include_imports: bool = True,
    ) -> str:
        """Generate standalone PyTorch source code from traced module.
        
        Args:
            traced: The TracedModule from trace_module.
            class_name: Name for the generated class.
            include_imports: Whether to include import statements.
            
        Returns:
            Complete Python source code as a string.
        """
        lines = []
        
        # Imports
        if include_imports:
            lines.extend([
                '"""Auto-generated PyTorch module from FX trace."""',
                "",
                "import torch",
                "import torch.nn as nn",
                "import torch.nn.functional as F",
                "from typing import Optional, Tuple",
                "from collections import OrderedDict",
                "try:",
                "    import torchvision.ops as torchvision_ops",
                "except ImportError:",
                "    torchvision_ops = None",
                "",
                "",
            ])

        helper_alias_lines = self._generate_helper_aliases(traced)
        if helper_alias_lines:
            lines.extend(helper_alias_lines)
        
        # Generate config dataclass if available
        if traced.config:
            lines.append("# Module configuration")
            lines.append("CONFIG = {")
            for key, value in traced.config.items():
                if isinstance(value, str):
                    lines.append(f'    "{key}": "{value}",')
                else:
                    lines.append(f'    "{key}": {value},')
            lines.append("}")
            lines.append("")
            lines.append("")
        
        # Generate class
        lines.append(f"class {class_name}(nn.Module):")
        lines.append('    """Extracted module from FX trace."""')
        lines.append("")
        
        # Generate __init__
        init_params = self._generate_init_params(traced)
        lines.append(f"    def __init__(self{init_params}):")
        lines.append("        super().__init__()")
        
        # Add submodules and parameters
        init_body = self._generate_init_body(traced)
        if init_body:
            lines.extend(["        " + line for line in init_body.split("\n")])
        else:
            lines.append("        pass")
        lines.append("")
        
        # Generate forward method
        forward_sig = self._generate_forward_signature(traced)
        lines.append(f"    def forward(self{forward_sig}):")
        
        forward_body = self._generate_forward_body(traced)
        lines.extend(["        " + line for line in forward_body.split("\n")])
        lines.append("")
        
        return "\n".join(lines)

    def _generate_helper_aliases(self, traced: TracedModule) -> list[str]:
        """Emit alias bindings for wrapped call_function helpers used by FX code.

        FX can emit names such as `torchvision_models_swin_transformer_shifted_window_attention`
        into `graph_module.code`. Those names live in `forward.__globals__`, but are not written
        into our standalone extract_source.py unless we add them explicitly here.
        """
        forward_globals = getattr(traced.graph_module.forward, "__globals__", {})
        code = traced.graph_module.code
        helper_bindings: dict[str, tuple[str, str]] = {}

        for node in traced.graph_module.graph.nodes:
            if node.op != "call_function":
                continue
            target = node.target
            if not callable(target):
                continue

            module_name = getattr(target, "__module__", "") or ""
            qualname = getattr(target, "__name__", None)
            if not module_name or not qualname:
                continue

            # Builtins and torch/torchvision namespaces already available by name do not
            # need extra aliases here; only wrapped globals with synthesized names do.
            alias_name = None
            for global_name, global_obj in forward_globals.items():
                if global_obj is target and re.search(rf"\b{re.escape(global_name)}\b", code):
                    alias_name = global_name
                    break

            if alias_name is None or alias_name == qualname:
                continue
            if "<locals>" in qualname or "." in qualname:
                continue
            helper_bindings[alias_name] = (module_name, qualname)

        if not helper_bindings:
            return []

        lines = ["import importlib"]
        module_aliases: dict[str, str] = {}
        for idx, module_name in enumerate(sorted({m for m, _ in helper_bindings.values()})):
            module_alias = f"_helper_module_{idx}"
            module_aliases[module_name] = module_alias
            lines.append(f'{module_alias} = importlib.import_module("{module_name}")')
        for alias_name, (module_name, qualname) in sorted(helper_bindings.items()):
            lines.append(f'{alias_name} = getattr({module_aliases[module_name]}, "{qualname}")')
        lines.append("")
        lines.append("")
        return lines
    
    def _generate_init_params(self, traced: TracedModule) -> str:
        """Generate __init__ parameter string."""
        params = []
        for key, value in traced.config.items():
            if isinstance(value, str):
                params.append(f'{key}: str = "{value}"')
            elif isinstance(value, bool):
                params.append(f"{key}: bool = {value}")
            elif isinstance(value, int):
                params.append(f"{key}: int = {value}")
            elif isinstance(value, float):
                params.append(f"{key}: float = {value}")
        
        if params:
            return ", " + ", ".join(params)
        return ""
    
    def _generate_init_body(self, traced: TracedModule) -> str:
        """Generate __init__ body from traced module."""
        lines = []
        
        # Store config values
        for key in traced.config:
            lines.append(f"self.{key} = {key}")
        
        # Extract direct parameters from original module (e.g., RMSNorm.weight)
        for name, param in traced.original_module.named_parameters(recurse=False):
            shape = list(param.shape)
            dtype_str = str(param.dtype).replace("torch.", "")
            lines.append(f'self.{name} = nn.Parameter(torch.empty({shape}, dtype=torch.{dtype_str}))')

        # Extract direct buffers from original module (e.g. relative_position_index)
        for name, buf in traced.original_module.named_buffers(recurse=False):
            lines.append(f"self.register_buffer({name!r}, {_buffer_init_expr(buf)})")

        # Extract direct literal attributes required by forward() (e.g. window_size / shift_size)
        child_names = {name for name, _ in traced.original_module.named_children()}
        param_names = {name for name, _ in traced.original_module.named_parameters(recurse=False)}
        buffer_names = {name for name, _ in traced.original_module.named_buffers(recurse=False)}
        for name, value in traced.original_module.__dict__.items():
            if name.startswith("_") or name in traced.config:
                continue
            if name in {"training", "dump_patches", "call_super_init", "_modules", "_parameters", "_buffers"}:
                continue
            if name in child_names or name in param_names or name in buffer_names:
                continue
            if _is_literal_value(value):
                lines.append(f"self.{name} = {_python_literal_expr(value)}")
        
        # Collect Identity submodule names (skipped in init, inlined in forward)
        self._identity_submodules: set[str] = set()
        
        # Extract submodules from original module
        for name, submod in traced.original_module.named_children():
            if isinstance(submod, nn.Identity):
                self._identity_submodules.add(name)
                continue
            
            # Check if name is a valid Python identifier
            is_identifier = name.isidentifier()
            attr_prefix = f"self.{name}" if is_identifier else f"self.add_module({repr(name)}, "
            attr_suffix = "" if is_identifier else ")"
            
            init_code = self._reconstruct_module(submod)
            if init_code:
                sep = " = " if is_identifier else ""
                lines.append(f'{attr_prefix}{sep}{init_code}{attr_suffix}')
            else:
                submod_type = type(submod).__name__
                lines.append(f'# {attr_prefix}<{submod_type}>{attr_suffix}')
        
        return "\n".join(lines)

    def _reconstruct_module(self, mod: nn.Module) -> str | None:
        """Recursively reconstruct a module initialization string."""
        mod_type = type(mod).__name__
        
        if isinstance(mod, nn.Linear):
            return f'nn.Linear({mod.in_features}, {mod.out_features}, bias={mod.bias is not None})'
        elif isinstance(mod, nn.Conv1d):
            return (f'nn.Conv1d({mod.in_channels}, {mod.out_channels}, {mod.kernel_size}, '
                    f'stride={mod.stride}, padding={mod.padding}, dilation={mod.dilation}, '
                    f'groups={mod.groups}, bias={mod.bias is not None}, padding_mode={mod.padding_mode!r})')
        elif isinstance(mod, nn.Conv2d):
            return (f'nn.Conv2d({mod.in_channels}, {mod.out_channels}, {mod.kernel_size}, '
                    f'stride={mod.stride}, padding={mod.padding}, dilation={mod.dilation}, '
                    f'groups={mod.groups}, bias={mod.bias is not None}, padding_mode={mod.padding_mode!r})')
        elif isinstance(mod, nn.Conv3d):
            return (f'nn.Conv3d({mod.in_channels}, {mod.out_channels}, {mod.kernel_size}, '
                    f'stride={mod.stride}, padding={mod.padding}, dilation={mod.dilation}, '
                    f'groups={mod.groups}, bias={mod.bias is not None}, padding_mode={mod.padding_mode!r})')
        elif isinstance(mod, nn.ConvTranspose1d):
            return (f'nn.ConvTranspose1d({mod.in_channels}, {mod.out_channels}, {mod.kernel_size}, '
                    f'stride={mod.stride}, padding={mod.padding}, output_padding={mod.output_padding}, '
                    f'groups={mod.groups}, bias={mod.bias is not None}, dilation={mod.dilation}, '
                    f'padding_mode={mod.padding_mode!r})')
        elif isinstance(mod, nn.ConvTranspose2d):
            return (f'nn.ConvTranspose2d({mod.in_channels}, {mod.out_channels}, {mod.kernel_size}, '
                    f'stride={mod.stride}, padding={mod.padding}, output_padding={mod.output_padding}, '
                    f'groups={mod.groups}, bias={mod.bias is not None}, dilation={mod.dilation}, '
                    f'padding_mode={mod.padding_mode!r})')
        elif isinstance(mod, nn.ConvTranspose3d):
            return (f'nn.ConvTranspose3d({mod.in_channels}, {mod.out_channels}, {mod.kernel_size}, '
                    f'stride={mod.stride}, padding={mod.padding}, output_padding={mod.output_padding}, '
                    f'groups={mod.groups}, bias={mod.bias is not None}, dilation={mod.dilation}, '
                    f'padding_mode={mod.padding_mode!r})')
        elif isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            return f'nn.{mod_type}({mod.num_features}, eps={mod.eps}, momentum={mod.momentum})'
        elif isinstance(mod, nn.LayerNorm):
            return f'nn.LayerNorm({list(mod.normalized_shape)}, eps={mod.eps})'
        elif isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            return f'nn.{mod_type}(p={mod.p}, inplace={mod.inplace})'
        elif isinstance(mod, nn.GLU):
            return f'nn.GLU(dim={mod.dim})'
        elif isinstance(mod, (nn.ReLU, nn.Hardswish, nn.Hardsigmoid, nn.SiLU, nn.GELU, nn.Tanh, nn.Sigmoid, nn.Identity)):
            return f'nn.{mod_type}()'
        elif isinstance(mod, (nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d, nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d)):
            return (f'nn.{mod_type}(kernel_size={mod.kernel_size}, stride={mod.stride}, '
                    f'padding={mod.padding})')
        elif isinstance(mod, (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d)):
            return f'nn.{mod_type}({mod.output_size})'
        elif isinstance(mod, nn.Sequential):
            children = []
            for name, child in mod.named_children():
                c_code = self._reconstruct_module(child)
                if c_code:
                    children.append(f"('{name}', {c_code})")
                else:
                    # Unknown child type — Sequential cannot be fully
                    # inlined.  Return None so the caller can try the
                    # generic module fallback instead.
                    return None
            if children:
                return f'nn.Sequential(OrderedDict([\n            ' + ',\n            '.join(children) + '\n        ]))'
            else:
                return 'nn.Sequential()'
        
        # Handle torchvision ops if available
        try:
            from torchvision.ops import SqueezeExcitation, StochasticDepth
            if isinstance(mod, SqueezeExcitation):
                # SqueezeExcitation can use either Conv2d (1x1) or Linear
                # Check for fc1 (squeeze) and fc2 (excitation)
                if hasattr(mod, 'fc1'):
                    in_c = getattr(mod.fc1, 'in_features', getattr(mod.fc1, 'in_channels', None))
                    sq_c = getattr(mod.fc1, 'out_features', getattr(mod.fc1, 'out_channels', None))
                    return f'torchvision_ops.SqueezeExcitation({in_c}, {sq_c})'
                return f'# <{mod_type} (unknown structure)>'
            elif isinstance(mod, StochasticDepth):
                return f'torchvision_ops.StochasticDepth({mod.p}, {repr(mod.mode)})'
        except ImportError:
            pass

        # Generic fallback: if all children of this custom module can be
        # reconstructed, build a plain nn.Module() container with those
        # children added via add_module().  This lets the traced forward()
        # call getattr(parent, child_name).sub_attr without the full class
        # definition being available.  State-dict loading works too because
        # the child paths (e.g. layer.0.convolution.weight) are preserved.
        children_code: list[tuple[str, str]] = []
        for child_name, child_mod in mod.named_children():
            c_code = self._reconstruct_module(child_mod)
            if c_code is None:
                return None  # cannot reconstruct — give up on the whole module
            children_code.append((child_name, c_code))

        direct_items: list[str] = []
        for pname, param in mod.named_parameters(recurse=False):
            shape = list(param.shape)
            dtype_str = str(param.dtype).replace("torch.", "")
            direct_items.append(
                f"setattr(m, '{pname}', nn.Parameter(torch.empty({shape}, dtype=torch.{dtype_str})))"
            )
        for bname, buf in mod.named_buffers(recurse=False):
            direct_items.append(f"m.register_buffer('{bname}', {_buffer_init_expr(buf)})")

        child_names = {name for name, _ in mod.named_children()}
        param_names = {name for name, _ in mod.named_parameters(recurse=False)}
        buffer_names = {name for name, _ in mod.named_buffers(recurse=False)}
        for attr_name, value in mod.__dict__.items():
            if attr_name.startswith("_"):
                continue
            if attr_name in {"training", "dump_patches", "call_super_init"}:
                continue
            if attr_name in child_names or attr_name in param_names or attr_name in buffer_names:
                continue
            if _is_literal_value(value):
                direct_items.append(f"setattr(m, '{attr_name}', {_python_literal_expr(value)})")

        for child_name, child_code in children_code:
            direct_items.append(f"m.add_module('{child_name}', {child_code})")

        if direct_items:
            # Build: (lambda m: [setattr(...), m.add_module(...), ..., m][-1])(nn.Module())
            adds = ", ".join(direct_items)
            return f"(lambda m: [{adds}, m][-1])(nn.Module())"

        return None
    
    def _generate_forward_signature(self, traced: TracedModule) -> str:
        """Generate forward method signature."""
        params = []
        for inp in traced.captured_inputs:
            dtype_str = str(inp.dtype).replace("torch.", "")
            params.append(f"{inp.name}: torch.Tensor")
        
        if params:
            return ", " + ", ".join(params)
        return ", x: torch.Tensor"
    
    def _generate_forward_body(self, traced: TracedModule) -> str:
        """Generate forward method body from FX graph."""
        lines = []
        
        # Collect Identity submodule names for inlining
        identity_names = getattr(self, '_identity_submodules', set())
        
        # Build a map of placeholder names from FX graph to our input names
        placeholder_map = {}
        try:
            for i, node in enumerate(traced.graph_module.graph.nodes):
                if node.op == "placeholder":
                    our_name = f"input_{i}" if i < len(traced.captured_inputs) else node.name
                    placeholder_map[node.name] = our_name
        except Exception:
            pass
        
        # Try to get code from FX graph
        try:
            code = traced.graph_module.code
            # Clean up the generated code
            code_lines = code.split("\n")
            for line in code_lines:
                if line.strip() and not line.strip().startswith("def forward"):
                    # Remove leading whitespace and adjust
                    cleaned = line.strip()
                    if cleaned:
                        # Replace placeholder names with our input names
                        for fx_name, our_name in placeholder_map.items():
                            # Use word boundaries to avoid partial replacements
                            import re
                            cleaned = re.sub(rf'\b{fx_name}\b', our_name, cleaned)
                        
                        # Skip FX wrap() calls which are not allowed in forward()
                        if "torch.fx._symbolic_trace.wrap" in cleaned:
                            continue

                        # Handle torchvision_ops calls that were wrapped by FX
                        if "torchvision_ops_stochastic_depth_stochastic_depth" in cleaned:
                            cleaned = cleaned.replace("torchvision_ops_stochastic_depth_stochastic_depth", "torchvision_ops.stochastic_depth")
                        
                        # Strip FX memory-freeing suffixes: "; var = None" and "; a = b = None"
                        cleaned = re.sub(r';\s+(\w+\s*=\s*)+None\s*$', '', cleaned).rstrip()

                        # Inline Identity calls: "var = self.name(arg)" → "var = arg"
                        # Must run after semicolon cleanup so the line ends with ")"
                        for id_name in identity_names:
                            m = re.match(
                                rf'^(\w+)\s*=\s*self\.{re.escape(id_name)}\((\w+)\)$',
                                cleaned,
                            )
                            if m:
                                cleaned = f"{m.group(1)} = {m.group(2)}"
                                break

                        # Skip bogus assignments like "input_0 = input" or "x = self"
                        if re.match(r'^[a-zA-Z_]\w*\s*=\s*(input|self|cls)\s*$', cleaned):
                            continue

                        lines.append(cleaned)
        except Exception:
            # Fallback: generate placeholder
            lines.append("# FX graph code generation failed")
            lines.append("# Original module forward logic goes here")
            input_names = [inp.name for inp in traced.captured_inputs]
            if input_names:
                lines.append(f"return self.mod({', '.join(input_names)})")
            else:
                lines.append("return x")
        
        return "\n".join(lines) if lines else "return x"
    
    def capture_inputs_hook(
        self,
        module: nn.Module,
    ) -> Callable:
        """Create a forward hook to capture runtime inputs.
        
        Args:
            module: The module to hook.
            
        Returns:
            Hook handle that can be removed later.
        """
        captured = []
        
        def hook(mod, inputs, output):
            captured.clear()
            for inp in inputs:
                if isinstance(inp, torch.Tensor):
                    captured.append(inp.detach().clone())
                else:
                    captured.append(inp)
        
        handle = module.register_forward_hook(hook)
        self._captured_inputs = captured
        return handle
    
    def get_captured_inputs(self) -> list[torch.Tensor]:
        """Get the most recently captured inputs."""
        return self._captured_inputs.copy()
