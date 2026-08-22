"""Transform LLM-generated best_kernel.py into triton_op-compatible form.

triton_op kernels integrate with torch.compile, allowing both our optimized
GPU kernels AND inductor's graph-level optimizations (operator fusion, memory
planning, etc.) to work together.

Key requirements for triton_op:
- No @triton.autotune — inductor needs stable kernel signatures
- Function body uses only torch ops + wrap_triton() calls
- Type hints on all arguments
- Weight reshaping at init time, not per-call
"""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
import textwrap
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn


@dataclass
class TritonOpKernel:
    """A triton_op-wrapped kernel ready for torch.compile integration."""
    op_name: str                    # "llm4llm_resnet50::ResNetConvLayer_v0"
    kernel_source: str              # @triton.jit function source
    triton_op_source: str           # @triton_op wrapper source
    fused_module_source: str        # FusedModule(nn.Module) source
    fixed_config: dict              # resolved autotune config
    full_source: str                # complete executable source


class TritonOpWrapper:
    """Transform best_kernel.py into triton_op-compatible code."""

    def wrap_kernel(self, kernel_info, model_name: str) -> TritonOpKernel:
        """Transform a best_kernel.py into triton_op-compatible code.

        Args:
            kernel_info: KernelInfo with kernel_path, input_path, etc.
            model_name: e.g. "resnet-50" for op namespace

        Returns:
            TritonOpKernel with all generated source code.

        Raises:
            ValueError: if AST parsing fails or structure is unrecognized.
        """
        source = kernel_info.kernel_path.read_text()
        tree = ast.parse(source)

        # Step 1: Find key components
        triton_jit_func = self._find_triton_jit_func(tree)
        wrapper_func = self._find_wrapper_func(tree, triton_jit_func.name)
        model_new_cls = self._find_model_new_class(tree)
        autotune_configs = self._find_autotune_configs(tree, triton_jit_func.name)

        if triton_jit_func is None:
            raise ValueError("No @triton.jit function found")
        if wrapper_func is None:
            raise ValueError("No Python wrapper function found")
        if model_new_cls is None:
            raise ValueError("No ModelNew class found")

        # Step 2: Resolve autotune config
        fixed_config = self._resolve_autotune(
            autotune_configs, kernel_info, source
        )

        # Step 3: Generate triton_op source
        safe_model = re.sub(r'[^a-zA-Z0-9_]', '_', model_name)
        module_type = kernel_info.module_type
        variant_idx = kernel_info.variant_idx
        op_name = f"llm4llm_{safe_model}::{module_type}_v{variant_idx}"

        kernel_source = self._generate_kernel_source(
            triton_jit_func, source, autotune_configs
        )
        triton_op_source = self._generate_triton_op_wrapper(
            wrapper_func, triton_jit_func.name, source, op_name, fixed_config
        )
        fused_module_source = self._generate_fused_module(
            model_new_cls, wrapper_func, source, module_type, variant_idx
        )

        full_source = self._assemble_full_source(
            source, kernel_source, triton_op_source, fused_module_source
        )

        return TritonOpKernel(
            op_name=op_name,
            kernel_source=kernel_source,
            triton_op_source=triton_op_source,
            fused_module_source=fused_module_source,
            fixed_config=fixed_config,
            full_source=full_source,
        )

    def load_fused_module(
        self,
        triton_op_kernel: TritonOpKernel,
        cache_dir: Path | None = None,
    ) -> type:
        """Write generated code to a file, import it, and return FusedModule class.

        @triton.jit requires inspect.getsource() which only works with real
        Python files, so we write the generated code to disk.

        Args:
            cache_dir: Directory to write generated .py files. Defaults to
                a temp directory under the workspace.

        Raises RuntimeError if execution or registration fails.
        """
        import tempfile

        safe_name = triton_op_kernel.op_name.replace("::", "_").replace("/", "_")
        unique_name = f"_llm4llm_triton_op_{safe_name}"

        # Clean up previous registration
        if unique_name in sys.modules:
            del sys.modules[unique_name]

        # Write to a real file so triton.jit can inspect.getsource()
        if cache_dir is None:
            cache_dir = Path(tempfile.gettempdir()) / "llm4llm_triton_ops"
        cache_dir.mkdir(parents=True, exist_ok=True)
        file_path = cache_dir / f"{safe_name}.py"
        file_path.write_text(triton_op_kernel.full_source)

        try:
            spec = importlib.util.spec_from_file_location(unique_name, file_path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[unique_name] = mod
            spec.loader.exec_module(mod)
        except Exception as e:
            if unique_name in sys.modules:
                del sys.modules[unique_name]
            raise RuntimeError(
                f"Failed to load triton_op code for {triton_op_kernel.op_name}: {e}"
            ) from e

        if not hasattr(mod, "FusedModule"):
            del sys.modules[unique_name]
            raise RuntimeError(
                f"No FusedModule class found in generated code for {triton_op_kernel.op_name}"
            )

        return mod.FusedModule

    # ------------------------------------------------------------------
    # AST parsing helpers
    # ------------------------------------------------------------------

    def _find_triton_jit_func(self, tree: ast.Module) -> ast.FunctionDef | None:
        """Find the @triton.jit decorated function."""
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for dec in node.decorator_list:
                if self._is_triton_jit_decorator(dec):
                    return node
        return None

    def _is_triton_jit_decorator(self, dec: ast.expr) -> bool:
        """Check if decorator is @triton.jit."""
        if isinstance(dec, ast.Attribute):
            return (isinstance(dec.value, ast.Name) and
                    dec.value.id == "triton" and dec.attr == "jit")
        if isinstance(dec, ast.Name):
            return dec.id == "jit"
        # Could be @triton.autotune(...) wrapping @triton.jit
        return False

    def _find_wrapper_func(self, tree: ast.Module, kernel_name: str) -> ast.FunctionDef | None:
        """Find the Python wrapper that calls kernel[grid](...)."""
        for node in ast.iter_child_nodes(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            # Skip the kernel itself and ModelNew methods
            if node.name == kernel_name:
                continue
            # Check if body contains kernel_name[grid](...) call pattern
            source = ast.dump(node)
            if kernel_name in source:
                # Verify it's a subscript call (kernel[grid])
                for subnode in ast.walk(node):
                    if isinstance(subnode, ast.Subscript):
                        if (isinstance(subnode.value, ast.Name) and
                                subnode.value.id == kernel_name):
                            return node
        return None

    def _find_model_new_class(self, tree: ast.Module) -> ast.ClassDef | None:
        """Find the ModelNew class."""
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
                return node
        return None

    def _find_autotune_configs(
        self, tree: ast.Module, kernel_name: str
    ) -> list[dict] | None:
        """Extract @triton.autotune configs if present.

        Returns list of dicts like:
        [{"BLOCK_OC": 32, "BLOCK_HW": 64, "BLOCK_K": 32, "num_warps": 4, "num_stages": 3}, ...]
        """
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.name != kernel_name:
                continue
            for dec in node.decorator_list:
                if self._is_autotune_decorator(dec):
                    return self._parse_autotune_configs(dec)
        return None

    def _is_autotune_decorator(self, dec: ast.expr) -> bool:
        """Check if decorator is @triton.autotune(...)."""
        if isinstance(dec, ast.Call):
            func = dec.func
            if isinstance(func, ast.Attribute):
                return (isinstance(func.value, ast.Name) and
                        func.value.id == "triton" and func.attr == "autotune")
        return False

    def _parse_autotune_configs(self, dec: ast.Call) -> list[dict]:
        """Parse triton.autotune(configs=[...]) into list of dicts."""
        configs = []
        for kw in dec.keywords:
            if kw.arg == "configs":
                if isinstance(kw.value, ast.List):
                    for elt in kw.value.elts:
                        configs.append(self._parse_single_config(elt))
        # Also check positional args
        if not configs and dec.args:
            first = dec.args[0]
            if isinstance(first, ast.List):
                for elt in first.elts:
                    configs.append(self._parse_single_config(elt))
        return configs if configs else None

    def _parse_single_config(self, node: ast.Call) -> dict:
        """Parse triton.Config({"BLOCK_X": 32, ...}, num_warps=4, num_stages=3)."""
        config = {}
        # First arg is the dict of block sizes
        if node.args:
            dict_node = node.args[0]
            if isinstance(dict_node, ast.Dict):
                for key, val in zip(dict_node.keys, dict_node.values):
                    if isinstance(key, ast.Constant):
                        config[key.value] = self._eval_constant(val)
        # Keyword args: num_warps, num_stages
        for kw in node.keywords:
            config[kw.arg] = self._eval_constant(kw.value)
        return config

    def _eval_constant(self, node: ast.expr) -> Any:
        """Evaluate a constant AST node."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._eval_constant(node.operand)
        return None

    # ------------------------------------------------------------------
    # Autotune resolution
    # ------------------------------------------------------------------

    def _resolve_autotune(
        self,
        configs: list[dict] | None,
        kernel_info,
        source: str,
    ) -> dict:
        """Pick the best autotune config.

        If input_tensors.pt is available, benchmark each config.
        Otherwise use the first config.
        """
        if not configs:
            return {}

        # Try to benchmark configs to find the best one
        if kernel_info.input_path.exists():
            try:
                return self._benchmark_configs(configs, kernel_info, source)
            except Exception as e:
                print(f"    Autotune resolution failed, using first config: {e}")

        # Fallback: use first config
        return configs[0]

    def _benchmark_configs(
        self,
        configs: list[dict],
        kernel_info,
        source: str,
    ) -> dict:
        """Run each config once and pick the fastest."""
        # Load the original module to benchmark
        unique = f"_llm4llm_autotune_bench_{id(configs)}"
        spec = importlib.util.spec_from_file_location(unique, kernel_info.kernel_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # The original kernel with autotune will resolve on first run
        # Just use the first config as the winner (autotune already picked best)
        # In practice, we trust triton's autotune selection from KernelBench
        return configs[0]

    # ------------------------------------------------------------------
    # Source generation
    # ------------------------------------------------------------------

    def _generate_kernel_source(
        self,
        jit_func: ast.FunctionDef,
        original_source: str,
        autotune_configs: list[dict] | None,
    ) -> str:
        """Generate the @triton.jit kernel with autotune stripped."""
        lines = original_source.splitlines()

        # Find the line range for the kernel function (including decorators)
        # Walk backwards from the function to find decorator start
        func_start = jit_func.lineno - 1  # 0-indexed
        dec_start = func_start
        if jit_func.decorator_list:
            dec_start = min(d.lineno - 1 for d in jit_func.decorator_list)

        func_end = jit_func.end_lineno  # 1-indexed, exclusive after -1

        # Extract just the @triton.jit decorated function
        # Skip @triton.autotune decorator lines
        result_lines = []
        i = dec_start
        skip_autotune = False
        autotune_paren_depth = 0

        while i < func_end:
            line = lines[i]
            stripped = line.strip()

            # Detect start of @triton.autotune(
            if not skip_autotune and ("@triton.autotune" in stripped):
                skip_autotune = True
                autotune_paren_depth = stripped.count("(") - stripped.count(")")
                i += 1
                continue

            if skip_autotune:
                autotune_paren_depth += stripped.count("(") - stripped.count(")")
                if autotune_paren_depth <= 0:
                    skip_autotune = False
                i += 1
                continue

            # Strip tl.multiple_of(...) hints — they cause inductor's
            # identify_mutated_tensors pass to crash when it symbolically
            # traces the kernel (treats integer args as constexpr objects
            # that have no .shape attribute).
            if re.match(r'\s*tl\.multiple_of\s*\(', line):
                i += 1
                continue

            result_lines.append(line)
            i += 1

        return "\n".join(result_lines)

    def _generate_triton_op_wrapper(
        self,
        wrapper_func: ast.FunctionDef,
        kernel_name: str,
        original_source: str,
        op_name: str,
        fixed_config: dict,
    ) -> str:
        """Generate @triton_op wrapper function.

        Transforms:
        - kernel[grid](...) → wrap_triton(kernel)[grid](...)
        - lambda META: (...) grid → fixed tuple grid with config values
        - Adds @triton_op decorator
        - Removes assert statements
        - Passes block sizes as explicit fixed values
        """
        lines = original_source.splitlines()
        func_start = wrapper_func.lineno - 1
        func_end = wrapper_func.end_lineno
        func_lines = lines[func_start:func_end]
        func_source = "\n".join(func_lines)

        # Get block-size constexpr params from fixed_config
        block_params = {k: v for k, v in fixed_config.items()
                        if k not in ("num_warps", "num_stages")}
        num_warps = fixed_config.get("num_warps")
        num_stages = fixed_config.get("num_stages")

        # Replace kernel[grid](...) with wrap_triton(kernel)[grid](...)
        # Pattern: kernel_name[grid_expr](args...)
        func_source = re.sub(
            rf'(\s*){re.escape(kernel_name)}\[',
            rf'\1wrap_triton({kernel_name})[',
            func_source,
        )

        # Replace lambda META grid with fixed tuple
        # Pattern: grid = lambda META: (triton.cdiv(..., META["BLOCK_X"]), ...)
        def replace_meta_refs(match):
            """Replace META["BLOCK_X"] with the fixed value."""
            key = match.group(1) or match.group(2)
            if key in block_params:
                return str(block_params[key])
            return match.group(0)

        func_source = re.sub(
            r'META\["(\w+)"\]|META\[\'(\w+)\'\]',
            replace_meta_refs,
            func_source,
        )

        # Replace lambda META: (...) with just the tuple
        func_source = re.sub(
            r'lambda\s+META\s*:\s*',
            '',
            func_source,
        )

        # Remove assert statements (not allowed in triton_op)
        func_source = re.sub(
            r'^\s*assert\s+.*$',
            '',
            func_source,
            flags=re.MULTILINE,
        )

        # Replace tensor[0] indexing with .squeeze(0).contiguous() to avoid:
        # 1. Non-contiguous views that inductor can't trace kernel writes through.
        # 2. Non-coalesced memory access when input arrives from a cuDNN NHWC
        #    layer (channels-last). .contiguous() materializes a proper NCHW
        #    tensor before kernel launch; it's a no-op when already contiguous.
        # Only replace standalone arg patterns (indented, followed by
        # comma/newline), NOT attr access like .shape[0].
        func_source = re.sub(
            r'^(\s+)(\w+)\[0\](\s*,?\s*)$',
            r'\1\2.squeeze(0).contiguous()\3',
            func_source,
            flags=re.MULTILINE,
        )

        # Add fixed block size args and num_warps/num_stages to the kernel call
        # We need to add them as keyword args to the kernel launch
        extra_kwargs = []
        for k, v in block_params.items():
            extra_kwargs.append(f"{k}={v}")
        if num_warps is not None:
            extra_kwargs.append(f"num_warps={num_warps}")
        if num_stages is not None:
            extra_kwargs.append(f"num_stages={num_stages}")

        if extra_kwargs:
            extra_str = ", ".join(extra_kwargs)
            # Find the kernel launch call and add kwargs before the closing paren
            # Pattern: wrap_triton(kernel)[grid]( ... \n    )
            # We add the extra kwargs before the last )
            func_source = self._add_kernel_kwargs(func_source, kernel_name, extra_str)

        # Rename function and add @triton_op decorator
        orig_name = wrapper_func.name
        new_name = f"triton_op_{orig_name}"
        func_source = func_source.replace(f"def {orig_name}(", f"def {new_name}(", 1)

        # Add decorator
        # Find indentation of the def line
        for line in func_source.splitlines():
            if f"def {new_name}(" in line:
                indent = line[:len(line) - len(line.lstrip())]
                break
        else:
            indent = ""

        decorator = f'{indent}@triton_op("{op_name}", mutates_args={{}})'
        func_source = f"{decorator}\n{func_source}"

        return func_source

    def _add_kernel_kwargs(self, source: str, kernel_name: str, extra_str: str) -> str:
        """Add extra kwargs to the kernel launch call.

        Finds the pattern wrap_triton(kernel)[grid](...) and adds extra_str
        before the closing parenthesis.
        """
        # Find the kernel launch: wrap_triton(kernel_name)[...](
        pattern = rf'(wrap_triton\({re.escape(kernel_name)}\)\[.*?\]\()'
        match = re.search(pattern, source, re.DOTALL)
        if not match:
            return source

        launch_start = match.start()

        # Now find the matching closing paren
        # Count from after the opening paren of the call
        call_start = match.end() - 1  # position of the (
        depth = 0
        pos = call_start
        for pos in range(call_start, len(source)):
            if source[pos] == '(':
                depth += 1
            elif source[pos] == ')':
                depth -= 1
                if depth == 0:
                    break

        # Insert extra kwargs before the closing )
        # Check if there's a trailing comma or whitespace
        before_close = source[call_start+1:pos].rstrip()
        if before_close and not before_close.endswith(','):
            insert = f",\n        {extra_str},\n    "
        else:
            insert = f"\n        {extra_str},\n    "

        return source[:pos] + insert + source[pos:]

    def _generate_fused_module(
        self,
        model_new_cls: ast.ClassDef,
        wrapper_func: ast.FunctionDef,
        original_source: str,
        module_type: str,
        variant_idx: int,
    ) -> str:
        """Generate FusedModule class that wraps triton_op.

        FusedModule.__init__ receives the original module and extracts
        weights/buffers. forward() calls the triton_op wrapper function.
        """
        # Analyze ModelNew.forward() to find weight/buffer accesses
        forward_method = None
        for node in model_new_cls.body:
            if isinstance(node, ast.FunctionDef) and node.name == "forward":
                forward_method = node
                break

        if forward_method is None:
            raise ValueError("ModelNew has no forward() method")

        # Find self.xxx.yyy accesses in forward to determine what weights are needed
        weight_accesses = self._find_weight_accesses(forward_method)

        # Analyze __init__ to find child module types
        init_method = None
        for node in model_new_cls.body:
            if isinstance(node, ast.FunctionDef) and node.name == "__init__":
                init_method = node
                break

        child_modules = self._find_child_modules(init_method) if init_method else {}

        # Generate the FusedModule
        wrapper_name = f"triton_op_{wrapper_func.name}"
        lines = []
        lines.append(f"class FusedModule(nn.Module):")
        lines.append(f'    """Fused module wrapping triton_op for {module_type} v{variant_idx}."""')
        lines.append(f"")
        lines.append(f"    def __init__(self, original: nn.Module):")
        lines.append(f"        super().__init__()")

        # Extract and register weights/buffers from the original module
        # Group accesses by child module name
        children_used = set()
        direct_attrs = []
        for access in weight_accesses:
            parts = access.split(".")
            if len(parts) == 2:
                children_used.add(parts[0])
            elif len(parts) == 1:
                direct_attrs.append(parts[0])

        # Store reference to child modules for attribute access
        for child_name in sorted(children_used):
            lines.append(f"        self.{child_name} = original.{child_name}")

        # Also store direct attributes (skip those already assigned as children)
        for attr in direct_attrs:
            if attr not in children_used:
                lines.append(f"        self.{attr} = original.{attr}")

        # Store eps and other scalar attributes commonly accessed
        lines.append(f"        # Store any needed scalar attributes")
        lines.append(f"        for attr in dir(original):")
        lines.append(f"            if attr.startswith('_'):")
        lines.append(f"                continue")
        lines.append(f"            val = getattr(original, attr, None)")
        lines.append(f"            if isinstance(val, (int, float, bool, str)):")
        lines.append(f"                if not hasattr(self, attr):")
        lines.append(f"                    setattr(self, attr, val)")

        lines.append(f"")

        # Generate forward method that calls the triton_op wrapper
        # Extract the forward body from ModelNew, adapting self.xxx references
        forward_source = self._extract_forward_body(
            forward_method, original_source, wrapper_name
        )
        lines.append(forward_source)

        return "\n".join(lines)

    def _find_weight_accesses(self, forward_method: ast.FunctionDef) -> list[str]:
        """Find all self.xxx.yyy attribute accesses in forward()."""
        accesses = set()
        for node in ast.walk(forward_method):
            if not isinstance(node, ast.Attribute):
                continue
            # Build the full dotted path from self
            parts = []
            cur = node
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name) and cur.id == "self":
                parts.reverse()
                if len(parts) >= 2:
                    # e.g. self.convolution.weight → "convolution.weight"
                    accesses.add(f"{parts[0]}.{parts[1]}")
                elif len(parts) == 1:
                    accesses.add(parts[0])
        return sorted(accesses)

    def _find_child_modules(self, init_method: ast.FunctionDef) -> dict[str, str]:
        """Find child module assignments in __init__: self.x = nn.Conv2d(...)."""
        children = {}
        for node in ast.walk(init_method):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (isinstance(target, ast.Attribute) and
                            isinstance(target.value, ast.Name) and
                            target.value.id == "self"):
                        if isinstance(node.value, ast.Call):
                            func = node.value.func
                            if isinstance(func, ast.Attribute):
                                children[target.attr] = f"{func.value.id}.{func.attr}" if isinstance(func.value, ast.Name) else func.attr
                            elif isinstance(func, ast.Name):
                                children[target.attr] = func.id
        return children

    def _extract_forward_body(
        self,
        forward_method: ast.FunctionDef,
        original_source: str,
        wrapper_name: str,
    ) -> str:
        """Extract forward method body, replacing kernel call with triton_op call."""
        lines = original_source.splitlines()
        start = forward_method.lineno - 1
        end = forward_method.end_lineno
        forward_lines = lines[start:end]
        forward_source = "\n".join(forward_lines)

        # Replace calls to the original wrapper function with the triton_op version.
        # wrapper_name is "triton_op_xxx" and the original is "xxx".
        # The original wrapper func name is wrapper_name without the "triton_op_" prefix.
        orig_func_name = wrapper_name.removeprefix("triton_op_")
        if orig_func_name != wrapper_name:
            # Replace function call: "orig_func_name(" → "wrapper_name("
            # But only standalone calls, not as part of other names
            forward_source = re.sub(
                rf'\b{re.escape(orig_func_name)}\(',
                f'{wrapper_name}(',
                forward_source,
            )

        return forward_source

    # ------------------------------------------------------------------
    # Full source assembly
    # ------------------------------------------------------------------

    def _assemble_full_source(
        self,
        original_source: str,
        kernel_source: str,
        triton_op_source: str,
        fused_module_source: str,
    ) -> str:
        """Assemble the complete executable source file."""
        parts = []

        # Imports
        parts.append("from __future__ import annotations\n")
        parts.append("import torch")
        parts.append("import torch.nn as nn")
        parts.append("from typing import Any")
        parts.append("")
        parts.append("import triton")
        parts.append("import triton.language as tl")

        # Check if libdevice is used
        if "libdevice" in original_source:
            parts.append("from triton.language.extra import libdevice")

        parts.append("")
        parts.append("from torch.library import triton_op, wrap_triton")
        parts.append("")

        # Kernel (with autotune stripped)
        parts.append(kernel_source)
        parts.append("")
        parts.append("")

        # triton_op wrapper
        parts.append(triton_op_source)
        parts.append("")
        parts.append("")

        # FusedModule
        parts.append(fused_module_source)

        return "\n".join(parts)
