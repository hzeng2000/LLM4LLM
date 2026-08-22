"""Hot-swap optimized kernels into models at runtime."""

from __future__ import annotations

import copy
import gc
import hashlib
import importlib.util
import inspect
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn


class _RuntimeShapeGuard(nn.Module):
    """Use the optimized module only for supported runtime tensor shapes."""

    def __init__(
        self,
        optimized: nn.Module,
        fallback: nn.Module,
        input_shapes: list[list[int]] | None,
        shape_policy: str = "exact",
    ) -> None:
        super().__init__()
        self.optimized = optimized
        self.fallback = fallback
        self._captured_shapes = tuple(tuple(int(dim) for dim in shape) for shape in (input_shapes or []))
        self._shape_policy = shape_policy

    def _shape_matches(self, captured: tuple[int, ...], observed: tuple[int, ...]) -> bool:
        if len(captured) != len(observed):
            return False
        if self._shape_policy == "dynamic_batch_seq":
            # Treat leading batch/sequence axes as dynamic and only pin feature dims.
            start_dim = min(2, len(captured))
            return captured[start_dim:] == observed[start_dim:]
        return captured == observed

    def _matches(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
        if not self._captured_shapes:
            return True
        observed: list[tuple[int, ...]] = []
        for value in args:
            if isinstance(value, torch.Tensor):
                observed.append(tuple(int(dim) for dim in value.shape))
        for value in kwargs.values():
            if isinstance(value, torch.Tensor):
                observed.append(tuple(int(dim) for dim in value.shape))
        if len(observed) < len(self._captured_shapes):
            return False
        for captured, actual in zip(self._captured_shapes, observed[: len(self._captured_shapes)]):
            if not self._shape_matches(captured, actual):
                return False
        return True

    def forward(self, *args, **kwargs):
        if self._matches(args, kwargs):
            return self.optimized(*args, **kwargs)
        return self.fallback(*args, **kwargs)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            optimized = super().__getattr__("optimized")
            if hasattr(optimized, name):
                return getattr(optimized, name)
            fallback = super().__getattr__("fallback")
            if hasattr(fallback, name):
                return getattr(fallback, name)
            raise


@dataclass
class KernelInfo:
    """Metadata for one optimized kernel."""
    module_type: str          # e.g. "Qwen2MLP"
    variant_idx: int          # usually 0
    kernel_path: Path         # path to best_kernel.py
    input_path: Path          # path to input_tensors.pt
    meta_path: Path           # path to meta_data.json
    config: dict              # from meta_data.json "config"
    speedup: float            # from result.json (isolated KernelBench speedup)
    backend: str              # "triton" or "cuda"
    run_name: str             # e.g. "glm-5_triton_auto_t1"
    percentage: float = 0.0       # % of total model time for this captured instance
    group_total_pct: float = 0.0  # % of total model time for all instances of this type
    module_path: str = ""         # e.g., "features.10.block.0"
    input_shapes: list = field(default_factory=list)  # captured input shapes
    stage_role: str = ""
    original_module_type: str = ""


@dataclass
class DispatchTemplateInfo:
    """Deterministic runtime-dispatch template metadata."""
    original_module_type: str
    template_module_type: str
    template_dir: Path
    template_path: Path
    phase_module_types: dict[str, str]
    available_stages: list[str]
    template_kind: str = "attention_prefill_decode_dispatch_v1"


@dataclass
class PatchPlanEntry:
    """One selected patch to apply later on a fresh model instance."""
    kind: str  # 'module' or 'dispatch'
    name: str
    module_type: str
    info: KernelInfo | None = None
    template: DispatchTemplateInfo | None = None
    prefill_info: KernelInfo | None = None
    decode_info: KernelInfo | None = None


_DYNAMIC_BATCH_SEQ_GUARD_MODULE_TYPES = {
    "RecurrentGemmaMlp",
    "RecurrentGemmaRMSNorm",
    "RecurrentGemmaRglru",
}


def _shape_guard_policy_for_module(module_type: str) -> str:
    if module_type in _DYNAMIC_BATCH_SEQ_GUARD_MODULE_TYPES:
        return "dynamic_batch_seq"
    return "exact"


class ModelPatcher:
    """Discover and hot-swap optimized kernels into a PyTorch model.

    Each kernel lives in best_kernel.py and defines a ``ModelNew`` class
    that is a drop-in replacement for the original module (same state-dict
    keys, same forward signature).

    Workspace layout expected::

        {workspace}/{ModuleType}/{variant}/optimizer_output/{run}/
            best_kernel.py
            result.json
        {workspace}/{ModuleType}/{variant}/
            input_tensors.pt
            meta_data.json

    Example::

        patcher = ModelPatcher("workspace/Qwen2.5-Omni-3B")
        kernels = patcher.discover_kernels()
        patcher.patch(model, kernels)
    """

    def __init__(
        self,
        workspace_dir: str | Path,
        retain_originals: bool = True,
        correctness_rel_err_threshold: float = 0.05,
    ):
        self.workspace_dir = Path(workspace_dir)
        self.retain_originals = retain_originals
        self.correctness_rel_err_threshold = float(correctness_rel_err_threshold)
        # name -> (module_path_str, original_module) saved for unpatch
        # name -> (original_module, device) saved for unpatch
        self._saved: dict[str, tuple[nn.Module, torch.device]] = {}

    # ------------------------------------------------------------------
    # Kernel discovery
    # ------------------------------------------------------------------

    def discover_kernels(self) -> dict[str, list[KernelInfo]]:
        """Scan workspace and return the best kernel per module type.

        If multiple optimizer runs exist, picks the one with highest speedup.
        """
        kernels: dict[str, KernelInfo] = {}

        for module_dir in sorted(self.workspace_dir.iterdir()):
            if not module_dir.is_dir():
                continue
            module_type = module_dir.name
            # ignore non-module dirs like "benchmark"

            for variant_dir in sorted(module_dir.iterdir()):
                if not variant_dir.is_dir():
                    continue
                try:
                    variant_idx = int(variant_dir.name)
                except ValueError:
                    continue

                opt_dir = variant_dir / "optimizer_output"
                if not opt_dir.exists():
                    continue

                input_path = variant_dir / "input_tensors.pt"
                meta_path = variant_dir / "meta_data.json"
                if not input_path.exists() or not meta_path.exists():
                    continue

                config = {}
                percentage = 0.0
                group_total_pct = 0.0
                module_path = ""
                input_shapes = []
                stage_role = ""
                original_module_type = ""
                try:
                    meta = json.loads(meta_path.read_text())
                    config = meta.get("config", {})
                    percentage = meta.get("percentage", 0.0)
                    group_total_pct = meta.get("group_total_pct", 0.0)
                    module_path = meta.get("module_path", "")
                    input_shapes = meta.get("input_shapes", [])
                    stage_role = meta.get("stage_role", "")
                    original_module_type = meta.get("original_module_type", "")
                except Exception:
                    pass

                # Find best run for THIS variant
                best_for_variant: KernelInfo | None = None
                for run_dir in sorted(opt_dir.iterdir()):
                    if not run_dir.is_dir():
                        continue
                    kernel_path = run_dir / "best_kernel.py"
                    result_path = run_dir / "result.json"
                    if not kernel_path.exists() or not result_path.exists():
                        continue
                    try:
                        result = json.loads(result_path.read_text())
                    except Exception:
                        continue
                    speedup = result.get("speedup")
                    if speedup is None or speedup <= 1.0:
                        continue
                    backend = result.get("backend", "triton")
                    info = KernelInfo(
                        module_type=module_type,
                        variant_idx=variant_idx,
                        kernel_path=kernel_path,
                        input_path=input_path,
                        meta_path=meta_path,
                        config=config,
                        speedup=speedup,
                        backend=backend,
                        run_name=run_dir.name,
                        percentage=percentage,
                        group_total_pct=group_total_pct,
                        module_path=module_path,
                        input_shapes=input_shapes,
                        stage_role=stage_role,
                        original_module_type=original_module_type,
                    )
                    if best_for_variant is None or speedup > best_for_variant.speedup:
                        best_for_variant = info
                
                if best_for_variant is not None:
                    if module_type not in kernels:
                        kernels[module_type] = []
                    kernels[module_type].append(best_for_variant)

        return kernels

    def discover_dispatch_templates(self) -> list[DispatchTemplateInfo]:
        """Discover deterministic dispatch templates emitted at extract time."""
        templates: list[DispatchTemplateInfo] = []
        for module_dir in sorted(self.workspace_dir.iterdir()):
            if not module_dir.is_dir() or not module_dir.name.endswith("Template"):
                continue
            for variant_dir in sorted(module_dir.iterdir()):
                if not variant_dir.is_dir():
                    continue
                meta_path = variant_dir / "template_meta.json"
                template_path = variant_dir / "dispatch_template.py"
                if not meta_path.exists() or not template_path.exists():
                    continue
                try:
                    meta = json.loads(meta_path.read_text())
                except Exception:
                    continue
                templates.append(
                    DispatchTemplateInfo(
                        original_module_type=meta.get("original_module_type", module_dir.name.removesuffix("Template")),
                        template_module_type=meta.get("template_module_type", module_dir.name),
                        template_dir=variant_dir,
                        template_path=template_path,
                        phase_module_types=dict(meta.get("phase_module_types", {})),
                        available_stages=list(meta.get("available_stages", [])),
                        template_kind=meta.get("template_kind", "attention_prefill_decode_dispatch_v1"),
                    )
                )
        return templates

    def load_dispatch_builder(self, template_path: Path) -> Callable[..., nn.Module]:
        """Import dispatch_template.py and return build_dispatch_module()."""
        path_digest = hashlib.sha1(str(template_path.resolve()).encode()).hexdigest()[:16]
        unique_name = f"_llm4llm_dispatch_{path_digest}"
        if unique_name in sys.modules:
            return sys.modules[unique_name].build_dispatch_module
        spec = importlib.util.spec_from_file_location(unique_name, template_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[unique_name] = mod
        spec.loader.exec_module(mod)
        if not hasattr(mod, "build_dispatch_module"):
            raise AttributeError(f"No build_dispatch_module() found in {template_path}")
        return mod.build_dispatch_module

    # ------------------------------------------------------------------
    # Kernel loading and instantiation
    # ------------------------------------------------------------------

    def load_model_new_cls(self, kernel_path: Path) -> type:
        """Import best_kernel.py and return the ModelNew class.

        The cache key must be unique per concrete kernel file. Using only
        variant/run names is insufficient because different module types often
        share names like ``0/optimizer_output/glm-5_triton_auto_t1``.
        """
        path_digest = hashlib.sha1(str(kernel_path.resolve()).encode()).hexdigest()[:16]
        unique_name = f"_llm4llm_kernel_{path_digest}"
        if unique_name in sys.modules:
            return sys.modules[unique_name].ModelNew
        spec = importlib.util.spec_from_file_location(unique_name, kernel_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[unique_name] = mod
        spec.loader.exec_module(mod)
        if not hasattr(mod, "ModelNew"):
            raise AttributeError(f"No ModelNew class found in {kernel_path}")
        return mod.ModelNew

    def make_model_new(self, model_new_cls: type, original: nn.Module) -> nn.Module:
        """Instantiate ModelNew and copy weights from the original module."""
        if hasattr(model_new_cls, 'from_original_module') and callable(getattr(model_new_cls, 'from_original_module')):
            new_mod = model_new_cls.from_original_module(original)
        else:
            # Try no-arg constructor first, then with config attrs from original
            try:
                new_mod = model_new_cls()
            except TypeError:
                sig = inspect.signature(model_new_cls.__init__)
                kwargs = {}
                for name, param in sig.parameters.items():
                    if name == "self":
                        continue
                    val = getattr(original, name, None)
                    if val is not None:
                        kwargs[name] = val
                    elif param.default is not inspect.Parameter.empty:
                        pass  # use default
                new_mod = model_new_cls(**kwargs)

        _copy_weights_into_model_new(original, new_mod)

        # Copy lightweight runtime attributes that are not represented in the
        # state_dict. This preserves semantics for modules such as MambaMixer
        # where layer_idx determines which cache slot is read and written.
        skip_attr_names = {
            "_parameters",
            "_buffers",
            "_modules",
            "_non_persistent_buffers_set",
            "_backward_hooks",
            "_backward_pre_hooks",
            "_forward_hooks",
            "_forward_hooks_with_kwargs",
            "_forward_hooks_always_called",
            "_forward_pre_hooks",
            "_forward_pre_hooks_with_kwargs",
            "_state_dict_hooks",
            "_state_dict_pre_hooks",
            "_load_state_dict_pre_hooks",
            "_load_state_dict_post_hooks",
        }
        simple_attr_types = (
            int,
            float,
            bool,
            str,
            bytes,
            tuple,
            list,
            dict,
            torch.dtype,
            torch.device,
            type(None),
        )
        for name in vars(new_mod):
            if name in skip_attr_names or not hasattr(original, name):
                continue
            src_value = getattr(original, name)
            if isinstance(src_value, (nn.Module, nn.Parameter, torch.Tensor)):
                continue
            if not isinstance(src_value, simple_attr_types) and name != "config":
                continue
            try:
                setattr(new_mod, name, src_value)
            except Exception:
                pass

        # Move to same device/dtype as original
        try:
            device = next(original.parameters()).device
            dtype = next(original.parameters()).dtype
        except StopIteration:
            device = torch.device("cpu")
            dtype = None
        if device.type == "cpu":
            raise ValueError("Module is on CPU — Triton kernels require CUDA.")
        new_mod = new_mod.to(device=device) if dtype is None else new_mod.to(device=device, dtype=dtype)

        # Only wrap forward when a device guard or dtype cast is actually needed.
        # The wrapper adds Python overhead on every call which distorts timing
        # comparisons for fast (~0.1 ms) kernels.
        from types import MethodType
        _device_idx = device.index if device.type == "cuda" else None
        _target_dtype = dtype

        needs_device_guard = (
            _device_idx is not None
            and _device_idx != torch.cuda.current_device()
        )
        # Probe the module once to check if output dtype already matches.
        # If it does we can skip the dtype-cast wrapper entirely.
        needs_dtype_cast = False
        if _target_dtype is not None:
            try:
                with torch.no_grad():
                    _probe_in = [t.clone() for t in list(original.parameters())[:0]]
                    # Cannot probe without real inputs; conservatively assume
                    # dtype cast is needed only when param dtypes differ.
                    new_param_dtype = next(new_mod.parameters()).dtype
                    needs_dtype_cast = new_param_dtype != _target_dtype
            except StopIteration:
                pass

        if needs_device_guard or needs_dtype_cast:
            _orig_forward = new_mod.forward

            def _wrapped_forward(self, *args, **kwargs):
                if _device_idx is not None and _device_idx != torch.cuda.current_device():
                    with torch.cuda.device(_device_idx):
                        out = _orig_forward(*args, **kwargs)
                else:
                    out = _orig_forward(*args, **kwargs)

                if _target_dtype is not None:
                    if isinstance(out, torch.Tensor):
                        if out.dtype != _target_dtype:
                            out = out.to(_target_dtype)
                    elif isinstance(out, (list, tuple)):
                        out = type(out)(
                            t.to(_target_dtype) if isinstance(t, torch.Tensor) and t.dtype != _target_dtype else t
                            for t in out
                        )
                return out

            new_mod.forward = MethodType(_wrapped_forward, new_mod)

        _share_compatible_submodules(new_mod, original)
        return new_mod.eval()

    # ------------------------------------------------------------------
    # Model patching / unpatching
    # ------------------------------------------------------------------

    def patch(
        self,
        model: nn.Module,
        kernels: dict[str, list[KernelInfo]] | None = None,
        min_context_speedup: float = 1.0,
        compile_mode: str | None = None,
        correctness_rel_err_threshold: float | None = None,
    ) -> dict[str, int]:
        """Patch all (or given) kernels into the model in-place.

        For each module instance, find the best-fitting variant from the list.
        Returns a dict mapping module_type -> number of instances replaced.

        Args:
            min_context_speedup: Minimum in-context speedup required to accept a
                kernel.  Set to 0.0 to skip the speedup check entirely (useful
                when the optimizer used cold-cache timing that doesn't translate
                to warm-cache in-context measurements).
            compile_mode: If set, use triton_op wrappers and delegate to
                patch_for_compile(). The model is compiled with this mode.
        """
        resolved_rel_err_threshold = (
            self.correctness_rel_err_threshold
            if correctness_rel_err_threshold is None
            else float(correctness_rel_err_threshold)
        )
        if compile_mode is not None:
            return self.patch_for_compile(
                model,
                kernels,
                compile_mode,
                min_context_speedup,
                correctness_rel_err_threshold=resolved_rel_err_threshold,
            )
        if kernels is None:
            kernels = self.discover_kernels()
        replaced: dict[str, int] = {}
        templates = self.discover_dispatch_templates()
        consumed_original_types: set[str] = set()
        consumed_phase_types: set[str] = set()
        for template in templates:
            consumed_original_types.add(template.original_module_type)
            consumed_phase_types.update(template.phase_module_types.values())
            count = self.patch_dispatch_template(
                model,
                template,
                kernels,
                min_context_speedup=min_context_speedup,
                correctness_rel_err_threshold=resolved_rel_err_threshold,
            )
            if count > 0:
                replaced[template.original_module_type] = count
        for module_type, variants in kernels.items():
            if module_type in consumed_original_types or module_type in consumed_phase_types:
                continue
            n = self.patch_module_type(model, module_type, variants,
                                       min_context_speedup=min_context_speedup,
                                       correctness_rel_err_threshold=resolved_rel_err_threshold)
            replaced[module_type] = n
        return replaced

    def select_patch_plan(
        self,
        model: nn.Module,
        kernels: dict[str, list[KernelInfo]] | None = None,
        min_context_speedup: float = 1.0,
        compile_mode: str | None = None,
        correctness_rel_err_threshold: float | None = None,
    ) -> tuple[list[PatchPlanEntry], dict[str, int]]:
        """Select which kernels would be accepted, without mutating the model."""
        resolved_rel_err_threshold = (
            self.correctness_rel_err_threshold
            if correctness_rel_err_threshold is None
            else float(correctness_rel_err_threshold)
        )
        if compile_mode is not None:
            raise NotImplementedError('select_patch_plan does not support compile_mode')
        if kernels is None:
            kernels = self.discover_kernels()
        plan: list[PatchPlanEntry] = []
        replaced: dict[str, int] = {}
        templates = self.discover_dispatch_templates()
        consumed_original_types: set[str] = set()
        consumed_phase_types: set[str] = set()
        for template in templates:
            consumed_original_types.add(template.original_module_type)
            consumed_phase_types.update(template.phase_module_types.values())
            entries = self._select_dispatch_plan_entries(
                model,
                template,
                kernels,
                min_context_speedup=min_context_speedup,
                correctness_rel_err_threshold=resolved_rel_err_threshold,
            )
            if entries:
                plan.extend(entries)
                replaced[template.original_module_type] = len(entries)
        for module_type, variants in kernels.items():
            if module_type in consumed_original_types or module_type in consumed_phase_types:
                continue
            entries = self._select_module_plan_entries(
                model,
                module_type,
                variants,
                min_context_speedup=min_context_speedup,
                correctness_rel_err_threshold=resolved_rel_err_threshold,
            )
            replaced[module_type] = len(entries)
            if entries:
                plan.extend(entries)
        return plan, replaced

    def apply_patch_plan(
        self,
        model: nn.Module,
        plan: list[PatchPlanEntry],
    ) -> dict[str, int]:
        """Apply a previously selected plan to a fresh model instance."""
        replaced: dict[str, int] = {}
        for entry in plan:
            try:
                if entry.kind == 'dispatch':
                    self._apply_dispatch_plan_entry(model, entry)
                else:
                    self._apply_module_plan_entry(model, entry)
                replaced[entry.module_type] = replaced.get(entry.module_type, 0) + 1
            except Exception as exc:
                print(f"    Apply {entry.name} failed: {exc}")
                continue
        return replaced

    def _select_dispatch_plan_entries(
        self,
        model: nn.Module,
        template: DispatchTemplateInfo,
        kernels: dict[str, list[KernelInfo]],
        min_context_speedup: float = 1.0,
        correctness_rel_err_threshold: float | None = None,
    ) -> list[PatchPlanEntry]:
        prefill_type = template.phase_module_types.get('prefill', '')
        decode_type = template.phase_module_types.get('decode', '')
        prefill_variants = kernels.get(prefill_type, [])
        decode_variants = kernels.get(decode_type, [])
        if not prefill_variants and not decode_variants:
            return []
        entries: list[PatchPlanEntry] = []
        targets = [
            (name, mod)
            for name, mod in model.named_modules()
            if type(mod).__name__ == template.original_module_type
        ]
        for name, original in targets:
            _cleanup_cuda_memory()
            prefill_mod = None
            prefill_info = None
            decode_mod = None
            decode_info = None
            if prefill_variants:
                prefill_mod, prefill_info = self._select_variant_for_template(
                    original,
                    prefill_variants,
                    min_context_speedup=min_context_speedup,
                    preserve_cache=False,
                    correctness_rel_err_threshold=correctness_rel_err_threshold,
                )
            if decode_variants:
                decode_mod, decode_info = self._select_variant_for_template(
                    original,
                    decode_variants,
                    min_context_speedup=min_context_speedup,
                    preserve_cache=True,
                    correctness_rel_err_threshold=correctness_rel_err_threshold,
                )
            if prefill_info is None and decode_info is None:
                print(f"    Skip {name}: no dispatch phase kernel matched")
            else:
                parts = []
                if prefill_info is not None:
                    parts.append(f"prefill:v{prefill_info.variant_idx}")
                if decode_info is not None:
                    parts.append(f"decode:v{decode_info.variant_idx}")
                print(f"    Selected {name} with {template.template_module_type} ({', '.join(parts)})")
                entries.append(PatchPlanEntry(
                    kind='dispatch',
                    name=name,
                    module_type=template.original_module_type,
                    template=template,
                    prefill_info=prefill_info,
                    decode_info=decode_info,
                ))
            del prefill_mod, decode_mod
            _cleanup_cuda_memory()
        return entries

    def _select_module_variant(
        self,
        original: nn.Module,
        variants: list[KernelInfo],
        min_context_speedup: float = 1.0,
        correctness_rel_err_threshold: float | None = None,
    ) -> tuple[nn.Module | None, KernelInfo | None]:
        resolved_rel_err_threshold = (
            self.correctness_rel_err_threshold
            if correctness_rel_err_threshold is None
            else float(correctness_rel_err_threshold)
        )
        sorted_variants = sorted(
            variants,
            key=lambda x: (x.group_total_pct or x.percentage) * x.speedup,
            reverse=True,
        )
        for info in sorted_variants:
            new_mod = None
            raw = None
            verify_args = None
            verify_kwargs = None
            accepted = False
            try:
                model_new_cls = self.load_model_new_cls(info.kernel_path)
                try:
                    new_mod = self.make_model_new(model_new_cls, original)
                except ValueError as _ve:
                    print(f"      variant {info.variant_idx}: rejected — {_ve}")
                    continue
                if info.input_path.exists():
                    try:
                        raw = torch.load(info.input_path, map_location='cpu', weights_only=False)
                        device = next(original.parameters()).device
                        verify_args, verify_kwargs = _prepare_verify_call(raw, device)
                        verify_args, verify_kwargs = _align_floating_verify_inputs_to_module(original, verify_args, verify_kwargs)
                        with torch.no_grad():
                            for _ in range(10):
                                _invoke_module_compat(new_mod, verify_args, verify_kwargs)
                            torch.cuda.synchronize()
                            ref_out = _invoke_module_compat(original, verify_args, verify_kwargs)
                            new_out = _invoke_module_compat(new_mod, verify_args, verify_kwargs)
                        ref_t = ref_out[0] if isinstance(ref_out, (list, tuple)) else ref_out
                        new_t = new_out[0] if isinstance(new_out, (list, tuple)) else new_out
                        if isinstance(ref_t, torch.Tensor) and isinstance(new_t, torch.Tensor):
                            if ref_t.shape != new_t.shape:
                                continue
                            max_diff = (ref_t.float() - new_t.float()).abs().max().item()
                            rel_err = max_diff / (ref_t.float().abs().max().item() + 1e-6)
                            if rel_err > resolved_rel_err_threshold:
                                print(f"      variant {info.variant_idx}: correctness failed (rel_err={rel_err:.3f})")
                                continue
                        if min_context_speedup > 0.0:
                            orig_ms = _time_module(original, verify_args, verify_kwargs, warmup=50, runs=100)
                            new_ms = _time_module(new_mod, verify_args, verify_kwargs, warmup=50, runs=100)
                            ctx_speedup = orig_ms / new_ms if new_ms > 0 else 0.0
                            if ctx_speedup < min_context_speedup:
                                print(f"      variant {info.variant_idx}: in-context speedup {ctx_speedup:.2f}x < {min_context_speedup:.2f} — rejecting")
                                continue
                            print(f"      variant {info.variant_idx}: in-context speedup {ctx_speedup:.2f}x ✓")
                        else:
                            print(f"      variant {info.variant_idx}: speedup check skipped")
                    except Exception as e:
                        print(f"      variant {info.variant_idx}: verification error: {e}")
                        continue
                accepted = True
                return new_mod, info
            except AttributeError as _ae:
                print(f"      variant {info.variant_idx}: rejected — {_ae}")
                continue
            finally:
                if not accepted and new_mod is not None:
                    del new_mod
                del raw, verify_args, verify_kwargs
                _cleanup_cuda_memory()
        return None, None

    def _select_module_plan_entries(
        self,
        model: nn.Module,
        module_type: str,
        variants: list[KernelInfo],
        min_context_speedup: float = 1.0,
        correctness_rel_err_threshold: float | None = None,
    ) -> list[PatchPlanEntry]:
        entries: list[PatchPlanEntry] = []
        targets = [
            (name, mod)
            for name, mod in model.named_modules()
            if type(mod).__name__ == module_type
        ]
        for name, original in targets:
            _cleanup_cuda_memory()
            best_new_mod, best_info = self._select_module_variant(
                original,
                variants,
                min_context_speedup=min_context_speedup,
                correctness_rel_err_threshold=correctness_rel_err_threshold,
            )
            if best_new_mod is not None and best_info is not None:
                path_hint = f" [extracted from {best_info.module_path}]" if best_info.module_path else ''
                print(f"    Selected {name} with variant {best_info.variant_idx}{path_hint}")
                entries.append(PatchPlanEntry(
                    kind='module',
                    name=name,
                    module_type=module_type,
                    info=best_info,
                ))
                del best_new_mod
            else:
                print(f"    Skip {name}: no optimized variant matched shapes")
            _cleanup_cuda_memory()
        return entries

    def _apply_module_plan_entry(self, model: nn.Module, entry: PatchPlanEntry) -> None:
        if entry.info is None:
            raise ValueError('module plan entry missing info')
        original = _get_submodule(model, entry.name)
        model_new_cls = self.load_model_new_cls(entry.info.kernel_path)
        new_mod = self.make_model_new(model_new_cls, original)
        device = next(original.parameters()).device
        wrapped_mod: nn.Module = new_mod
        if entry.info.input_shapes:
            wrapped_mod = _RuntimeShapeGuard(
                new_mod,
                original,
                entry.info.input_shapes,
                _shape_guard_policy_for_module(entry.info.module_type),
            )
            wrapped_mod = wrapped_mod.to(device=device)
        if self.retain_originals:
            self._saved[entry.name] = (original, device)
        _set_submodule(model, entry.name, wrapped_mod)

    def _apply_dispatch_plan_entry(self, model: nn.Module, entry: PatchPlanEntry) -> None:
        if entry.template is None:
            raise ValueError('dispatch plan entry missing template')
        original = _get_submodule(model, entry.name)
        build_dispatch_module = self.load_dispatch_builder(entry.template.template_path)
        prefill_mod = None
        decode_mod = None
        if entry.prefill_info is not None:
            prefill_cls = self.load_model_new_cls(entry.prefill_info.kernel_path)
            prefill_mod = self.make_model_new(prefill_cls, original)
        if entry.decode_info is not None:
            decode_cls = self.load_model_new_cls(entry.decode_info.kernel_path)
            decode_mod = self.make_model_new(decode_cls, original)
        try:
            dispatch_mod = build_dispatch_module(original_module=original, prefill_impl=prefill_mod, decode_impl=decode_mod)
        except TypeError:
            dispatch_mod = build_dispatch_module(original, prefill_mod, decode_mod)
        try:
            device = next(original.parameters()).device
            dtype = next(original.parameters()).dtype
        except StopIteration:
            device = torch.device('cpu')
            dtype = None
        dispatch_mod = dispatch_mod.to(device=device) if dtype is None else dispatch_mod.to(device=device, dtype=dtype)
        if self.retain_originals:
            self._saved[entry.name] = (original, device)
        _set_submodule(model, entry.name, dispatch_mod.eval())

    def patch_dispatch_template(
        self,
        model: nn.Module,
        template: DispatchTemplateInfo,
        kernels: dict[str, list[KernelInfo]],
        min_context_speedup: float = 1.0,
        correctness_rel_err_threshold: float | None = None,
    ) -> int:
        """Patch one module family using a deterministic runtime-dispatch template."""
        prefill_type = template.phase_module_types.get("prefill", "")
        decode_type = template.phase_module_types.get("decode", "")
        prefill_variants = kernels.get(prefill_type, [])
        decode_variants = kernels.get(decode_type, [])
        if not prefill_variants and not decode_variants:
            return 0

        try:
            build_dispatch_module = self.load_dispatch_builder(template.template_path)
        except Exception as exc:
            print(f"  Dispatch template {template.template_module_type}: load failed — {exc}")
            return 0

        count = 0
        targets = [
            (name, mod)
            for name, mod in model.named_modules()
            if type(mod).__name__ == template.original_module_type
        ]
        for name, original in targets:
            _cleanup_cuda_memory()
            prefill_mod = None
            prefill_variant = None
            if prefill_variants:
                prefill_mod, prefill_variant = self._select_variant_for_template(
                    original,
                    prefill_variants,
                    min_context_speedup=min_context_speedup,
                    preserve_cache=False,
                    correctness_rel_err_threshold=correctness_rel_err_threshold,
                )
            decode_mod = None
            decode_variant = None
            if decode_variants:
                decode_mod, decode_variant = self._select_variant_for_template(
                    original,
                    decode_variants,
                    min_context_speedup=min_context_speedup,
                    preserve_cache=True,
                    correctness_rel_err_threshold=correctness_rel_err_threshold,
                )
            if prefill_mod is None and decode_mod is None:
                print(f"    Skip {name}: no dispatch phase kernel matched")
                continue

            try:
                dispatch_mod = build_dispatch_module(original_module=original, prefill_impl=prefill_mod, decode_impl=decode_mod)
            except TypeError:
                dispatch_mod = build_dispatch_module(original, prefill_mod, decode_mod)

            try:
                device = next(original.parameters()).device
                dtype = next(original.parameters()).dtype
            except StopIteration:
                device = torch.device("cpu")
                dtype = None
            dispatch_mod = dispatch_mod.to(device=device) if dtype is None else dispatch_mod.to(device=device, dtype=dtype)
            if self.retain_originals:
                self._saved[name] = (original, device)
            _set_submodule(model, name, dispatch_mod.eval())
            parts = []
            if prefill_variant is not None:
                parts.append(f"prefill:v{prefill_variant.variant_idx}")
            if decode_variant is not None:
                parts.append(f"decode:v{decode_variant.variant_idx}")
            print(f"    Patched {name} with {template.template_module_type} ({', '.join(parts)})")
            count += 1
            _cleanup_cuda_memory()
        return count

    def _select_variant_for_template(
        self,
        original: nn.Module,
        variants: list[KernelInfo],
        min_context_speedup: float = 1.0,
        preserve_cache: bool = False,
        correctness_rel_err_threshold: float | None = None,
    ) -> tuple[nn.Module | None, KernelInfo | None]:
        resolved_rel_err_threshold = (
            self.correctness_rel_err_threshold
            if correctness_rel_err_threshold is None
            else float(correctness_rel_err_threshold)
        )
        sorted_variants = sorted(
            variants,
            key=lambda x: (x.group_total_pct or x.percentage) * x.speedup,
            reverse=True,
        )
        for info in sorted_variants:
            new_mod = None
            raw = None
            verify_args = None
            verify_kwargs = None
            accepted = False
            try:
                model_new_cls = self.load_model_new_cls(info.kernel_path)
                try:
                    new_mod = self.make_model_new(model_new_cls, original)
                except ValueError as exc:
                    print(f"      variant {info.variant_idx}: rejected — {exc}")
                    continue
                if info.input_path.exists():
                    try:
                        device = next(original.parameters()).device
                        raw = torch.load(info.input_path, map_location="cpu", weights_only=False)
                        verify_args, verify_kwargs = _prepare_verify_call(raw, device, preserve_cache=preserve_cache)
                        verify_args, verify_kwargs = _align_floating_verify_inputs_to_module(original, verify_args, verify_kwargs)
                        try:
                            with torch.no_grad():
                                for _ in range(5):
                                    call_args, call_kwargs = _clone_verify_call(verify_args, verify_kwargs)
                                    _invoke_module_compat(new_mod, call_args, call_kwargs)
                                torch.cuda.synchronize()
                                ref_args, ref_kwargs = _clone_verify_call(verify_args, verify_kwargs)
                                new_args, new_kwargs = _clone_verify_call(verify_args, verify_kwargs)
                                ref_out = _invoke_module_compat(original, ref_args, ref_kwargs)
                                new_out = _invoke_module_compat(new_mod, new_args, new_kwargs)
                        except Exception as exc:
                            if not preserve_cache or not _looks_like_decode_mask_length_error(exc):
                                raise
                            verify_args, verify_kwargs = _prepare_verify_call(
                                raw,
                                device,
                                preserve_cache=preserve_cache,
                                decode_mask_slack=1,
                            )
                            verify_args, verify_kwargs = _align_floating_verify_inputs_to_module(original, verify_args, verify_kwargs)
                            with torch.no_grad():
                                for _ in range(5):
                                    call_args, call_kwargs = _clone_verify_call(verify_args, verify_kwargs)
                                    _invoke_module_compat(new_mod, call_args, call_kwargs)
                                torch.cuda.synchronize()
                                ref_args, ref_kwargs = _clone_verify_call(verify_args, verify_kwargs)
                                new_args, new_kwargs = _clone_verify_call(verify_args, verify_kwargs)
                                ref_out = _invoke_module_compat(original, ref_args, ref_kwargs)
                                new_out = _invoke_module_compat(new_mod, new_args, new_kwargs)
                        ref_t = ref_out[0] if isinstance(ref_out, (list, tuple)) else ref_out
                        new_t = new_out[0] if isinstance(new_out, (list, tuple)) else new_out
                        if isinstance(ref_t, torch.Tensor) and isinstance(new_t, torch.Tensor):
                            if ref_t.shape != new_t.shape:
                                continue
                            max_diff = (ref_t.float() - new_t.float()).abs().max().item()
                            rel_err = max_diff / (ref_t.float().abs().max().item() + 1e-6)
                            if rel_err > resolved_rel_err_threshold:
                                print(f"      variant {info.variant_idx}: correctness failed (rel_err={rel_err:.3f})")
                                continue
                        if min_context_speedup > 0.0:
                            orig_ms = _time_module(original, verify_args, verify_kwargs, warmup=30, runs=50, preserve_state=preserve_cache)
                            new_ms = _time_module(new_mod, verify_args, verify_kwargs, warmup=30, runs=50, preserve_state=preserve_cache)
                            ctx_speedup = orig_ms / new_ms if new_ms > 0 else 0.0
                            if ctx_speedup < min_context_speedup:
                                print(f"      variant {info.variant_idx}: in-context speedup {ctx_speedup:.2f}x < {min_context_speedup:.2f} — rejecting")
                                continue
                            print(f"      variant {info.variant_idx}: in-context speedup {ctx_speedup:.2f}x ✓")
                    except Exception as exc:
                        print(f"      variant {info.variant_idx}: verification error: {exc}")
                        continue
                accepted = True
                return new_mod, info
            except AttributeError as exc:
                print(f"      variant {info.variant_idx}: rejected — {exc}")
                continue
            finally:
                if not accepted and new_mod is not None:
                    del new_mod
                del raw, verify_args, verify_kwargs
                _cleanup_cuda_memory()
        return None, None

    def patch_module_type(
        self,
        model: nn.Module,
        module_type: str,
        variants: list[KernelInfo],
        min_context_speedup: float = 1.0,
        correctness_rel_err_threshold: float | None = None,
    ) -> int:
        """Replace submodules with the best-fitting optimized variant."""
        count = 0
        targets = [
            (name, mod)
            for name, mod in model.named_modules()
            if type(mod).__name__ == module_type
        ]
        for name, original in targets:
            _cleanup_cuda_memory()
            best_new_mod, best_info = self._select_module_variant(
                original,
                variants,
                min_context_speedup=min_context_speedup,
                correctness_rel_err_threshold=correctness_rel_err_threshold,
            )
            if best_new_mod is not None and best_info is not None:
                device = next(original.parameters()).device
                if self.retain_originals:
                    original.to('cpu')
                    _cleanup_cuda_memory()
                    saved_original = copy.deepcopy(original)
                    original.to(device)
                    self._saved[name] = (saved_original, device)
                wrapped_mod: nn.Module = best_new_mod
                if best_info.input_shapes:
                    wrapped_mod = _RuntimeShapeGuard(
                        best_new_mod,
                        original,
                        best_info.input_shapes,
                        _shape_guard_policy_for_module(best_info.module_type),
                    )
                    wrapped_mod = wrapped_mod.to(device=device)
                _set_submodule(model, name, wrapped_mod)
                path_hint = f" [extracted from {best_info.module_path}]" if best_info.module_path else ''
                print(f"    Patched {name} with variant {best_info.variant_idx}{path_hint}")
                count += 1
            else:
                print(f"    Skip {name}: no optimized variant matched shapes")
            _cleanup_cuda_memory()
        return count

    def unpatch(self, model: nn.Module) -> None:
        """Restore all original modules."""
        for name, (original, device) in self._saved.items():
            original.to(device)
            _set_submodule(model, name, original)
        self._saved.clear()

    def unpatch_type(self, model: nn.Module, module_type: str) -> None:
        """Restore only modules of a given type."""
        to_remove = []
        for name, (original, device) in self._saved.items():
            if type(original).__name__ == module_type:
                original.to(device)
                _set_submodule(model, name, original)
                to_remove.append(name)
        for name in to_remove:
            del self._saved[name]

    # ------------------------------------------------------------------
    # torch.compile + triton_op patching
    # ------------------------------------------------------------------

    def patch_for_compile(
        self,
        model: nn.Module,
        kernels: dict[str, list[KernelInfo]] | None = None,
        compile_mode: str = "max-autotune-no-cudagraphs",
        min_context_speedup: float = 1.0,
        correctness_rel_err_threshold: float | None = None,
    ) -> dict[str, int]:
        """Patch with triton_op wrappers and return torch.compile'd model.

        Unlike eager patching, this wraps optimized kernels as triton_op
        so they integrate with torch.compile's graph-level optimizations.

        Falls back to eager ModelNew patching for kernels that fail triton_op
        wrapping.
        """
        from llm4llm.patcher.triton_op_wrapper import TritonOpWrapper, TritonOpKernel

        resolved_rel_err_threshold = (
            self.correctness_rel_err_threshold
            if correctness_rel_err_threshold is None
            else float(correctness_rel_err_threshold)
        )
        if kernels is None:
            kernels = self.discover_kernels()

        model_name = self.workspace_dir.name
        wrapper = TritonOpWrapper()
        cache_dir = self.workspace_dir / "triton_ops"
        replaced: dict[str, int] = {}

        for module_type, variants in kernels.items():
            count = 0
            # Sort by importance-weighted impact
            sorted_variants = sorted(
                variants,
                key=lambda x: (x.group_total_pct or x.percentage) * x.speedup,
                reverse=True,
            )

            targets = [
                (name, mod)
                for name, mod in model.named_modules()
                if type(mod).__name__ == module_type
            ]

            # Pre-generate triton_op code for each variant (AST parsing is
            # independent of the target module instance).
            triton_op_cache: dict[int, tuple] = {}  # variant_idx -> (kernel, cls)
            for info in sorted_variants:
                try:
                    tok = wrapper.wrap_kernel(info, model_name)
                    cls = wrapper.load_fused_module(tok, cache_dir=cache_dir)
                    triton_op_cache[info.variant_idx] = (tok, cls)
                except Exception as e:
                    print(f"      triton_op wrap v{info.variant_idx}: {e}")

            for name, original in targets:
                patched = False

                for info in sorted_variants:
                    # Shape check: verify parameter shapes match before
                    # attempting any kernel execution.  This prevents CUDA
                    # illegal-memory-access errors from shape mismatches.
                    if not _params_shapes_match(original, info):
                        continue

                    # Try triton_op wrapping
                    cached = triton_op_cache.get(info.variant_idx)
                    if cached is not None:
                        try:
                            _tok, fused_cls = cached
                            fused_mod = fused_cls(original)
                            device = next(original.parameters()).device
                            fused_mod = fused_mod.to(device).eval()

                            # Correctness check
                            if info.input_path.exists():
                                raw = torch.load(info.input_path, map_location="cpu",
                                                 weights_only=False)
                                verify_inputs = list(raw) if isinstance(raw, (list, tuple)) else [raw]
                                inputs_gpu = [t.to(device) for t in verify_inputs]

                                with torch.no_grad():
                                    for _ in range(5):
                                        fused_mod(*inputs_gpu)
                                    torch.cuda.synchronize()

                                    ref_out = original(*inputs_gpu)
                                    new_out = fused_mod(*inputs_gpu)

                                ref_t = ref_out[0] if isinstance(ref_out, (list, tuple)) else ref_out
                                new_t = new_out[0] if isinstance(new_out, (list, tuple)) else new_out

                                if isinstance(ref_t, torch.Tensor) and isinstance(new_t, torch.Tensor):
                                    if ref_t.shape != new_t.shape:
                                        print(f"      triton_op v{info.variant_idx}: output shape mismatch")
                                        continue
                                    rel_err = ((ref_t.float() - new_t.float()).abs().max().item() /
                                               (ref_t.float().abs().max().item() + 1e-6))
                                    if rel_err > resolved_rel_err_threshold:
                                        print(f"      triton_op v{info.variant_idx}: "
                                              f"correctness failed (rel_err={rel_err:.3f})")
                                        continue

                            # Accept this triton_op kernel.
                            # NOTE: Do NOT move original to CPU — FusedModule
                            # shares child module references with it.
                            self._saved[name] = (original, device)
                            _set_submodule(model, name, fused_mod)
                            print(f"    Patched {name} with triton_op (v{info.variant_idx})")
                            patched = True
                            count += 1
                            break

                        except Exception as e:
                            msg = str(e)
                            print(f"      triton_op v{info.variant_idx} failed: {msg}")
                            if "illegal memory access" in msg or "CUDA error" in msg:
                                # CUDA context corrupted — cannot continue
                                torch.cuda.synchronize()
                                break

                if not patched:
                    # Fallback: try eager ModelNew patching (reuses existing
                    # shape-checked make_model_new which raises ValueError on
                    # parameter count/shape mismatch).
                    for info in sorted_variants:
                        try:
                            model_new_cls = self.load_model_new_cls(info.kernel_path)
                            new_mod = self.make_model_new(model_new_cls, original)

                            if info.input_path.exists() and min_context_speedup > 0.0:
                                raw = torch.load(info.input_path, map_location="cpu",
                                                 weights_only=False)
                                device = next(original.parameters()).device
                                verify_args, verify_kwargs = _prepare_verify_call(raw, device)
                                verify_args, verify_kwargs = _align_floating_verify_inputs_to_module(original, verify_args, verify_kwargs)

                                with torch.no_grad():
                                    for _ in range(10):
                                        _invoke_module_compat(new_mod, verify_args, verify_kwargs)
                                    torch.cuda.synchronize()

                                    ref_out = _invoke_module_compat(original, verify_args, verify_kwargs)
                                    new_out = _invoke_module_compat(new_mod, verify_args, verify_kwargs)
                                ref_t = ref_out[0] if isinstance(ref_out, (list, tuple)) else ref_out
                                new_t = new_out[0] if isinstance(new_out, (list, tuple)) else new_out
                                if isinstance(ref_t, torch.Tensor) and isinstance(new_t, torch.Tensor):
                                    if ref_t.shape != new_t.shape:
                                        continue
                                    rel_err = ((ref_t.float() - new_t.float()).abs().max().item() /
                                               (ref_t.float().abs().max().item() + 1e-6))
                                    if rel_err > resolved_rel_err_threshold:
                                        continue

                            device = next(original.parameters()).device
                            original.to("cpu")
                            self._saved[name] = (original, device)
                            _set_submodule(model, name, new_mod)
                            print(f"    Patched {name} with eager fallback (v{info.variant_idx})")
                            count += 1
                            break
                        except Exception:
                            continue

            replaced[module_type] = count

        return replaced

    # ------------------------------------------------------------------
    # Benchmarking helpers
    # ------------------------------------------------------------------

    def benchmark_module(
        self,
        original: nn.Module,
        optimized: nn.Module,
        inputs: list[torch.Tensor],
        warmup: int = 20,
        runs: int = 200,
    ) -> dict[str, float]:
        """Benchmark original vs optimized module on given inputs.

        Returns {"original_ms", "optimized_ms", "speedup"}.
        """
        device = _infer_device(original)
        inputs_gpu = [t.to(device) for t in inputs]
        kwargs_gpu: dict[str, Any] = {}

        orig_ms = _time_module(original, inputs_gpu, kwargs_gpu, warmup, runs)
        opt_ms = _time_module(optimized, inputs_gpu, kwargs_gpu, warmup, runs)
        return {
            "original_ms": orig_ms,
            "optimized_ms": opt_ms,
            "speedup": orig_ms / opt_ms if opt_ms > 0 else 0.0,
        }

    def benchmark_model(
        self,
        model: nn.Module,
        run_fn: Callable | None = None,
        input_fn: Callable | None = None,
        warmup: int = 2,
        runs: int = 5,
    ) -> float:
        """Benchmark full model. Returns average latency in ms.

        Uses run_fn(model) if provided, else input_fn() + model(**inputs).
        """
        model.eval()

        def _run():
            with torch.no_grad():
                if run_fn is not None:
                    run_fn(model)
                elif input_fn is not None:
                    inputs = input_fn()
                    if isinstance(inputs, dict):
                        model(**inputs)
                    elif isinstance(inputs, (list, tuple)):
                        model(*inputs)
                    else:
                        model(inputs)
                else:
                    raise ValueError("Provide run_fn or input_fn")

        for _ in range(warmup):
            _run()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(runs):
            _run()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / runs * 1000


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

def _get_submodule(model: nn.Module, name: str) -> nn.Module:
    if hasattr(model, 'get_submodule'):
        return model.get_submodule(name)
    parts = name.split('.')
    current = model
    for part in parts:
        current = getattr(current, part)
    return current


def _set_submodule(model: nn.Module, name: str, new_mod: nn.Module) -> None:
    """Set a submodule by dotted name."""
    if name == "":
        raise ValueError("Cannot replace root module")
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


def _copy_weights_into_model_new(original: nn.Module, new_mod: nn.Module) -> None:
    """Copy weights into ModelNew, allowing explicit state-dict fusion adapters."""
    orig_params = list(original.parameters())
    new_params = list(new_mod.parameters())
    if len(orig_params) == len(new_params):
        for i, (p_orig, p_new) in enumerate(zip(orig_params, new_params)):
            if p_orig.shape != p_new.shape:
                raise ValueError(
                    f"Shape mismatch for parameter index {i}: original {tuple(p_orig.shape)} "
                    f"vs ModelNew {tuple(p_new.shape)}."
                )
            p_new.data.copy_(p_orig.data)

        orig_buffers = list(original.buffers())
        new_buffers = list(new_mod.buffers())
        if len(orig_buffers) == len(new_buffers):
            for b_orig, b_new in zip(orig_buffers, new_buffers):
                if b_orig.shape == b_new.shape:
                    b_new.copy_(b_orig)
        return

    try:
        load_result = new_mod.load_state_dict(original.state_dict(), strict=False)
    except Exception as exc:
        raise ValueError(
            f"Parameter count mismatch: original {len(orig_params)} vs ModelNew {len(new_params)}. "
            f"state_dict fallback failed: {exc}"
        ) from exc

    missing = list(getattr(load_result, "missing_keys", []))
    unexpected = list(getattr(load_result, "unexpected_keys", []))
    if missing or unexpected:
        raise ValueError(
            f"Parameter count mismatch: original {len(orig_params)} vs ModelNew {len(new_params)}. "
            f"state_dict fallback incomplete: missing={missing}, unexpected={unexpected}"
        )


def _params_shapes_match(original: nn.Module, info: "KernelInfo") -> bool:
    """Check if original module is weight-compatible with the variant's ModelNew.

    Prefer exact parameter-order matching; if that differs, allow explicit
    state-dict remapping implemented by ModelNew._load_from_state_dict().
    """
    try:
        unique_name = (f"_llm4llm_kernel_"
                       f"{info.kernel_path.parent.parent.parent.name}_"
                       f"{info.kernel_path.parent.name}")
        if unique_name in sys.modules:
            model_new_cls = sys.modules[unique_name].ModelNew
        else:
            spec = importlib.util.spec_from_file_location(unique_name, info.kernel_path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[unique_name] = mod
            spec.loader.exec_module(mod)
            model_new_cls = mod.ModelNew

        try:
            new_mod = model_new_cls()
        except TypeError:
            sig = inspect.signature(model_new_cls.__init__)
            kwargs = {}
            for name, param in sig.parameters.items():
                if name == "self":
                    continue
                val = getattr(original, name, None)
                if val is not None:
                    kwargs[name] = val
            new_mod = model_new_cls(**kwargs)

        _copy_weights_into_model_new(original, new_mod)
        return True
    except Exception:
        return False


def _infer_device(module: nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _cleanup_cuda_memory() -> None:
    gc.collect()
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def _modules_are_state_compatible(new_child: nn.Module, orig_child: nn.Module) -> bool:
    if type(new_child) is not type(orig_child):
        return False
    new_state = new_child.state_dict()
    orig_state = orig_child.state_dict()
    if new_state.keys() != orig_state.keys():
        return False
    for key in new_state.keys():
        if tuple(new_state[key].shape) != tuple(orig_state[key].shape):
            return False
    return True


def _share_compatible_submodules(new_mod: nn.Module, original: nn.Module) -> int:
    shared = 0

    def _share(dst_parent: nn.Module, src_parent: nn.Module) -> None:
        nonlocal shared
        for child_name, dst_child in list(dst_parent.named_children()):
            if not hasattr(src_parent, child_name):
                continue
            src_child = getattr(src_parent, child_name)
            if _modules_are_state_compatible(dst_child, src_child):
                setattr(dst_parent, child_name, src_child)
                shared += 1
                continue
            _share(dst_child, src_child)

    _share(new_mod, original)
    return shared


def _looks_like_decode_mask_length_error(exc: Exception) -> bool:
    msg = str(exc)
    return (
        "must match the size of tensor b" in msg
        and "dimension 3" in msg
    )


def _clone_mamba_cache(cache: Any, device: torch.device | None = None):
    class _Cfg:
        pass

    cfg = _Cfg()
    cfg.intermediate_size = int(cache.intermediate_size)
    cfg.state_size = int(cache.ssm_state_size)
    cfg.conv_kernel = int(cache.conv_kernel_size)
    cfg.num_hidden_layers = len(cache.conv_states)

    src_dtype = cache.conv_states[0].dtype if getattr(cache, 'conv_states', None) else torch.float32
    src_device = cache.conv_states[0].device if getattr(cache, 'conv_states', None) else torch.device('cpu')
    target_device = device if device is not None else src_device

    cloned = type(cache)(cfg, max_batch_size=int(cache.max_batch_size), dtype=src_dtype, device=target_device)
    for i, state in enumerate(cache.conv_states):
        cloned.conv_states[i].copy_(state.to(device=target_device))
    for i, state in enumerate(cache.ssm_states):
        cloned.ssm_states[i].copy_(state.to(device=target_device))
    return cloned


def _move_cache_to_device(cache: Any, device: torch.device):
    if hasattr(cache, 'conv_states') and hasattr(cache, 'ssm_states') and hasattr(cache, 'update_conv_state'):
        try:
            return _clone_mamba_cache(cache, device=device)
        except Exception:
            pass

    moved = copy.deepcopy(cache)

    def _move_obj_tensors(obj: Any):
        if isinstance(obj, torch.Tensor):
            return obj.to(device)
        if isinstance(obj, tuple):
            return tuple(_move_obj_tensors(v) for v in obj)
        if isinstance(obj, list):
            return [_move_obj_tensors(v) for v in obj]
        if isinstance(obj, dict):
            return {k: _move_obj_tensors(v) for k, v in obj.items()}
        if hasattr(obj, '__dict__'):
            for name, value in vars(obj).items():
                try:
                    setattr(obj, name, _move_obj_tensors(value))
                except Exception:
                    pass
            if hasattr(obj, 'device'):
                try:
                    obj.device = device
                except Exception:
                    pass
        return obj

    return _move_obj_tensors(moved)


def _move_to_device(value: Any, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_to_device(v, device) for v in value)
    if isinstance(value, list):
        return [_move_to_device(v, device) for v in value]
    if isinstance(value, dict):
        return {k: _move_to_device(v, device) for k, v in value.items()}
    if hasattr(value, 'layers') and hasattr(value, 'reset'):
        return _move_cache_to_device(value, device)
    if (
        hasattr(value, 'reset')
        and hasattr(value, 'conv_states')
        and hasattr(value, 'ssm_states')
        and hasattr(value, 'update_conv_state')
    ):
        return _move_cache_to_device(value, device)
    return value


def _rebuild_decode_attention_mask(args: list[Any], kwargs: dict[str, Any], decode_mask_slack: int = 0) -> None:
    if not isinstance(kwargs, dict):
        return
    pkv = kwargs.get('past_key_values')
    attention_mask = kwargs.get('attention_mask')
    hidden_states = kwargs.get('hidden_states')
    cache_position = kwargs.get('cache_position')
    if hidden_states is None and len(args) > 0 and isinstance(args[0], torch.Tensor):
        hidden_states = args[0]
    if pkv is None or attention_mask is None or hidden_states is None:
        return
    if not hasattr(pkv, 'get_seq_length') or not isinstance(attention_mask, torch.Tensor):
        return
    if hidden_states.ndim != 3 or attention_mask.ndim != 4:
        return
    batch_size, q_len = hidden_states.shape[0], hidden_states.shape[1]
    target_kv_len = int(pkv.get_seq_length()) + int(q_len)
    if isinstance(cache_position, torch.Tensor) and cache_position.numel() > 0:
        target_kv_len = max(target_kv_len, int(cache_position.max().item()) + int(q_len) + 1)
    target_kv_len = max(target_kv_len, int(attention_mask.shape[-1])) + int(decode_mask_slack)
    if attention_mask.shape[-1] == target_kv_len:
        return
    kwargs['attention_mask'] = torch.zeros(
        (batch_size, 1, q_len, target_kv_len),
        dtype=attention_mask.dtype,
        device=hidden_states.device,
    )


def _prepare_verify_call(raw: Any, device: torch.device, preserve_cache: bool = False, decode_mask_slack: int = 0) -> tuple[list[Any], dict[str, Any]]:
    if (isinstance(raw, (list, tuple)) and len(raw) > 0
            and isinstance(raw[0], (list, tuple)) and len(raw[0]) == 2
            and isinstance(raw[0][1], dict)):
        args = list(raw[0][0])
        kwargs = dict(raw[0][1])
    else:
        args = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        kwargs = {}

    moved_kwargs = _move_to_device(kwargs, device)
    moved_args = [_move_to_device(v, device) for v in args]
    if preserve_cache:
        _rebuild_decode_attention_mask(moved_args, moved_kwargs, decode_mask_slack=decode_mask_slack)
    if not preserve_cache and isinstance(moved_kwargs, dict) and 'past_key_values' in moved_kwargs:
        pkv = moved_kwargs['past_key_values']
        if pkv is not None and hasattr(pkv, 'get_seq_length'):
            moved_kwargs['past_key_values'] = None
    if not preserve_cache and isinstance(moved_kwargs, dict) and moved_kwargs.get('use_cache', None) is True:
        moved_kwargs['use_cache'] = False

    return moved_args, moved_kwargs


def _infer_module_runtime_dtype(module: nn.Module) -> torch.dtype | None:
    for tensor in module.parameters():
        if tensor.is_floating_point():
            return tensor.dtype
    for tensor in module.buffers():
        if tensor.is_floating_point():
            return tensor.dtype
    return None


def _cast_floating_tensors_to_dtype(value: Any, target_dtype: torch.dtype | None) -> Any:
    if target_dtype is None:
        return value
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and value.dtype != target_dtype:
            return value.to(dtype=target_dtype)
        return value
    if isinstance(value, tuple):
        return tuple(_cast_floating_tensors_to_dtype(v, target_dtype) for v in value)
    if isinstance(value, list):
        return [_cast_floating_tensors_to_dtype(v, target_dtype) for v in value]
    if isinstance(value, dict):
        return {k: _cast_floating_tensors_to_dtype(v, target_dtype) for k, v in value.items()}
    return value


def _align_floating_verify_inputs_to_module(
    module: nn.Module,
    args: list[Any],
    kwargs: dict[str, Any],
) -> tuple[list[Any], dict[str, Any]]:
    target_dtype = _infer_module_runtime_dtype(module)
    if target_dtype is None:
        return args, kwargs
    return (
        [_cast_floating_tensors_to_dtype(v, target_dtype) for v in args],
        {k: _cast_floating_tensors_to_dtype(v, target_dtype) for k, v in kwargs.items()},
    )


def _clone_verify_call(inputs: list[Any], kwargs: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    def _clone(value: Any):
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, tuple):
            return tuple(_clone(v) for v in value)
        if isinstance(value, list):
            return [_clone(v) for v in value]
        if isinstance(value, dict):
            return {k: _clone(v) for k, v in value.items()}
        if hasattr(value, 'conv_states') and hasattr(value, 'ssm_states') and hasattr(value, 'update_conv_state'):
            try:
                return _clone_mamba_cache(value)
            except Exception:
                pass
        try:
            return copy.deepcopy(value)
        except Exception:
            return value

    return [_clone(v) for v in inputs], {k: _clone(v) for k, v in kwargs.items()}


def _prepare_module_call(module: nn.Module, args: list[Any], kwargs: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    try:
        sig = inspect.signature(module.forward)
    except Exception:
        return args, kwargs

    params = [p for name, p in sig.parameters.items() if name != 'self']
    if not params:
        return args, kwargs

    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return args, kwargs

    explicit_kw = {
        name
        for name, p in sig.parameters.items()
        if name != 'self' and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    if kwargs and all(name in explicit_kw for name in kwargs):
        return args, kwargs

    has_varargs = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    if has_varargs:
        flat = list(args)
        flat.extend(kwargs.values())
        return flat, {}

    filtered_kwargs = {k: v for k, v in kwargs.items() if k in explicit_kw}
    if len(filtered_kwargs) == len(kwargs):
        return args, filtered_kwargs

    flat = list(args)
    flat.extend(kwargs.values())
    return flat, {}


def _invoke_module_compat(module: nn.Module, args: list[Any], kwargs: dict[str, Any]):
    call_args, call_kwargs = _prepare_module_call(module, args, kwargs)
    return module(*call_args, **call_kwargs)


def _time_module(
    module: nn.Module,
    inputs: list[Any],
    kwargs: dict[str, Any],
    warmup: int,
    runs: int,
    preserve_state: bool = False,
) -> float:
    """Return average latency in ms (CUDA-event timing, warm-cache)."""
    module.eval()
    with torch.no_grad():
        for _ in range(warmup):
            call_inputs, call_kwargs = _clone_verify_call(inputs, kwargs) if preserve_state else (inputs, kwargs)
            _invoke_module_compat(module, call_inputs, call_kwargs)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(runs):
            call_inputs, call_kwargs = _clone_verify_call(inputs, kwargs) if preserve_state else (inputs, kwargs)
            _invoke_module_compat(module, call_inputs, call_kwargs)
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / runs


# ------------------------------------------------------------------
# Convenience function (backward compat)
# ------------------------------------------------------------------

def patch_model_from_workspace(
    model: nn.Module,
    workspace_dir: str | Path,
    **kwargs,
) -> nn.Module:
    patcher = ModelPatcher(workspace_dir)
    kernels = patcher.discover_kernels()
    patcher.patch(model, kernels)
    return model
