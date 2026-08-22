"""Hotspot identification using forward hooks on nn.Module.

This module identifies the most time-consuming nn.Module types in a model,
with hierarchical display showing parent-child relationships and self-time calculation.
"""

from __future__ import annotations

import torch
from torch import nn
from dataclasses import dataclass, field
from typing import Callable, Any
from collections import defaultdict
import time
import re


@dataclass
class HotspotInfo:
    """Information about a detected hotspot module."""
    module_type: str              # e.g., "Qwen3Attention"
    module_name: str              # e.g., "model.layers.0.self_attn"
    caller: str                   # Parent module type
    depth: int                    # Nesting depth (0 = top-level)
    # Timing
    total_time_ms: float          # Total time including children
    self_time_ms: float           # Time excluding children
    call_count: int
    # Aggregation
    instance_count: int = 1       # Number of instances (for aggregated)
    total_percentage: float = 0.0
    self_percentage: float = 0.0
    # Shape info
    shape_signature: str = ""
    # Representative for extraction
    representative_instance: nn.Module | None = None
    children: list["HotspotInfo"] = field(default_factory=list)
    
    def __repr__(self) -> str:
        return f"HotspotInfo({self.module_type}, self={self.self_percentage:.1f}%)"


class HotspotProfiler:
    """Profile PyTorch models with hierarchical module tracking.
    
    Tracks parent-child relationships and calculates self-time
    (excluding time spent in child modules).
    """
    
    # Container patterns to skip.
    # These are top-level wrappers / transformer layer stacks that we never
    # want to extract as a standalone kernel.  Vision fusion blocks (CNBlock,
    # InvertedResidual, C2f, Bottleneck …) are intentionally NOT listed here
    # so the profiler discovers them automatically without the user having to
    # know their internal class names.
    CONTAINER_PATTERNS = [
        r".*Model$", r".*ForCausalLM$", r".*ForSeq.*$",
        r".*DecoderLayer$", r".*EncoderLayer$",
        r"^ModuleList$", r"^Sequential$", r"^ModuleDict$",
    ]
    
    # Leaf patterns to always include.
    # These are individual op modules (single kernel each).  They are always
    # profiled (for accurate self-time of composite parents), but they are
    # SUPPRESSED from appearing as children under composite modules in the
    # hierarchy display (the parent's total_pct already captures their cost).
    LEAF_PATTERNS = [
        r".*Attention.*", r".*MLP$", r".*FFN$", r".*FeedForward.*",
        r".*RMSNorm$", r".*LayerNorm$", r".*Linear$",
        r".*Embedding$", r".*RotaryEmbedding$", r".*Conv.*",
        r".*GELU$", r".*SiLU.*",
        r".*BatchNorm.*", r".*ReLU.*", r".*Activation.*",
        r".*Dropout.*", r".*Pool.*",
    ]
    
    def __init__(
        self,
        top_k: int = 10,
        min_percentage: float = 0.1,
        include_patterns: list[str] | None = None,
        exclude_patterns: list[str] | None = None,
        verbose: bool = False,
    ):
        self.top_k = top_k
        self.min_percentage = min_percentage
        self.verbose = verbose
        
        self._container_patterns = [re.compile(p) for p in self.CONTAINER_PATTERNS]
        self._leaf_patterns = [re.compile(p, re.IGNORECASE) for p in self.LEAF_PATTERNS]
        
        if include_patterns:
            self._leaf_patterns.extend([re.compile(p) for p in include_patterns])
        if exclude_patterns:
            self._container_patterns.extend([re.compile(p) for p in exclude_patterns])
        
        # Profiling data
        self._hooks: list = []
        self._timings: dict[str, list[float]] = defaultdict(list)
        self._module_instances: dict[str, nn.Module] = {}
        self._module_types: dict[str, str] = {}
        self._module_shapes: dict[str, str] = {}
        self._module_parents: dict[str, str] = {}   # child path -> immediate parent TYPE (for display)
        self._module_ancestor: dict[str, str] = {}  # child path -> nearest profiled ancestor PATH (for self-time)
        self._module_depths: dict[str, int] = {}
        self._start_times: dict[str, float] = {}
        self._child_times: dict[str, float] = defaultdict(float)  # profiled ancestor path -> sum of direct child times
        self._coarse_classes: set[str] = set()  # exact class names filtered by MAX_WEIGHTED_SUBMODULES
    
    # Maximum number of weighted submodules (Conv2d, Linear, ConvTranspose2d,
    # etc.) a module may contain before it is considered too coarse to extract
    # as a single kernel.  A ResNetConvLayer has 1, a ResNetBottleNeckLayer
    # has 3, a ResNetStage has 9-18, ResNetEncoder has 36+.
    # When a module is rejected by this check its *exact* class name is added
    # to self._coarse_classes so the caller can report what was filtered.
    MAX_WEIGHTED_SUBMODULES = 8

    _WEIGHTED_TYPES = (
        nn.Conv1d, nn.Conv2d, nn.Conv3d,
        nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d,
        nn.Linear,
    )

    def _count_weighted_layers(self, module: nn.Module) -> int:
        return sum(
            1 for m in module.modules()
            if isinstance(m, self._WEIGHTED_TYPES)
        )

    def _is_container(self, module_type: str) -> bool:
        return any(p.match(module_type) for p in self._container_patterns)

    def _is_leaf(self, module_type: str) -> bool:
        return any(p.match(module_type) for p in self._leaf_patterns)

    def _should_profile(self, module: nn.Module, module_type: str) -> bool:
        # Explicit leaf patterns win first — they are always included.
        if self._is_leaf(module_type):
            return True
        # Explicit container patterns are always excluded (top-level wrappers,
        # transformer layer stacks, plain Sequential/ModuleList).
        if self._is_container(module_type):
            return False
        # Structural coarseness check: if the module contains too many
        # independent weighted layers it cannot be expressed as a single
        # fused kernel.  We record the exact class name (not a pattern) so
        # callers can report precisely what was filtered and why.
        n_weighted = self._count_weighted_layers(module)
        if n_weighted > self.MAX_WEIGHTED_SUBMODULES:
            if hasattr(self, "_coarse_classes"):
                self._coarse_classes.add(module_type)
            return False
        # Everything else — including composite vision modules like
        # InvertedResidual, CNBlock, C2f, Bottleneck — is profiled.
        return True
    
    def _get_shape_signature(self, inputs: tuple, output: Any) -> str:
        def get_shape(x):
            if isinstance(x, torch.Tensor):
                return str(tuple(x.shape))
            elif isinstance(x, (list, tuple)):
                shapes = [get_shape(item) for item in x[:2] if isinstance(item, torch.Tensor)]
                return f"[{', '.join(shapes)}]" if shapes else "[]"
            return "?"
        
        input_shapes = [get_shape(inp) for inp in inputs[:3] if isinstance(inp, torch.Tensor)]
        return f"({', '.join(input_shapes)}) -> {get_shape(output)}"
    
    def _find_parent(self, name: str, all_names: set[str]) -> str | None:
        """Find the closest profiled parent module."""
        parts = name.split(".")
        for i in range(len(parts) - 1, 0, -1):
            parent_name = ".".join(parts[:i])
            if parent_name in all_names:
                return parent_name
        return None
    
    def _register_hooks(self, model: nn.Module) -> None:
        """Register forward hooks with hierarchy tracking."""
        profiled_names = set()
        
        # Build name -> module type map for ALL modules (for parent lookup)
        self._all_module_types: dict[str, str] = {}
        for name, module in model.named_modules():
            if name:
                self._all_module_types[name] = type(module).__name__
        
        # First pass: collect all profiled module names
        for name, module in model.named_modules():
            if name == "":
                continue
            module_type = type(module).__name__
            if self._should_profile(module, module_type):
                profiled_names.add(name)
                self._module_instances[name] = module
                self._module_types[name] = module_type
                self._module_depths[name] = name.count(".")
        
        # Second pass: find nearest profiled ancestor path (for both self-time
        # accounting and the "Caller" display column).
        #
        # We intentionally use the PROFILED ancestor rather than the immediate
        # parent for the Caller column.  The immediate parent is often an
        # untracked container (nn.Sequential, nn.ModuleList) which is not in
        # profiled_names, so using it causes child modules (e.g. ResNetConvLayer
        # inside ResNetBottleNeckLayer.layer:Sequential) to appear at the top
        # level instead of nested under their logical profiled parent.
        for name in profiled_names:
            # Nearest profiled ancestor path — used for both self-time
            # subtraction and the Caller display column.
            # e.g. "encoder.stages.0.layers.0.layer.0"
            #   → "encoder.stages.0.layers.0"  (ResNetBottleNeckLayer)
            #   because "encoder.stages.0.layers.0.layer" is Sequential (not profiled).
            ancestor_path: str | None = None
            segs = name.split(".")
            for i in range(len(segs) - 1, 0, -1):
                candidate = ".".join(segs[:i])
                if candidate in profiled_names:
                    ancestor_path = candidate
                    break
            self._module_ancestor[name] = ancestor_path  # type: ignore[assignment]

            # Use the profiled ancestor's type as the Caller display column.
            # Falls back to "root" when there is no profiled ancestor (top-level
            # modules like Qwen3Attention whose parent is an excluded DecoderLayer).
            if ancestor_path:
                parent_type = self._module_types.get(ancestor_path, "root")
            else:
                parent_type = "root"
            self._module_parents[name] = parent_type

            module = self._module_instances[name]

            def make_pre_hook(module_name: str):
                def pre_hook(mod, inputs):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    self._start_times[module_name] = time.perf_counter()
                return pre_hook

            def make_post_hook(module_name: str, anc_path: str | None):
                def post_hook(mod, inputs, output):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    end_time = time.perf_counter()
                    start_time = self._start_times.get(module_name, end_time)
                    elapsed_ms = (end_time - start_time) * 1000
                    self._timings[module_name].append(elapsed_ms)

                    # Charge this module's total time to the nearest profiled
                    # ancestor so that ancestor's self-time is correct.
                    if anc_path:
                        self._child_times[anc_path] += elapsed_ms

                    # Capture shape on first call
                    if module_name not in self._module_shapes:
                        self._module_shapes[module_name] = self._get_shape_signature(inputs, output)
                return post_hook

            anc = self._module_ancestor[name]
            pre_handle = module.register_forward_pre_hook(make_pre_hook(name))
            post_handle = module.register_forward_hook(make_post_hook(name, anc))
            self._hooks.extend([pre_handle, post_handle])
    
    def _remove_hooks(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
    
    def _run_model(self, model: nn.Module, inputs: Any, run_fn: Callable | None = None) -> None:
        from collections.abc import Mapping
        with torch.no_grad():
            if run_fn is not None:
                # Use custom run function (for composite models like Qwen2.5-Omni)
                _ = run_fn(model)
            elif isinstance(inputs, Mapping) or hasattr(inputs, "keys"):
                _ = model(**dict(inputs))
            elif isinstance(inputs, torch.Tensor):
                _ = model(inputs)
            else:
                _ = model(*inputs)
    
    def profile_model(
        self,
        model: nn.Module,
        input_fn: Callable[[], Any] | None = None,
        num_warmup: int = 3,
        num_runs: int = 5,
        run_fn: Callable[[nn.Module], Any] | None = None,
    ) -> list[HotspotInfo]:
        """Profile model and return hierarchical hotspot info."""
        model.eval()
        
        # Clear data
        self._timings.clear()
        self._module_instances.clear()
        self._module_types.clear()
        self._module_shapes.clear()
        self._module_parents.clear()
        self._module_ancestor.clear()
        self._module_depths.clear()
        self._start_times.clear()
        self._child_times.clear()
        self._coarse_classes.clear()
        
        # Warmup
        if self.verbose:
            print(f"[Profiler] Warming up ({num_warmup} runs)...")
        for _ in range(num_warmup):
            inputs = input_fn() if input_fn else None
            self._run_model(model, inputs, run_fn)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Register hooks
        self._register_hooks(model)
        if self.verbose:
            print(f"[Profiler] Registered {len(self._hooks) // 2} module hooks")
            print(f"[Profiler] Profiling ({num_runs} runs)...")
        
        # Profile — accumulate _child_times across ALL runs (no per-run reset).
        # Because _child_times is now keyed by module PATH and _timings also
        # accumulates across all runs, the totals stay in sync and no * num_runs
        # approximation is needed.
        total_model_time = 0.0
        for i in range(num_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            inputs = input_fn() if input_fn else None
            self._run_model(model, inputs, run_fn)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.perf_counter()

            total_model_time += (end - start) * 1000
            if self.verbose:
                print(f"  Run {i+1}/{num_runs}: {(end-start)*1000:.2f}ms")

        self._remove_hooks()

        # Build hotspot list with self-time
        hotspots = []

        for name in self._timings:
            times = self._timings[name]
            total_time = sum(times)
            call_count = len(times)

            # child_time = total wall-clock of all DIRECT profiled children
            # accumulated across all runs (same denominator as total_time).
            child_time = self._child_times.get(name, 0.0)
            self_time = max(0, total_time - child_time)
            
            total_pct = (total_time / total_model_time * 100) if total_model_time > 0 else 0
            self_pct = (self_time / total_model_time * 100) if total_model_time > 0 else 0
            
            if total_pct < self.min_percentage:
                continue
            
            parent_type = self._module_parents.get(name, "root")
            
            hotspots.append(HotspotInfo(
                module_type=self._module_types.get(name, "Unknown"),
                module_name=name,
                caller=parent_type,
                depth=self._module_depths.get(name, 0),
                total_time_ms=total_time,
                self_time_ms=self_time,
                call_count=call_count,
                total_percentage=total_pct,
                self_percentage=self_pct,
                shape_signature=self._module_shapes.get(name, "?"),
                representative_instance=self._module_instances.get(name),
            ))
        
        # Sort by self_percentage descending
        hotspots.sort(key=lambda h: h.self_percentage, reverse=True)
        
        if self.verbose:
            print(f"[Profiler] Found {len(hotspots)} hotspot modules")
        
        # Return all hotspots, display truncation is handled by print_hierarchical
        return hotspots
    
    def print_hierarchical(
        self,
        hotspots: list[HotspotInfo],
        model: nn.Module,
        top_k: int = 15,
        max_depth: int | None = None,
    ) -> None:
        """Print hotspots as a structural tree reflecting the actual module hierarchy.

        The tree is built per-parent: children are aggregated only from
        instances that actually belong to each parent group, so N counts
        are always consistent (a child's N never exceeds its parent's N
        unless instances are shared across groups).

        Args:
            max_depth: Maximum nesting depth to display.  ``None`` (default)
                shows all levels.  ``1`` shows only direct children of each
                top-level module, ``2`` adds one more level, etc.
        """
        from collections import defaultdict

        # ------------------------------------------------------------------
        # 1. Global aggregation (kept for extraction / JSON serialisation)
        # ------------------------------------------------------------------
        type_caller_shape_groups: dict[tuple[str, str, str], list[HotspotInfo]] = defaultdict(list)
        for h in hotspots:
            key = (h.module_type, h.caller, h.shape_signature)
            type_caller_shape_groups[key].append(h)

        aggregated: list[dict] = []
        for (module_type, caller, shape_key), group in type_caller_shape_groups.items():
            total_time = sum(h.total_time_ms for h in group)
            self_time = sum(h.self_time_ms for h in group)
            total_pct = sum(h.total_percentage for h in group)
            self_pct = sum(h.self_percentage for h in group)
            total_calls = sum(h.call_count for h in group)
            avg_time = total_time / total_calls if total_calls > 0 else 0
            aggregated.append({
                "module_type": module_type,
                "caller": caller,
                "shape_key": shape_key,
                "shape": group[0].shape_signature if group else "?",
                "n_instances": len(group),
                "total_pct": total_pct,
                "self_pct": self_pct,
                "avg_time": avg_time,
                "total_calls": total_calls,
                "representative": group[0],
            })
        aggregated.sort(key=lambda x: x["total_pct"], reverse=True)

        # ------------------------------------------------------------------
        # 2. Per-parent tree (for display only)
        # ------------------------------------------------------------------
        path_to_hotspot: dict[str, HotspotInfo] = {
            h.module_name: h for h in hotspots
        }

        # Instance-level parent -> direct profiled children
        inst_children: dict[str, list[str]] = defaultdict(list)
        top_level_paths: list[str] = []
        for h in hotspots:
            anc = self._module_ancestor.get(h.module_name)
            if anc is not None and anc in path_to_hotspot:
                inst_children[anc].append(h.module_name)
            else:
                top_level_paths.append(h.module_name)

        def _agg(instances: list[HotspotInfo]) -> dict:
            total_time = sum(h.total_time_ms for h in instances)
            self_time = sum(h.self_time_ms for h in instances)
            total_calls = sum(h.call_count for h in instances)
            return {
                "module_type": instances[0].module_type,
                "shape": instances[0].shape_signature,
                "n_instances": len(instances),
                "total_pct": sum(h.total_percentage for h in instances),
                "self_pct": sum(h.self_percentage for h in instances),
                "avg_time": total_time / total_calls if total_calls else 0,
                "total_calls": total_calls,
            }

        def _build_children(parent_paths: list[str]) -> list[dict]:
            child_paths: list[str] = []
            for p in parent_paths:
                child_paths.extend(inst_children.get(p, []))
            if not child_paths:
                return []
            groups: dict[tuple[str, str], list[HotspotInfo]] = defaultdict(list)
            for path in child_paths:
                h = path_to_hotspot[path]
                groups[(h.module_type, h.shape_signature)].append(h)
            nodes: list[dict] = []
            for instances in groups.values():
                node = _agg(instances)
                node["children"] = _build_children(
                    [h.module_name for h in instances]
                )
                nodes.append(node)
            nodes.sort(key=lambda n: n["total_pct"], reverse=True)
            return nodes

        # Top-level groups
        top_groups: dict[tuple[str, str], list[HotspotInfo]] = defaultdict(list)
        for path in top_level_paths:
            h = path_to_hotspot[path]
            top_groups[(h.module_type, h.shape_signature)].append(h)

        top_nodes: list[dict] = []
        for instances in top_groups.values():
            node = _agg(instances)
            node["children"] = _build_children(
                [h.module_name for h in instances]
            )
            top_nodes.append(node)
        top_nodes.sort(key=lambda n: n["total_pct"], reverse=True)

        # ------------------------------------------------------------------
        # 3. Print
        # ------------------------------------------------------------------
        print("\n" + "=" * 160)
        print("Hotspot Module Hierarchy")
        print("=" * 160)
        print(f"{'Type':<40} {'N':>4} {'Total%':>7} {'Self%':>6} {'Avg(ms)':>10}   {'Shape'}")
        print("-" * 160)

        def print_tree(node: dict, indent: int = 0,
                       prefix_str: str = "", is_last: bool = True) -> None:
            if indent == 0:
                connector = ""
                child_prefix = ""
            else:
                connector = prefix_str + ("\u2514\u2500 " if is_last else "\u251c\u2500 ")
                child_prefix = prefix_str + ("   " if is_last else "\u2502  ")

            type_name = node["module_type"]
            shape_short = node["shape"][:50] + "..." if len(node["shape"]) > 53 else node["shape"]

            label = f"{connector}{type_name}"
            label_width = 40
            pad = max(1, label_width - len(label))

            print(
                f"{label}{' ' * pad}"
                f"{node['n_instances']:>4} "
                f"{node['total_pct']:>6.1f}% {node['self_pct']:>5.1f}% "
                f"{node['avg_time']:>9.3f}   {shape_short}"
            )

            children = node.get("children", [])
            if max_depth is not None and indent >= max_depth and children:
                hidden_pct = sum(c["total_pct"] for c in children)
                print(
                    f"{child_prefix}\u2514\u2500 "
                    f"... {len(children)} children ({hidden_pct:.1f}% total, use --depth to expand)"
                )
                return

            for i, child in enumerate(children):
                print_tree(child, indent + 1, child_prefix, i == len(children) - 1)

        printed_count = 0
        for node in top_nodes:
            if printed_count >= top_k:
                break
            print_tree(node)
            printed_count += 1

        if len(top_nodes) > top_k:
            print(f"... and {len(top_nodes) - top_k} more top-level modules (use --top-k to show more)")

        print("=" * 160)

        # Report classes filtered by the coarseness check (exact names only,
        # never patterns).  The user can add these to --exclude if needed,
        # but they are printed so the behaviour is transparent.
        if self._coarse_classes:
            names = ", ".join(sorted(self._coarse_classes))
            print(f"[Profiler] Skipped (>{self.MAX_WEIGHTED_SUBMODULES} weighted layers — too coarse to extract): {names}")

        # Store aggregated for extraction
        self._aggregated_hotspots = aggregated
    
    def save_profile_json(self, output_path: str) -> None:
        """Save full profiling data to JSON file."""
        import json
        from pathlib import Path
        
        if not hasattr(self, '_aggregated_hotspots') or not self._aggregated_hotspots:
            print("No profiling data to save. Run profile_model() first.")
            return
        
        # Build serializable data
        data = {
            "summary": {
                "total_module_types": len(self._aggregated_hotspots),
                "top_k": self.top_k,
            },
            "hotspots": []
        }
        
        for item in self._aggregated_hotspots:
            hotspot_data = {
                "module_type": item["module_type"],
                "caller": item["caller"],
                "shape": item["shape"],
                "shape_key": item["shape_key"],
                "n_instances": item["n_instances"],
                "total_calls": item["total_calls"],
                "total_percentage": round(item["total_pct"], 3),
                "self_percentage": round(item["self_pct"], 3),
                "avg_time_ms": round(item["avg_time"], 4),
                "representative_path": item["representative"].module_name,
            }
            data["hotspots"].append(hotspot_data)
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"Profile data saved to: {output_path}")
