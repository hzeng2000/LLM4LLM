#!/usr/bin/env python3
"""CLI: Patch optimized kernels into a model and benchmark.

Usage:
    python scripts/run_patch.py workspace/Qwen3-4B-Instruct-2507

Expects the workspace to contain:
  benchmark/<user_script>.py  — copied there by run_extract.py
  <ModuleType>/<variant>/optimizer_output/<run>/best_kernel.py
  <ModuleType>/<variant>/input_tensors.pt
  <ModuleType>/<variant>/meta_data.json
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
import textwrap
import time
from pathlib import Path

import torch
from torch import nn


class _TeeStream:
    """Write to both a stream and a file simultaneously."""

    def __init__(self, stream, log_file):
        self._stream = stream
        self._file = log_file

    def write(self, data):
        self._stream.write(data)
        self._file.write(data)
        self._file.flush()

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def fileno(self):
        return self._stream.fileno()

    def isatty(self):
        return self._stream.isatty()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _move_globals_to_device(g: dict, device: torch.device) -> None:
    """Move tensors stored in script globals to *device*.

    run_fn defined inside an exec'd script accesses its module-level names via
    run_fn.__globals__, which is the same dict object passed as globals to
    exec().  We therefore update that dict in-place so run_fn sees the moved
    tensors on its next call.

    Dict values (e.g. BatchFeature / BatchEncoding) are updated **in-place**
    so that the original object identity is preserved — replacing the dict
    with a new object would break the reference held by run_fn's LOAD_GLOBAL.
    """
    for key, val in list(g.items()):
        if key.startswith("__"):
            continue
        try:
            if isinstance(val, torch.Tensor):
                if val.device.type != device.type:
                    g[key] = val.to(device)
            elif isinstance(val, (dict, collections.UserDict)):
                # Modify dict in-place so BatchFeature / BatchEncoding keeps its
                # identity — run_fn.__globals__["inputs"] is the same object.
                # Note: HuggingFace BatchFeature / BatchEncoding inherit from
                # UserDict (not dict), so both types must be checked here.
                for k in list(val.keys()):
                    v = val[k]
                    if isinstance(v, torch.Tensor) and v.device.type != device.type:
                        val[k] = v.to(device)
            elif isinstance(val, (list, tuple)):
                moved = [v.to(device) if isinstance(v, torch.Tensor) and v.device.type != device.type else v
                         for v in val]
                if any(m is not o for m, o in zip(moved, val)):
                    try:
                        g[key] = type(val)(moved)
                    except Exception:
                        pass
        except Exception:
            pass  # skip non-tensor objects silently


def _load_script(script_path: Path) -> dict:
    """Execute a user inference script and return its globals.

    Caps max_new_tokens to 32 via monkey-patching so scripts that call
    model.generate(max_new_tokens=16384) finish quickly during benchmarking.
    """
    import transformers
    _orig_generate = transformers.GenerationMixin.generate
    def _capped_generate(self, *args, **kwargs):
        kwargs["max_new_tokens"] = min(kwargs.get("max_new_tokens", 32), 32)
        return _orig_generate(self, *args, **kwargs)
    transformers.GenerationMixin.generate = _capped_generate
    g = {"__name__": "__main__"}
    try:
        exec(compile(script_path.read_text(), script_path, "exec"), g)
    finally:
        transformers.GenerationMixin.generate = _orig_generate
    return g


def _find_model_and_run_fn(g: dict):
    """Extract model (nn.Module) and run_fn from script globals.

    If no explicit run_fn is defined, constructs one from model_inputs/inputs/input_ids.
    """
    model = next((v for v in g.values() if isinstance(v, nn.Module)), None)
    run_fn = g.get("run_fn")
    if run_fn is None and model is not None:
        if g.get("model_inputs") is not None:
            def run_fn(m, _g=g):
                current = _g.get("model_inputs")
                m.generate(**current, max_new_tokens=32)
            print("  (no run_fn found — using model_inputs with max_new_tokens=32)")
        elif g.get("inputs") is not None:
            def run_fn(m, _g=g):
                current = _g.get("inputs")
                if isinstance(current, (dict, collections.UserDict)):
                    m.generate(**current, max_new_tokens=32)
                else:
                    m.generate(current, max_new_tokens=32)
            print("  (no run_fn found — using inputs with max_new_tokens=32)")
        elif g.get("input_ids") is not None:
            def run_fn(m, _g=g):
                current = _g.get("input_ids")
                if isinstance(current, (dict, collections.UserDict)):
                    m.generate(**current, max_new_tokens=32)
                else:
                    m.generate(current, max_new_tokens=32)
            print("  (no run_fn found — using input_ids with max_new_tokens=32)")
    return model, run_fn


def _load_extract_config(workspace_dir: Path) -> dict[str, object]:
    """Load extraction-time configuration, if available."""

    config_path = workspace_dir / "extract_config.json"
    if not config_path.exists():
        return {}
    try:
        return json.loads(config_path.read_text())
    except Exception:
        return {}


def _resolve_user_script(workspace_dir: Path) -> Path | None:
    """Choose the copied extraction script instead of benchmark helper scripts."""

    benchmark_dir = workspace_dir / "benchmark"
    if not benchmark_dir.exists():
        return None

    cfg = _load_extract_config(workspace_dir)
    configured = cfg.get("script") if isinstance(cfg, dict) else None
    if isinstance(configured, str) and configured.strip():
        configured_name = Path(configured).name
        candidate = benchmark_dir / configured_name
        if candidate.exists():
            return candidate

    def _is_helper_script(path: Path) -> bool:
        lowered = path.name.lower()
        return (
            lowered == "benchmark.py"
            or lowered.startswith("bench_")
            or lowered.startswith("manual_")
            or lowered.startswith("run_")
            or lowered.endswith("_summary.py")
            or lowered.endswith("_correctness.py")
            or lowered.endswith("_breakdown.py")
        )

    scripts = sorted(p for p in benchmark_dir.glob("*.py") if not _is_helper_script(p))
    if scripts:
        return scripts[0]

    fallback = sorted(p for p in benchmark_dir.glob("*.py") if p.name != "benchmark.py")
    return fallback[0] if fallback else None


def _load_extracted_module(variant_dir: Path) -> nn.Module | None:
    """Load the extracted module class and instantiate from saved state."""
    extract_path = variant_dir / "extract_source.py"
    state_path = variant_dir / "module_state.pt"
    if not extract_path.exists() or not state_path.exists():
        return None
    unique = f"_llm4llm_extracted_{variant_dir.parent.name}_{variant_dir.name}"
    spec = importlib.util.spec_from_file_location(unique, extract_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique] = mod
    spec.loader.exec_module(mod)
    # Find Extracted* class
    cls = next(
        (v for k, v in vars(mod).items()
         if isinstance(v, type) and issubclass(v, nn.Module) and k.startswith("Extracted")),
        None,
    )
    if cls is None:
        return None
    instance = cls()
    state = torch.load(state_path, weights_only=False, map_location="cpu")
    instance.load_state_dict(state, strict=False)
    # Cast to the dtype of the saved weights (e.g. bfloat16)
    dtypes = {t.dtype for t in state.values() if isinstance(t, torch.Tensor)}
    if len(dtypes) == 1:
        instance = instance.to(dtype=next(iter(dtypes)))
    return instance.eval()


def _benchmark_module(module: nn.Module, inputs: list, warmup: int = 20, runs: int = 200) -> float:
    """Return avg latency in ms (CUDA-event timing). Always runs on CUDA."""
    device = torch.device("cuda")
    module = module.to(device)
    inputs_gpu = [t.to(device) for t in inputs]
    module.eval()
    with torch.no_grad():
        for _ in range(warmup):
            module(*inputs_gpu)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(runs):
            module(*inputs_gpu)
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / runs


def _benchmark_model(model: nn.Module, run_fn=None, warmup: int = 20, runs: int = 50) -> float:
    """Benchmark full model using run_fn. Returns avg ms (CUDA-event timing).

    Uses CUDA events instead of wall clock to eliminate Python/GIL jitter.
    Each run is timed individually so outliers can be trimmed.
    """
    model.eval()

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
               for _ in range(runs)]

    with torch.inference_mode():
        for _ in range(warmup):
            run_fn(model)
        torch.cuda.synchronize()

        for start, end in events:
            start.record()
            run_fn(model)
            end.record()
        torch.cuda.synchronize()

    latencies = sorted(s.elapsed_time(e) for s, e in events)
    trim = max(1, runs // 10)
    core = latencies[trim:-trim]
    if not core:
        core = latencies
    return sum(core) / len(core)


def _prepare_model_and_inputs_for_benchmark(model: nn.Module, script_globals: dict, device: torch.device | None = None) -> tuple[nn.Module, torch.device]:
    """Move a script-loaded model and its captured inputs to the target device."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")
    if model_device != device:
        print(f"  Moving model from {model_device} → {device} ...")
        model = model.to(device)
    _move_globals_to_device(script_globals, device)
    model.eval()
    return model, device


def _build_fresh_context(user_script: Path, device: torch.device | None = None):
    """Rebuild a fresh model and move it and its inputs to the target device."""
    fresh_globals = _load_script(user_script)
    fresh_model, fresh_run_fn = _find_model_and_run_fn(fresh_globals)
    if fresh_model is None or fresh_run_fn is None:
        raise RuntimeError('model or run_fn not found in script')
    fresh_model, device = _prepare_model_and_inputs_for_benchmark(fresh_model, fresh_globals, device=device)
    return fresh_model, fresh_run_fn, fresh_globals, device


# ---------------------------------------------------------------------------
# Benchmark file generator
# ---------------------------------------------------------------------------

_BENCHMARK_TEMPLATE = '''\
#!/usr/bin/env python3
"""LLM4LLM Patch Benchmark — {model_name}

Generated by run_patch.py.
Run:  python {benchmark_file}
"""

from __future__ import annotations

import argparse
import copy
import gc
import importlib.util, inspect, json, sys, time
from pathlib import Path
import torch
import torch.nn as nn

class _TeeStream:
    """Write to both a stream and a file simultaneously."""

    def __init__(self, stream, log_file):
        self._stream = stream
        self._file = log_file

    def write(self, data):
        self._stream.write(data)
        self._file.write(data)
        self._file.flush()

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def fileno(self):
        return self._stream.fileno()

    def isatty(self):
        return self._stream.isatty()

WORKSPACE_DIR = Path(__file__).parent.parent.resolve()
USER_SCRIPT   = Path(__file__).parent / "{user_script_name}"
PROJECT_ROOT  = WORKSPACE_DIR.parent.parent  # adjust if needed
sys.path.insert(0, str(PROJECT_ROOT))
from llm4llm.patcher.hotswap import ModelPatcher

# KERNELS: module_type -> optimizer result metadata
KERNELS = {kernels_repr}

MODEL_BENCHMARK_RUNS   = 50
MODEL_BENCHMARK_WARMUP = 20


# ---------------------------------------------------------------------------

def load_model_new_cls(kernel_path: str):
    p = Path(kernel_path)
    # Use variant index + run name as key for uniqueness
    v_idx = p.parent.parent.parent.name 
    r_name = p.parent.name
    key = "_bm_kernel_" + v_idx + "_" + r_name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key].ModelNew


def make_model_new(ModelNew, original: nn.Module) -> nn.Module | None:
    """Instantiate ModelNew and copy weights. Returns None if shapes incompatible."""
    try:
        new_mod = ModelNew()
    except TypeError:
        sig = inspect.signature(ModelNew.__init__)
        kwargs = {{k: getattr(original, k) for k in sig.parameters if k != "self" and hasattr(original, k)}}
        new_mod = ModelNew(**kwargs)

    # Robust, name-agnostic shape check based on parameter order
    orig_params = list(original.parameters())
    new_params  = list(new_mod.parameters())
    if len(orig_params) != len(new_params):
        return None
    for p_orig, p_new in zip(orig_params, new_params):
        if p_orig.shape != p_new.shape:
            return None
        # Copy data directly (agnostic to parameter names)
        p_new.data.copy_(p_orig.data)

    # Copy buffers (especially for BatchNorm running stats)
    orig_buffers = list(original.buffers())
    new_buffers  = list(new_mod.buffers())
    if len(orig_buffers) == len(new_buffers):
        for b_orig, b_new in zip(orig_buffers, new_buffers):
            if b_orig.shape == b_new.shape:
                b_new.copy_(b_orig)

    try:
        device = next(original.parameters()).device
        dtype  = next(original.parameters()).dtype
    except StopIteration:
        return None  # no parameters
        
    if device.type == "cpu":
        return None  # Triton kernels require CUDA

    new_mod = new_mod.to(device=device) if dtype is None else new_mod.to(device=device, dtype=dtype)
    
    # Only wrap forward when a device guard or dtype cast is actually needed.
    from types import MethodType
    _device_idx = device.index if device.type == "cuda" else None
    _target_dtype = dtype

    needs_device_guard = (
        _device_idx is not None
        and _device_idx != torch.cuda.current_device()
    )
    needs_dtype_cast = False
    if _target_dtype is not None:
        try:
            needs_dtype_cast = next(new_mod.parameters()).dtype != _target_dtype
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
    return new_mod.eval()


def set_submodule(model: nn.Module, name: str, new_mod: nn.Module):
    parts = name.split(".")
    parent = model
    for part in parts[:-1]: parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


def _time_module(module, inputs, warmup=50, runs=100):
    """Return avg latency in ms (CUDA-event timing, warm-cache)."""
    module.eval()
    with torch.no_grad():
        for _ in range(warmup): module(*inputs)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end   = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(runs): module(*inputs)
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / runs


def verify_and_check_speedup(original: nn.Module, new_mod: nn.Module,
                              input_path: str, variant_label="?",
                              min_speedup: float = 1.0) -> bool:
    """Correctness check + in-context speedup check using saved inputs.

    Returns True only if:
    1. Outputs match within 5% relative error, AND
    2. in-context speedup >= min_speedup.

    This catches dtype-conversion overhead and other in-context slowdowns
    that isolated KernelBench benchmarks can miss.
    """
    try:
        raw = torch.load(input_path, map_location="cpu", weights_only=False)
        try:
            device = next(original.parameters()).device
        except StopIteration:
            return True
        def _to_device(x):
            if isinstance(x, torch.Tensor):
                return x.to(device)
            elif isinstance(x, (list, tuple)):
                return type(x)(_to_device(i) for i in x)
            elif isinstance(x, dict):
                return {k: _to_device(v) for k, v in x.items()}
            return x
        raw = _to_device(raw)
        if (isinstance(raw, (list, tuple)) and len(raw) > 0
                and isinstance(raw[0], (list, tuple)) and len(raw[0]) == 2
                and isinstance(raw[0][1], dict)):
            args, kwargs = raw[0]
            inputs = list(args)
        else:
            inputs = list(raw) if isinstance(raw, (list, tuple)) else [raw]

        # Reset any recurrent/stateful attributes before comparison
        def _reset_state(m):
            for attr in ('recurrent_states', 'hidden_state', 'cache'):
                if hasattr(m, attr):
                    setattr(m, attr, None)
        _reset_state(original)
        _reset_state(new_mod)

        # Warm up new_mod to let Triton autotune settle.
        with torch.no_grad():
            for _ in range(3):
                _reset_state(new_mod)
                new_mod(*inputs)
        torch.cuda.synchronize()

        # Correctness check — both start from the same blank state
        _reset_state(original)
        _reset_state(new_mod)
        with torch.no_grad():
            ref = original(*inputs)
            _reset_state(original)
            _reset_state(new_mod)
            out = new_mod(*inputs)
        ref_t = ref[0] if isinstance(ref, (list, tuple)) else ref
        out_t = out[0] if isinstance(out, (list, tuple)) else out
        if isinstance(ref_t, torch.Tensor) and isinstance(out_t, torch.Tensor):
            if ref_t.shape != out_t.shape:
                print(f"      variant {{variant_label}}: output shape mismatch "
                      f"{{ref_t.shape}} vs {{out_t.shape}}")
                return False
            max_diff = (ref_t.float() - out_t.float()).abs().max().item()
            rel_err  = max_diff / (ref_t.float().abs().max().item() + 1e-6)
            if rel_err > 0.05:
                print(f"      variant {{variant_label}}: correctness failed "
                      f"(rel_err={{rel_err:.3f}})")
                return False

        # In-context speedup check
        orig_ms = _time_module(original, inputs)
        new_ms  = _time_module(new_mod,  inputs)
        ctx_speedup = orig_ms / new_ms if new_ms > 0 else 0.0
        if ctx_speedup < min_speedup:
            print(f"      variant {{variant_label}}: in-context speedup "
                  f"{{ctx_speedup:.2f}}x < {{min_speedup:.2f}} — rejecting")
            return False
        print(f"      variant {{variant_label}}: in-context speedup {{ctx_speedup:.2f}}x ✓")
        return True
    except Exception as e:
        print(f"      variant {{variant_label}}: check error: {{e}}")
        return False


def find_by_type(model: nn.Module, type_name: str):
    return [(n, m) for n, m in model.named_modules() if type(m).__name__ == type_name]


def _move_globals_to_device(g: dict, device) -> None:
    """Move tensors in exec'd script globals to *device* in-place."""
    import collections
    for key, val in list(g.items()):
        if key.startswith("__"):
            continue
        try:
            if isinstance(val, torch.Tensor):
                if val.device.type != device.type:
                    g[key] = val.to(device)
            elif isinstance(val, (dict, collections.UserDict)):
                # BatchFeature / BatchEncoding inherit from UserDict, not dict.
                # Modify in-place so run_fn.__globals__["inputs"] stays valid.
                for k in list(val.keys()):
                    v = val[k]
                    if isinstance(v, torch.Tensor) and v.device.type != device.type:
                        val[k] = v.to(device)
        except Exception:
            pass


def load_model_and_run_fn():
    import transformers
    # Keep the cap active permanently: run_fn captures m.generate via class-level
    # method lookup, so restoring _orig_generate in a finally block would undo the
    # cap before run_fn is ever called during benchmarking.
    _orig_generate = transformers.GenerationMixin.generate
    def _capped_generate(self, *args, **kwargs):
        kwargs["max_new_tokens"] = min(kwargs.get("max_new_tokens", 32), 32)
        return _orig_generate(self, *args, **kwargs)
    transformers.GenerationMixin.generate = _capped_generate
    g = {{"__name__": "__main__"}}
    exec(compile(USER_SCRIPT.read_text(), USER_SCRIPT, "exec"), g)
    model  = next((v for v in g.values() if isinstance(v, nn.Module)), None)
    run_fn = g.get("run_fn")
    if run_fn is None and model is not None:
        _inputs = g.get("model_inputs") or g.get("inputs")
        if _inputs is not None:
            def run_fn(m):
                m.generate(**_inputs, max_new_tokens=32)
            print("  (no run_fn found — using model_inputs with max_new_tokens=32)")
        else:
            _input_ids = g.get("input_ids")
            if _input_ids is not None:
                def run_fn(m, _ids=_input_ids):
                    m.generate(_ids, max_new_tokens=32)
                print("  (no run_fn found — using input_ids with max_new_tokens=32)")
    return model, run_fn, g


def benchmark_model(model, run_fn, warmup=20, runs=50) -> float:
    """CUDA-event timing — no Python/GIL jitter. Trims top+bottom 10%."""
    model.eval()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
               for _ in range(runs)]
    with torch.inference_mode():
        for _ in range(warmup):
            run_fn(model)
        torch.cuda.synchronize()
        for start, end in events:
            start.record()
            run_fn(model)
            end.record()
        torch.cuda.synchronize()
    latencies = sorted(s.elapsed_time(e) for s, e in events)
    trim = max(1, runs // 10)
    core = latencies[trim:-trim]
    if not core:
        core = latencies
    return sum(core) / len(core)


# ---------------------------------------------------------------------------
# Section 1 — optimizer results (from result.json, no re-run needed)
# ---------------------------------------------------------------------------

def show_optimizer_results():
    print("\\n=== Per-Module Optimization Results ===")
    header = f"{{\'Module\':<22}} {{\'%Model\':>7}} {{\'Baseline ms\':>12}} {{\'Opt ms\':>9}} {{\'Speedup\':>9}} {{\'Impact\':>8}}"
    divider = "-" * 75
    print(header)
    print(divider)
    results = {{}}
    table_lines = [header, divider]
    for mtype, variants in KERNELS.items():
        # Best variant by importance-weighted speedup
        best = max(variants, key=lambda x: x.get("percentage", 0.0) * x["speedup_opt"])
        orig_ms = best["baseline_ms"]
        opt_ms  = best["kernel_ms"]
        speedup = best["speedup_opt"]
        pct     = best.get("percentage", 0.0)
        impact  = pct * (1.0 - 1.0 / speedup) if speedup > 0 else 0.0  # Amdahl savings
        results[mtype] = {{"baseline_ms": orig_ms, "kernel_ms": opt_ms, "speedup": speedup,
                           "percentage": pct, "amdahl_savings_pct": impact}}
        row_line = f"{{mtype:<22}} {{pct:>7.2f}}% {{orig_ms:>12.4f}} {{opt_ms:>9.4f}} {{speedup:>9.3f}}x {{impact:>7.2f}}%"
        table_lines.append(row_line)
        print(row_line)
    return results, table_lines


# ---------------------------------------------------------------------------
# Section 2 — full-model benchmarks with individual and combined patches
# ---------------------------------------------------------------------------

def run_model_benchmarks(
    min_speedup: float = 1.0,
    compile: bool = False,
    compile_mode: str = "max-autotune-no-cudagraphs",
):
    if not USER_SCRIPT.exists():
        print("\\nUser script not found, skipping full-model benchmark.")
        return {{}}, {{}}

    print("\\n=== Full-Model Benchmarks ===")
    print("Loading model from user script...")
    model, run_fn, _g = load_model_and_run_fn()
    if model is None or run_fn is None:
        print("  model or run_fn not found in script — skipping.")
        return {{}}, {{}}

    # Ensure model and input tensors are on CUDA (user scripts often load to CPU).
    if torch.cuda.is_available():
        _target = torch.device("cuda:0")
        try:
            _model_dev = next(model.parameters()).device
        except StopIteration:
            _model_dev = torch.device("cpu")
        if _model_dev.type != "cuda":
            print(f"  Moving model from {{_model_dev}} → {{_target}} ...")
            model = model.to(_target)
            _move_globals_to_device(_g, _target)

    model.eval()
    results = {{}}
    summary_sections = {{}}

    print("  Benchmarking eager baseline...")
    raw_eager_ms = benchmark_model(model, run_fn, MODEL_BENCHMARK_WARMUP, MODEL_BENCHMARK_RUNS)
    results["raw_eager"] = raw_eager_ms
    print(f"  Eager: {{raw_eager_ms:.2f}} ms")

    if compile:
        # --compile mode: Eager | torch.compile | Patched+compile
        print(f"\\n--- Compile Integration Benchmark (mode={{compile_mode}}) ---")

        # 1. Vanilla torch.compile
        print("  Benchmarking vanilla torch.compile ...")
        compiled_model = torch.compile(copy.deepcopy(model), mode=compile_mode)
        compile_ms = benchmark_model(compiled_model, run_fn, MODEL_BENCHMARK_WARMUP, MODEL_BENCHMARK_RUNS)
        compile_sp_raw = raw_eager_ms / compile_ms
        print(f"  torch.compile: {{compile_ms:.2f}} ms  ({{compile_sp_raw:.3f}}x vs eager)")
        del compiled_model
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Patch with triton_op + compile
        print("  Patching with triton_op wrappers ...")
        patched_model = copy.deepcopy(model)
        _patcher = ModelPatcher(WORKSPACE_DIR)
        n_patched = _patcher.patch_for_compile(patched_model, None, compile_mode)
        for _mtype, _count in n_patched.items():
            print(f"    {{_mtype}}: {{_count}} instance(s) replaced")

        print("  Benchmarking patched+compile ...")
        patched_compiled = torch.compile(patched_model, mode=compile_mode)
        patched_ms = benchmark_model(patched_compiled, run_fn, MODEL_BENCHMARK_WARMUP, MODEL_BENCHMARK_RUNS)
        patched_sp_raw = raw_eager_ms / patched_ms
        vs_compile = compile_ms / patched_ms

        # Summary table
        print(f"\\n{{'Variant':<25}} {{'ms':>10}} {{'vs Eager':>10}} {{'vs Compile':>12}}")
        print("-" * 64)
        print(f"  {{'Eager':<23}} {{raw_eager_ms:>10.2f}} {{'1.000x':>10}} {{'-':>12}}")
        print(f"  {{'torch.compile':<23}} {{compile_ms:>10.2f}} {{compile_sp_raw:>9.3f}}x {{'1.000x':>12}}")
        print(f"  {{'Patched+compile':<23}} {{patched_ms:>10.2f}} {{patched_sp_raw:>9.3f}}x {{vs_compile:>11.3f}}x")

        results["compile"] = {{
            "compile_ms": compile_ms,
            "patched_ms": patched_ms,
            "speedup_vs_eager": patched_sp_raw,
            "vs_compile": vs_compile,
        }}
        summary_sections["compile"] = [
            f"  Eager:                {{raw_eager_ms:.2f}} ms",
            f"  torch.compile:        {{compile_ms:.2f}} ms  ({{compile_sp_raw:.3f}}x vs eager)",
            f"  Patched+compile:      {{patched_ms:.2f}} ms  ({{patched_sp_raw:.3f}}x vs eager, {{vs_compile:.3f}}x vs compile)",
        ]
        del patched_compiled, patched_model
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        return results, summary_sections

    # Individual patches
    for mtype, variants in KERNELS.items():
        print(f"  Patching only {{mtype}}...")
        targets  = find_by_type(model, mtype)
        replaced = []
        
        # Sort by percentage × speedup (importance-weighted impact)
        sorted_variants = sorted(variants,
            key=lambda x: x.get("percentage", 0.0) * x["speedup_opt"], reverse=True)

        for name, orig in targets:
            best_new_mod = None
            for info in sorted_variants:
                try:
                    ModelNew = load_model_new_cls(info["kernel_path"])
                    new_mod = make_model_new(ModelNew, orig)
                    if new_mod is None:
                        continue
                    if not verify_and_check_speedup(orig, new_mod, info["input_path"],
                                                    info.get("variant_idx", "?"),
                                                    min_speedup=min_speedup):
                        continue
                    best_new_mod = new_mod
                    break  # Matches!
                except Exception:
                    continue
                    
            if best_new_mod is not None:
                device = next(orig.parameters()).device
                orig.to("cpu")
                set_submodule(model, name, best_new_mod)
                replaced.append((name, orig, device))
                print(f"    Patched {{name}}")
            else:
                print(f"    Skip {{name}}: no compatible variant found")

        if not replaced:
            print(f"    No compatible GPU instances found for {{mtype}}")
            continue

        ms      = benchmark_model(model, run_fn, MODEL_BENCHMARK_WARMUP, MODEL_BENCHMARK_RUNS)
        speedup_raw = raw_eager_ms / ms
        results[f"only_{{mtype}}"] = {{
            "ms": ms,
            "speedup_vs_eager": speedup_raw,
        }}
        print(f"    {{mtype}}: {{ms:.2f}} ms  ({{speedup_raw:.3f}}x vs eager)")

        for name, orig, device in replaced:
            orig.to(device)
            set_submodule(model, name, orig)

    # All patches together
    print("  Patching all modules...")
    all_replaced = 0
    for mtype, variants in KERNELS.items():
        targets = find_by_type(model, mtype)
        sorted_variants = sorted(variants, key=lambda x: x["speedup_opt"], reverse=True)
        
        for name, orig in targets:
            best_new_mod = None
            for info in sorted_variants:
                try:
                    ModelNew = load_model_new_cls(info["kernel_path"])
                    new_mod = make_model_new(ModelNew, orig)
                    if new_mod is None:
                        continue
                    if not verify_and_check_speedup(orig, new_mod, info["input_path"],
                                                    info.get("variant_idx", "?"),
                                                    min_speedup=min_speedup):
                        continue
                    best_new_mod = new_mod
                    break
                except Exception:
                    continue
                    
            if best_new_mod is not None:
                set_submodule(model, name, best_new_mod)
                all_replaced += 1
                print(f"    Patched {{name}}")
    print(f"    Total: {{all_replaced}} instance(s) replaced")

    all_ms      = benchmark_model(model, run_fn, MODEL_BENCHMARK_WARMUP, MODEL_BENCHMARK_RUNS)
    all_speedup_raw = raw_eager_ms / all_ms
    results["all_patches"] = {{
        "ms": all_ms,
        "speedup_vs_eager": all_speedup_raw,
    }}
    print(f"  All patches: {{all_ms:.2f}} ms  ({{all_speedup_raw:.3f}}x vs eager)")
    summary_sections["full_model"] = [
        f"  Eager: {{raw_eager_ms:.2f}} ms",
        f"  All patches: {{all_ms:.2f}} ms  ({{all_speedup_raw:.3f}}x vs eager)",
    ]

    return results, summary_sections


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="LLM4LLM Patch Benchmark — {model_name}")
    parser.add_argument(
        "--min-speedup", type=float, default=1.0,
        help="Minimum in-context speedup ratio required to accept a kernel variant (default: 1.0).",
    )
    parser.add_argument(
        "--compile", action="store_true",
        help="Use triton_op wrappers + torch.compile. Benchmarks: Eager | torch.compile | Patched+compile.",
    )
    parser.add_argument(
        "--compile-mode", type=str, default="max-autotune-no-cudagraphs",
        help="torch.compile mode when --compile is used (default: max-autotune-no-cudagraphs).",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Save all output to this file (in addition to console). "
            "If omitted, uses benchmark/benchmark_results.log."
        ),
    )
    args = parser.parse_args()

    log_dir = WORKSPACE_DIR / "benchmark"
    log_dir.mkdir(exist_ok=True)
    log_path = Path(args.log_file) if args.log_file else (log_dir / "benchmark_results.log")
    _log_fh = open(log_path, "w")
    sys.stdout = _TeeStream(sys.__stdout__, _log_fh)
    sys.stderr = _TeeStream(sys.__stderr__, _log_fh)
    print(f"Logging to: {{log_path}}")

    print("=" * 72)
    print(f"LLM4LLM Benchmark — {model_name}")
    print("=" * 72)
    opt_results, opt_table_lines = show_optimizer_results()
    model_results, summary_sections = run_model_benchmarks(
        min_speedup=args.min_speedup,
        compile=args.compile,
        compile_mode=args.compile_mode,
    )

    out = WORKSPACE_DIR / "benchmark" / "benchmark_results.json"
    out.write_text(json.dumps({{"optimizer_results": opt_results, "model_benchmarks": model_results}}, indent=2))
    print(f"\\nResults saved to: {{out}}")

    print("\\n=== Final Tables ===")
    print("\\n--- Per-Module Optimization Results ---")
    for line in opt_table_lines:
        print(line)

    full_model_lines = summary_sections.get("full_model")
    if full_model_lines:
        print("\\n--- Full-Model Summary ---")
        for line in full_model_lines:
            print(line)

    compile_lines = summary_sections.get("compile")
    if compile_lines:
        print("\\n--- Compile Integration Results ---")
        for line in compile_lines:
            print(line)

if __name__ == "__main__":
    main()
'''


def _generate_benchmark_file(
    workspace_dir: Path,
    user_script_name: str,
    kernels: dict,
    model_name: str,
) -> Path:
    """Generate benchmark/benchmark.py with kernel info embedded."""
    benchmark_dir = workspace_dir / "benchmark"
    benchmark_dir.mkdir(exist_ok=True)
    out_path = benchmark_dir / "benchmark.py"

    kernels_repr_lines = ["{\n"]
    for mtype, variant_list in kernels.items():
        type_variants = []
        for info in variant_list:
            result_path = info.kernel_path.parent / "result.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
            else:
                result = {}
            
            type_variants.append({
                "variant_idx": info.variant_idx,
                "kernel_path": str(info.kernel_path),
                "input_path": str(info.input_path),
                "speedup_opt": info.speedup,
                "baseline_ms": result.get("baseline_time_ms", 0.0),
                "kernel_ms": result.get("kernel_time_ms", 0.0),
                "backend": info.backend,
                "run_name": info.run_name,
                # group_total_pct = sum across ALL instances of this module type (e.g. 18 RGLRU layers).
                # percentage = single-instance self_pct. Use group_total_pct for Amdahl estimates.
                "percentage": info.group_total_pct or info.percentage,
                "input_shapes": info.input_shapes,
            })
        kernels_repr_lines.append(f"    {mtype!r}: {json.dumps(type_variants, indent=8)},\n")
    kernels_repr_lines.append("}")
    kernels_repr = "".join(kernels_repr_lines)

    content = (
        _BENCHMARK_TEMPLATE
        .replace("{model_name}", model_name)
        .replace("{user_script_name}", user_script_name)
        .replace("{kernels_repr}", kernels_repr)
        .replace("{benchmark_file}", str(out_path))
        .replace("{{", "{")
        .replace("}}", "}")
    )
    out_path.write_text(content)
    return out_path


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Patch optimized kernels into a model and benchmark.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "workspace_dir",
        type=str,
        help="Path to the model workspace (e.g. workspace/Qwen3-4B-Instruct-2507)",
    )
    parser.add_argument(
        "--model-benchmark-runs",
        type=int,
        default=20,
        help="Full-model benchmark iterations (default: 20)",
    )
    parser.add_argument(
        "--no-model-benchmark",
        action="store_true",
        help="Skip full-model benchmark (faster)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help=(
            "Use triton_op wrappers + torch.compile for patching. "
            "Benchmarks: Eager | torch.compile | Patched+compile."
        ),
    )
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="max-autotune-no-cudagraphs",
        help="torch.compile mode when --compile is used (default: max-autotune-no-cudagraphs)",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Save all output to this file (in addition to console). "
            "If omitted, uses workspace/benchmark/benchmark_results.log."
        ),
    )
    args = parser.parse_args()

    from llm4llm.patcher.hotswap import ModelPatcher, _set_submodule

    workspace_dir = Path(args.workspace_dir).resolve()
    if not workspace_dir.exists():
        print(f"Error: workspace not found: {workspace_dir}")
        sys.exit(1)

    # Set up logging tee — all print output goes to both console and file.
    log_dir = workspace_dir / "benchmark"
    log_dir.mkdir(exist_ok=True)
    log_path = Path(args.log_file) if args.log_file else (log_dir / "benchmark_results.log")
    _log_fh = open(log_path, "w")
    sys.stdout = _TeeStream(sys.__stdout__, _log_fh)
    sys.stderr = _TeeStream(sys.__stderr__, _log_fh)
    print(f"Logging to: {log_path}")

    model_name = workspace_dir.name
    print(f"LLM4LLM Patcher — {model_name}")
    print("=" * 60)

    # --- Find user script ---
    benchmark_dir = workspace_dir / "benchmark"
    user_script = _resolve_user_script(workspace_dir)
    if user_script is None:
        print(f"Error: no user script found in {benchmark_dir}")
        print("  Run run_extract.py first — it copies the user script there.")
        sys.exit(1)
    print(f"User script: {user_script}")

    # --- Discover kernels ---
    patcher = ModelPatcher(workspace_dir)
    kernels = patcher.discover_kernels()

    if not kernels:
        print("No optimized kernels found (need speedup > 1.0 in result.json).")
        sys.exit(0)

    print(f"\nDiscovered {len(kernels)} optimized module type(s):")
    for mtype, variants in kernels.items():
        top_speedup = max(variants, key=lambda x: x.speedup)
        pct_fn = lambda x: (x.group_total_pct or x.percentage)
        top_impact  = max(variants, key=lambda x: pct_fn(x) * x.speedup)
        impact = pct_fn(top_impact) * (1.0 - 1.0 / top_impact.speedup) if top_impact.speedup > 0 else 0.0
        print(f"  {mtype:<25} variants={len(variants)}  "
              f"best_speedup={top_speedup.speedup:.2f}x (v{top_speedup.variant_idx})  "
              f"top_impact={top_impact.speedup:.2f}x@{pct_fn(top_impact):.1f}% (v{top_impact.variant_idx})  "
              f"amdahl_savings≈{impact:.2f}%")

    # --- Per-module benchmarks (using saved inputs, no full model needed) ---
    print("\n--- Per-Module Optimization Results ---")
    print(f"{'Module':<22} {'Var':>3} {'%Model':>7} {'Baseline ms':>12} {'Opt ms':>9} {'Speedup':>9} {'Impact':>8}")
    print("-" * 80)

    for mtype, variants in kernels.items():
        sorted_v = sorted(variants, key=lambda x: x.speedup, reverse=True)
        for info in sorted_v:
            result_path = info.kernel_path.parent / "result.json"
            try:
                result = json.loads(result_path.read_text())
                orig_ms = result["baseline_time_ms"]
                opt_ms  = result["kernel_time_ms"]
                speedup = result["speedup"]
                pct     = info.group_total_pct or info.percentage
                impact  = pct * (1.0 - 1.0 / speedup) if speedup > 0 else 0.0
                print(f"  {mtype:<22} {info.variant_idx:>3} {pct:>7.2f}% {orig_ms:>12.4f} {opt_ms:>9.4f} "
                      f"{speedup:>9.3f}x {impact:>7.2f}%")
            except Exception as e:
                print(f"  {mtype} v{info.variant_idx}: could not read result.json ({e})")

    # No re-benchmarking — the optimizer already recorded these timings.

    # --- Full-model benchmarks ---
    if not args.no_model_benchmark:
        print("\n--- Full-Model Benchmarks ---")
        print(f"Loading model from {user_script.name} ...")
        try:
            script_globals = _load_script(user_script)
        except Exception as e:
            print(f"  Could not load user script: {e}")
            print("  Skipping full-model benchmark.")
            script_globals = {}

        model, run_fn = _find_model_and_run_fn(script_globals)  # noqa: defined above

        if model is None or run_fn is None:
            print("  model or run_fn not found in script — skipping full-model benchmark.")
        else:
            target_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            model, target_device = _prepare_model_and_inputs_for_benchmark(
                model, script_globals, device=target_device
            )
            print("  Benchmarking eager baseline ...")
            raw_eager_ms = _benchmark_model(model, run_fn, runs=args.model_benchmark_runs)
            results = {"raw_eager": raw_eager_ms}
            print(f"    Eager: {raw_eager_ms:.2f} ms")

            if args.compile:
                # --compile mode: Eager | torch.compile | Patched+compile
                import copy
                import gc

                print(f"\n--- Compile Integration Benchmark (mode={args.compile_mode}) ---")

                # 1. Vanilla torch.compile
                print("  Benchmarking vanilla torch.compile ...")
                compiled_model = torch.compile(
                    copy.deepcopy(model), mode=args.compile_mode
                )
                compile_ms = _benchmark_model(
                    compiled_model, run_fn, runs=args.model_benchmark_runs
                )
                compile_sp_raw = raw_eager_ms / compile_ms
                print(
                    f"    torch.compile: {compile_ms:.2f} ms  "
                    f"({compile_sp_raw:.3f}x vs eager)"
                )
                del compiled_model
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()

                # 2. Patch with triton_op + compile
                print("  Patching with triton_op wrappers ...")
                patched_model = copy.deepcopy(model)
                patched_patcher = ModelPatcher(workspace_dir)
                n_patched = patched_patcher.patch_for_compile(
                    patched_model, kernels, args.compile_mode
                )
                for mtype, count in n_patched.items():
                    print(f"    {mtype}: {count} instance(s) replaced")

                print("  Benchmarking patched+compile ...")
                patched_compiled = torch.compile(
                    patched_model, mode=args.compile_mode
                )
                patched_ms = _benchmark_model(
                    patched_compiled, run_fn, runs=args.model_benchmark_runs
                )
                patched_sp_raw = raw_eager_ms / patched_ms
                vs_compile = compile_ms / patched_ms
                print(f"    Patched+compile: {patched_ms:.2f} ms  "
                      f"({patched_sp_raw:.3f}x vs eager, {vs_compile:.3f}x vs compile)")

                # Summary table
                print(f"\n{'Variant':<25} {'ms':>10} {'vs Eager':>10} {'vs Compile':>12}")
                print("-" * 64)
                print(f"  {'Eager':<23} {raw_eager_ms:>10.2f} {'1.000x':>10} {'-':>12}")
                print(f"  {'torch.compile':<23} {compile_ms:>10.2f} {compile_sp_raw:>9.3f}x {'1.000x':>12}")
                print(f"  {'Patched+compile':<23} {patched_ms:>10.2f} {patched_sp_raw:>9.3f}x {vs_compile:>11.3f}x")

                results["compile"] = {
                    "compile_ms": compile_ms,
                    "patched_ms": patched_ms,
                    "speedup_vs_eager": patched_sp_raw,
                    "vs_compile": vs_compile,
                }
                del patched_compiled, patched_model
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()

            else:
                # Standard eager patching flow
                individual: dict[str, dict] = {}
                selector = ModelPatcher(workspace_dir, retain_originals=False)
                for mtype, variants in kernels.items():
                    print(f"  Selecting patches for {mtype} ...")
                    plan, selected_counts = selector.select_patch_plan(
                        model,
                        {mtype: variants},
                        min_context_speedup=1.0,
                    )
                    selected_total = int(selected_counts.get(mtype, 0))
                    print(f"    Total {selected_total} instance(s) selected")

                    bench_model, bench_run_fn, _bench_globals, _ = _build_fresh_context(
                        user_script, device=target_device
                    )
                    try:
                        applied_counts = ModelPatcher(workspace_dir, retain_originals=False).apply_patch_plan(
                            bench_model, plan
                        )
                        applied_total = int(applied_counts.get(mtype, 0))
                        if applied_total != selected_total:
                            print(f"    Applied {applied_total}/{selected_total} selected patch(es) on fresh model")
                        ms = _benchmark_model(bench_model, bench_run_fn, runs=args.model_benchmark_runs)
                    finally:
                        del bench_model, bench_run_fn, _bench_globals
                        torch.cuda.empty_cache()

                    sp_raw = raw_eager_ms / ms
                    individual[mtype] = {
                        "ms": ms,
                        "speedup_vs_eager": sp_raw,
                    }
                    print(f"    {mtype}: {ms:.2f} ms  ({sp_raw:.3f}x vs eager)")

                print("  Selecting all modules ...")
                full_plan, selected_counts = selector.select_patch_plan(
                    model,
                    kernels,
                    min_context_speedup=1.0,
                )
                for mtype, count in selected_counts.items():
                    print(f"    {mtype}: {count} instance(s) selected")

                patched_model, patched_run_fn, patched_globals, _ = _build_fresh_context(
                    user_script, device=target_device
                )
                try:
                    applied_counts = ModelPatcher(workspace_dir, retain_originals=False).apply_patch_plan(
                        patched_model, full_plan
                    )
                    total_selected = sum(int(v) for v in selected_counts.values())
                    total_applied = sum(int(v) for v in applied_counts.values())
                    print(f"    Total: {total_applied} instance(s) applied on fresh model")
                    if total_applied != total_selected:
                        print(f"    Note: selected {total_selected} patch(es) but applied {total_applied}")

                    all_ms = _benchmark_model(patched_model, patched_run_fn, runs=args.model_benchmark_runs)
                    all_sp_raw = raw_eager_ms / all_ms
                    print(f"    All patches: {all_ms:.2f} ms  ({all_sp_raw:.3f}x vs eager)")

                finally:
                    del patched_model, patched_run_fn, patched_globals
                    torch.cuda.empty_cache()


    # --- Generate benchmark file ---
    print("\nGenerating benchmark file ...")
    bm_path = _generate_benchmark_file(workspace_dir, user_script.name, kernels, model_name)
    print(f"  Written: {bm_path}")
    print("\nTo reproduce results:")
    print(f"  python {bm_path}")
    print("\nDone.")

    # Restore stdout/stderr and close log file.
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    _log_fh.close()
    print(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
