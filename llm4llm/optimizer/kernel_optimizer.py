"""Kernel optimization agent: PyTorch reference -> optimized GPU kernel.

This module can use KernelBench utilities (optional dependency) for:
- Prompt generation: `get_prompt_for_backend`
- Code extraction: `extract_first_code`
- Verification: `eval_kernel_against_ref`

The agent expects KernelBench-format reference code and generates a `ModelNew` class.

Unlike a pure "translation" step, this agent can keep iterating after correctness
passes, using measured runtime and an optional baseline runtime to optimize for speed.

Dependencies:
    Install KernelBench: `uv pip install -e third_party/KernelBench`
"""

from __future__ import annotations

import json
import os
import re
import sys
import traceback
import multiprocessing as mp
import warnings
import ast
import time
import copy
from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict
from urllib.parse import urlparse

import torch
import torch.nn as nn

from llm4llm.adapter.generator import rewrite_safe_empty_initializers

# Import KernelBench utilities (installed via pip install -e third_party/KernelBench
# or vendored locally under third_party/KernelBench).
KERNELBENCH_IMPORT_ERROR: str | None = None
_KERNELBENCH_IMPORT_BINDINGS: dict[str, Any] | None = None


def _import_kernelbench_bindings() -> tuple[dict[str, Any] | None, str | None]:
    last_error: Exception | None = None
    repo_root = Path(__file__).resolve().parents[2]
    fallback_paths = [
        repo_root / "third_party" / "KernelBench",
    ]

    for extra_path in [None, *fallback_paths]:
        if extra_path is not None and extra_path.exists():
            extra_path_str = str(extra_path.resolve())
            if extra_path_str not in sys.path:
                sys.path.insert(0, extra_path_str)
        try:
            from src.eval import eval_kernel_against_ref, KernelExecResult
            from src.prompt_constructor_toml import get_prompt_for_backend, render_prompt_by_option
            from src.utils import extract_first_code

            return (
                {
                    "eval_kernel_against_ref": eval_kernel_against_ref,
                    "KernelExecResult": KernelExecResult,
                    "get_prompt_for_backend": get_prompt_for_backend,
                    "render_prompt_by_option": render_prompt_by_option,
                    "extract_first_code": extract_first_code,
                },
                None,
            )
        except ImportError as exc:
            last_error = exc

    message = "KernelBench not available. Install with: uv pip install -e third_party/KernelBench"
    if last_error is not None:
        message = f"{message}. Last import error: {last_error}"
    return None, message


_KERNELBENCH_IMPORT_BINDINGS, KERNELBENCH_IMPORT_ERROR = _import_kernelbench_bindings()
if _KERNELBENCH_IMPORT_BINDINGS is not None:
    eval_kernel_against_ref = _KERNELBENCH_IMPORT_BINDINGS["eval_kernel_against_ref"]
    KernelExecResult = _KERNELBENCH_IMPORT_BINDINGS["KernelExecResult"]
    get_prompt_for_backend = _KERNELBENCH_IMPORT_BINDINGS["get_prompt_for_backend"]
    render_prompt_by_option = _KERNELBENCH_IMPORT_BINDINGS["render_prompt_by_option"]
    extract_first_code = _KERNELBENCH_IMPORT_BINDINGS["extract_first_code"]
    KERNELBENCH_AVAILABLE = True
else:
    KERNELBENCH_AVAILABLE = False
    warnings.warn(KERNELBENCH_IMPORT_ERROR, ImportWarning)

# LangGraph imports with graceful fallback
try:
    from langgraph.graph import StateGraph, START, END
    from langgraph.graph.state import CompiledStateGraph
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    StateGraph = None
    CompiledStateGraph = None

# LangChain imports with graceful fallback
try:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    ChatOpenAI = None

try:
    from openai import APIConnectionError as OpenAIAPIConnectionError
    from openai import APITimeoutError as OpenAIAPITimeoutError
    from openai import InternalServerError as OpenAIInternalServerError
except ImportError:
    OpenAIAPIConnectionError = None
    OpenAIAPITimeoutError = None
    OpenAIInternalServerError = None


# =============================================================================
# Configuration
# =============================================================================

FORMAT_CONSTRAINT = "Output format: return ONLY the complete python code (no explanations, no markdown fences)."

KERNELBENCH_SHORT_PLAYBOOK = """## KernelBench playbook (short)
- Keep semantics identical; don't replace ConvTranspose/Conv3d/etc with "similar" ops unless you prove equivalence and map weights.
- Prefer operator fusion to cut memory traffic: fuse pointwise + reductions + pooling when outputs are small.
- Softmax over small C (e.g., C<=32): load channels as a vector, do max/sum/normalize in registers, parallelize over spatial.
- If Softmax is followed by MaxPool/Max, consider fusing by computing softmax per point and reducing into the pool accumulator.
- GEMM/Matmul: use Triton `tl.dot`; TF32 can be faster but must still pass fp32 correctness tolerance.
- Triton gotchas: use `tl.maximum/tl.minimum` (not `tl.math.max/min`); libdevice ops need float32 + `from triton.language.extra import libdevice`; don't pass BLOCK_* to autotuned calls.
"""

@dataclass
class KernelOptimizationConfig:
    """Configuration for the kernel optimization agent.
    
    Attributes:
        model_name: LLM model to use.
        temperature: Sampling temperature.
        max_iterations: Maximum generation attempts.
        backend: Target backend ('cuda', 'triton', 'tilelang').
        use_rag: Whether to use RAG retrieval.
        prompt_option: Prompt style ('zero_shot', 'one_shot', 'few_shot').
        precision: Target precision ('fp32', 'fp16', 'bf16').
        include_hardware: Whether to include hardware info in prompt.
        hardware_gpu_name: GPU name for hardware-aware prompts.
        num_correct_trials: Number of correctness trials.
        num_perf_trials: Number of performance measurement trials.
        target_speedup: Stop early if speedup >= target_speedup (requires a baseline).
        stop_on_first_success: Stop after the first correct kernel if no target is set.
    """
    model_name: str = "gpt-4"
    temperature: float = 0.0
    max_iterations: int = 5
    backend: Literal["triton", "cuda", "tilelang"] = "triton"
    use_rag: bool = True
    use_api_corrections: bool = True  # Apply post-processing API fixes
    prompt_option: Literal["zero_shot", "one_shot", "few_shot"] = "one_shot"
    precision: Literal["fp32", "fp16", "bf16"] = "fp16"  # Default fp16 for relaxed tolerance (1e-2)
    include_hardware: bool = False
    hardware_gpu_name: str | None = None
    num_correct_trials: int = 5
    num_perf_trials: int = 100
    measure_performance: bool = True
    target_speedup: float | None = None
    stop_on_first_success: bool = True
    verbose: bool = False
    auto_fix_errors: bool = True
    # Subprocess isolation for CUDA safety
    use_isolated_eval: bool = True  # Run each eval in subprocess to prevent CUDA context corruption
    eval_timeout: float = 120.0  # Timeout (seconds) for each isolated eval
    # Autotune configuration (PAT mode only - instructs LLM to generate @triton.autotune directly)
    prompt_autotune: bool = False  # Instruct LLM to generate @triton.autotune directly in code
    # KernelBench prompt extras (optional)
    include_case_study_playbook: bool = True
    use_sol_guidance: bool = False
    sol_report_path: str | None = None
    sol_early_stop_headroom_pct: float | None = None
    # Single-sample dead-end mitigation (optional)
    restart_on_plateau: bool = True
    restart_patience: int = 2  # consecutive non-improving iterations before restart
    restart_max_resets: int = 2
    restart_min_headroom_pct: float | None = None
    experience_max_bullets: int = 6
    experience_max_chars: int = 600
    experience_recent_candidates: int = 8
    use_llm_restart_summary: bool = True
    summary_model_name: str | None = None
    # Single switch for family skill prompt use + post-run skill updates.
    use_family_skills: bool = False
    # Warm-cache timing: skip L2 flush in KernelBench so speedup reflects
    # real-world (warm-cache) conditions rather than cold-cache.
    warm_cache: bool = False
    # Runtime safety gate: re-run the kernel under CUDA_LAUNCH_BLOCKING=1 +
    # allocator jitter to catch tail-block OOB reads that pass isolated eval
    # but fault in full-model context.  Default OFF because most tasks lack
    # input_tensors.pt / module_state.pt.
    runtime_safety_gate: bool = False
    runtime_safety_trials: int = 3
    runtime_safety_timeout: float = 120.0
    runtime_safety_allocator_jitter: bool = True
    # Real-input validation: after KernelBench random-input correctness passes,
    # re-test with captured real inputs (input_tensors.pt / module_state.pt)
    # including non-contiguous memory layouts.  Catches stride bugs and
    # precision drift that random contiguous inputs miss.
    # Requires task_dir with input_tensors.pt; silently skipped if absent.
    real_input_validation: bool = True
    real_input_rel_tol: float = 0.05
    real_input_abs_tol: float | None = None  # None => dtype-aware default
    real_input_validation_timeout: float = 120.0


def _sanitize_captured_value(value: Any) -> Any:
    """Convert captured inputs to the flat benchmark-call interface."""
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (type(None), bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [_sanitize_captured_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_captured_value(v) for v in value)
    if isinstance(value, dict):
        return {k: _sanitize_captured_value(v) for k, v in value.items()}
    # DynamicCache / custom runtime objects are intentionally dropped. The
    # benchmark wrapper reconstructs these unsupported values as None too.
    return None


def _flatten_captured_inputs(raw: Any) -> list[Any]:
    """Flatten saved input_tensors.pt data into the benchmark wrapper input list."""
    if isinstance(raw, (list, tuple)) and len(raw) > 0:
        first = raw[0]
        if isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[1], dict):
            args_tuple, kwargs_dict = first
            args = list(args_tuple) if isinstance(args_tuple, (list, tuple)) else [args_tuple]
            flat = [_sanitize_captured_value(v) for v in args]
            flat.extend(_sanitize_captured_value(v) for _, v in kwargs_dict.items())
            return flat
        return [_sanitize_captured_value(v) for v in raw]
    return [_sanitize_captured_value(raw)]


def _load_state_dict_compat(model: Any, state_dict_payload: dict[str, Any] | None) -> None:
    """Load an extracted-module state dict into a wrapper or direct module."""
    if not state_dict_payload or not hasattr(model, "load_state_dict"):
        return
    try:
        model.load_state_dict(state_dict_payload, strict=False)
        return
    except Exception:
        pass

    inner = getattr(model, "module", None)
    if inner is not None and hasattr(inner, "load_state_dict"):
        try:
            inner.load_state_dict(state_dict_payload, strict=False)
            return
        except Exception:
            pass

    if isinstance(state_dict_payload, dict):
        stripped = {
            (k[len("module."):] if isinstance(k, str) and k.startswith("module.") else k): v
            for k, v in state_dict_payload.items()
        }
        try:
            model.load_state_dict(stripped, strict=False)
            return
        except Exception:
            pass
        if inner is not None and hasattr(inner, "load_state_dict"):
            inner.load_state_dict(stripped, strict=False)


def _safe_kernelbench_process_input_tensor(input, device, backend="cuda", precision=torch.float32):
    if not isinstance(input, torch.Tensor):
        return input
    if input.is_floating_point():
        return input.to(device=device, dtype=precision)
    return input.to(device=device)


def _clone_kernelbench_eval_input(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, list):
        return [_clone_kernelbench_eval_input(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_kernelbench_eval_input(v) for v in value)
    if isinstance(value, dict):
        return {k: _clone_kernelbench_eval_input(v) for k, v in value.items()}
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def _transform_replay_value(value: Any, tensor_transform: Callable[[torch.Tensor], torch.Tensor], memo: dict[int, Any] | None = None) -> Any:
    if memo is None:
        memo = {}

    if isinstance(value, (type(None), bool, int, float, str)):
        return value

    obj_id = id(value)
    if obj_id in memo:
        return memo[obj_id]

    if isinstance(value, torch.Tensor):
        transformed = tensor_transform(value)
        memo[obj_id] = transformed
        return transformed

    if isinstance(value, list):
        transformed: list[Any] = []
        memo[obj_id] = transformed
        transformed.extend(_transform_replay_value(v, tensor_transform, memo) for v in value)
        return transformed

    if isinstance(value, tuple):
        transformed = tuple(_transform_replay_value(v, tensor_transform, memo) for v in value)
        memo[obj_id] = transformed
        return transformed

    if isinstance(value, dict):
        transformed: dict[Any, Any] = {}
        memo[obj_id] = transformed
        for key, item in value.items():
            transformed[key] = _transform_replay_value(item, tensor_transform, memo)
        return transformed

    try:
        cloned = copy.deepcopy(value)
    except Exception:
        return value

    memo[obj_id] = cloned
    try:
        attrs = vars(cloned)
    except TypeError:
        return cloned

    for attr_name, attr_value in list(attrs.items()):
        setattr(cloned, attr_name, _transform_replay_value(attr_value, tensor_transform, memo))
    return cloned


def _clone_replay_value(value: Any) -> Any:
    return _transform_replay_value(value, lambda t: t.clone())


def _move_replay_value_to_cuda(value: Any) -> Any:
    return _transform_replay_value(value, lambda t: t.cuda(non_blocking=False))


def _make_replay_value_noncontiguous(value: Any) -> Any:
    def _make_tensor_noncontiguous(t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            return t
        if t.dim() >= 2:
            perm = list(range(t.dim()))
            perm[-2], perm[-1] = perm[-1], perm[-2]
            nc = t.permute(*perm).contiguous().permute(*perm)
            if not nc.is_contiguous():
                return nc
        expanded = t.unsqueeze(0).expand(2, *t.shape).contiguous()
        nc = expanded[0]
        if not nc.is_contiguous():
            return nc
        if t.dim() == 1 and t.numel() > 1:
            storage_doubled = torch.empty(t.numel() * 2, dtype=t.dtype, device=t.device)
            storage_doubled[::2] = t
            return torch.as_strided(storage_doubled, t.shape, (2,))
        return t

    return _transform_replay_value(value, _make_tensor_noncontiguous)


def _load_structured_captured_call(raw: Any) -> tuple[list[Any], dict[str, Any]] | None:
    if isinstance(raw, (list, tuple)) and len(raw) > 0:
        first = raw[0]
        if isinstance(first, (list, tuple)) and len(first) == 2 and isinstance(first[1], dict):
            args_tuple, kwargs_dict = first
            args = list(args_tuple) if isinstance(args_tuple, (list, tuple)) else [args_tuple]
            return args, dict(kwargs_dict)
    return None


def _resolve_reference_model_class(module: Any, *, prefer_structured: bool) -> type[nn.Module] | None:
    if prefer_structured:
        extracted_candidates: list[type[nn.Module]] = []
        fallback_candidates: list[type[nn.Module]] = []
        for name, value in vars(module).items():
            if not isinstance(value, type):
                continue
            try:
                is_module = issubclass(value, nn.Module)
            except Exception:
                continue
            if not is_module or name in {"Model", "ModelNew"}:
                continue
            if name.startswith("Extracted"):
                extracted_candidates.append(value)
            else:
                fallback_candidates.append(value)
        if extracted_candidates:
            return extracted_candidates[0]
        if fallback_candidates:
            return fallback_candidates[0]
    return getattr(module, "Model", None)


def _normalize_structured_replay_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(kwargs)
    past_key_values = normalized.get("past_key_values")
    if past_key_values is None or not hasattr(past_key_values, "layers"):
        return normalized

    target_len: int | None = None
    cache_position = normalized.get("cache_position")
    if isinstance(cache_position, torch.Tensor) and cache_position.numel() > 0:
        try:
            # cache_position indexes the newly processed tokens. The replay cache
            # should therefore reflect the prefix length *before* those tokens are
            # written, which is the first position in the sequence.
            target_len = int(cache_position.reshape(-1).min().item())
        except Exception:
            target_len = None

    if target_len is None:
        attention_mask = normalized.get("attention_mask")
        hidden_states = normalized.get("hidden_states")
        if isinstance(attention_mask, torch.Tensor) and isinstance(hidden_states, torch.Tensor) and attention_mask.dim() >= 1 and hidden_states.dim() >= 2:
            try:
                q_len = int(hidden_states.shape[-2])
                target_len = int(attention_mask.shape[-1]) - q_len
            except Exception:
                target_len = None

    if target_len is None or target_len < 0:
        return normalized

    current_len = None
    try:
        current_len = int(past_key_values.get_seq_length(0))
    except Exception:
        try:
            current_len = int(past_key_values.get_seq_length())
        except Exception:
            current_len = None

    if current_len is None or current_len <= target_len:
        return normalized

    trimmed_cache = _clone_replay_value(past_key_values)
    try:
        for layer in getattr(trimmed_cache, "layers", []):
            if hasattr(layer, "keys") and isinstance(layer.keys, torch.Tensor):
                layer.keys = layer.keys[..., :target_len, :].contiguous()
            if hasattr(layer, "values") and isinstance(layer.values, torch.Tensor):
                layer.values = layer.values[..., :target_len, :].contiguous()
    except Exception:
        return normalized

    normalized["past_key_values"] = trimmed_cache
    return normalized


def _safe_kernelbench_run_and_check_correctness(
    original_model_instance: Any,
    new_model_instance: Any,
    get_inputs_fn: Callable,
    metadata: dict,
    num_correct_trials: int,
    verbose: bool = False,
    seed: int = 42,
    device: Any = None,
    backend: str = "cuda",
    precision: torch.dtype = torch.float32,
):
    import src.eval as _kernelbench_eval_module

    pass_count = 0

    torch.manual_seed(seed)
    correctness_trial_seeds = [
        torch.randint(0, 2**32 - 1, (1,)).item() for _ in range(num_correct_trials)
    ]

    with torch.no_grad():
        for trial in range(num_correct_trials):
            trial_seed = correctness_trial_seeds[trial]
            if verbose:
                print(f"[Eval] Generating Random Input with seed {trial_seed}")

            _kernelbench_eval_module.set_seed(trial_seed)
            inputs = get_inputs_fn()
            inputs = [
                _safe_kernelbench_process_input_tensor(x, device, backend, precision)
                for x in inputs
            ]

            model_inputs = [_clone_kernelbench_eval_input(x) for x in inputs]
            model_new_inputs = [_clone_kernelbench_eval_input(x) for x in inputs]

            _kernelbench_eval_module.set_seed(trial_seed)
            model = original_model_instance.to(device=device, dtype=precision)

            _kernelbench_eval_module.set_seed(trial_seed)
            model_new = new_model_instance.to(device=device, dtype=precision)

            output = model(*model_inputs)
            torch.cuda.synchronize(device=device)

            try:
                output_new = model_new(*model_new_inputs)
                torch.cuda.synchronize(device=device)
                if output.shape != output_new.shape:
                    metadata = _kernelbench_eval_module.register_and_format_exception(
                        "correctness_issue",
                        f"Output shape mismatch: Expected {output.shape}, got {output_new.shape}",
                        metadata,
                    )
                    metadata["correctness_issue_name"] = "correctness_issue"
                    if verbose:
                        print(
                            f"[FAIL] trial {trial}: Output shape mismatch: Expected {output.shape}, got {output_new.shape}"
                        )
                    return _kernelbench_eval_module.KernelExecResult(
                        compiled=True, correctness=False, metadata=metadata
                    )

                tolerance = _kernelbench_eval_module.get_tolerance_for_precision(precision)
                if not torch.allclose(output, output_new, atol=tolerance, rtol=tolerance):
                    max_diff = torch.max(torch.abs(output - output_new)).item()
                    avg_diff = torch.mean(torch.abs(output - output_new)).item()
                    metadata.setdefault("max_difference", []).append(f"{max_diff:.6f}")
                    metadata.setdefault("avg_difference", []).append(f"{avg_diff:.6f}")
                    metadata["correctness_issue"] = "Output mismatch"
                    if verbose:
                        print(f"[FAIL] trial {trial}: Output mismatch")
                else:
                    pass_count += 1
                    if verbose:
                        print(f"[PASS] trial {trial}: New Model matches Model")

            except Exception as e:
                print("[Error] Exception happens during correctness check")
                print(f"Error in launching kernel for ModelNew: {e}")
                print("\n[Full Traceback]:")
                traceback.print_exc()
                print("\n")

                metadata = _kernelbench_eval_module.register_and_format_exception(
                    "runtime_error", e, metadata, truncate=True
                )
                metadata["runtime_error_name"] = _kernelbench_eval_module.get_error_name(e)
                metadata["runtime_error_traceback"] = traceback.format_exc()
                return _kernelbench_eval_module.KernelExecResult(
                    compiled=True, correctness=False, metadata=metadata
                )

    if verbose:
        print(
            f"[Eval] Pass count: {pass_count}, num_correct_trials: {num_correct_trials}"
        )

    metadata["correctness_trials"] = f"({pass_count} / {num_correct_trials})"

    if pass_count == num_correct_trials:
        return _kernelbench_eval_module.KernelExecResult(
            compiled=True, correctness=True, metadata=metadata
        )
    return _kernelbench_eval_module.KernelExecResult(
        compiled=True, correctness=False, metadata=metadata
    )


@contextmanager
def _patched_kernelbench_input_processing():
    if not KERNELBENCH_AVAILABLE:
        yield
        return
    try:
        import src.eval as _kernelbench_eval_module
    except Exception:
        yield
        return

    original_process = getattr(_kernelbench_eval_module, "_process_input_tensor", None)
    original_correctness = getattr(_kernelbench_eval_module, "run_and_check_correctness", None)
    if original_process is None or original_correctness is None:
        yield
        return

    _kernelbench_eval_module._process_input_tensor = _safe_kernelbench_process_input_tensor
    _kernelbench_eval_module.run_and_check_correctness = _safe_kernelbench_run_and_check_correctness
    try:
        yield
    finally:
        _kernelbench_eval_module._process_input_tensor = original_process
        _kernelbench_eval_module.run_and_check_correctness = original_correctness


def _eval_kernel_against_ref_safe(**kwargs):
    with _patched_kernelbench_input_processing():
        return eval_kernel_against_ref(**kwargs)


# =============================================================================
# Optimization State
# =============================================================================

class KernelOptimizationState(TypedDict, total=False):
    """State for the kernel optimization workflow."""
    # Input
    ref_torch_str: str  # KernelBench format reference (with Model, get_inputs, get_init_inputs)
    module_name: str
    baseline_time_ms: float | None  # Optional external baseline (e.g., precomputed timings)
    microbenchmark_baseline_time_ms: float | None  # Baseline paired with kernel_time_ms for per-iteration microbench logs
    base_prompt: str
    
    # Generation state
    messages: list[tuple[str, str]]
    generation: str  # Generated kernel code (ModelNew)
    iterations: int
    no_improve_iters: int
    restart_count: int
    last_api_corrections: list[str]
    last_llm_messages: list[dict[str, Any]]
    
    # Verification state
    compiled: bool
    correctness: bool
    error: str  # "yes" or "no"
    error_details: str
    
    # Performance
    kernel_time_ms: float | None
    speedup: float | None

    # Best candidate so far
    best_kernel_time_ms: float | None
    best_speedup: float | None
    best_kernel_code: str | None

    # Candidate history (for external logging)
    candidates: list[dict[str, Any]]

    # Fatal error flag (e.g., OpenAI 400 error)
    fatal_error: bool | None
    fatal_error_message: str | None

    # Task directory (str path) – set by optimize_task; read by runtime_safety_gate
    task_dir: str | None

    # Graph routing
    route: str


# =============================================================================
# LLM Utilities
# =============================================================================

_global_llm = None
_dotenv_cache: dict[str, str] | None = None


def _load_dotenv_vars() -> dict[str, str]:
    """Load .env key/value pairs from repo root and cwd (best effort)."""
    global _dotenv_cache
    if _dotenv_cache is not None:
        return _dotenv_cache

    env_map: dict[str, str] = {}
    candidate_paths = [
        Path(__file__).resolve().parent.parent.parent / ".env",
        Path.cwd() / ".env",
    ]
    seen: set[Path] = set()
    for env_path in candidate_paths:
        try:
            resolved = env_path.resolve()
        except Exception:
            resolved = env_path
        if resolved in seen or not resolved.exists() or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            for raw in resolved.read_text().splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip("'").strip('"')
                if key and key not in env_map:
                    env_map[key] = value
        except Exception:
            continue

    _dotenv_cache = env_map
    return _dotenv_cache


def _get_env(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value
    return _load_dotenv_vars().get(name)


def _env_flag_enabled(name: str) -> bool:
    value = _get_env(name)
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _should_force_streaming_for_openai_compatible_base_url(
    base_url: str | None,
    *,
    env_flag_name: str,
) -> bool:
    if _env_flag_enabled(env_flag_name):
        return True
    if not base_url:
        return False

    normalized = base_url.strip().lower()
    try:
        parsed = urlparse(base_url)
        host = (parsed.netloc or parsed.path or "").lower()
    except Exception:
        host = normalized

    provider_hint = f"{host} {normalized}"
    return "ai.gitee.com" in provider_hint or "fireworks.ai" in provider_hint


def _apply_openai_compatible_provider_workarounds(
    kwargs: dict[str, Any],
    *,
    base_url: str | None,
    env_flag_name: str,
) -> dict[str, Any]:
    if _should_force_streaming_for_openai_compatible_base_url(base_url, env_flag_name=env_flag_name):
        kwargs.setdefault("streaming", True)
        kwargs.setdefault("stream_usage", False)
    return kwargs


def get_llm(
    config: KernelOptimizationConfig,
    temperature_override: float | None = None,
    force_new: bool = False,
) -> Any:
    """Get or create global LLM instance."""
    global _global_llm
    
    if temperature_override is None and not force_new and _global_llm is not None:
        return _global_llm
    
    if not LANGCHAIN_AVAILABLE:
        raise RuntimeError("langchain-openai not installed")
    
    # Get API configuration from environment
    api_key = _get_env("OPENAI_API_KEY")
    base_url = _get_env("OPENAI_BASE_URL")
    
    # Alternative: Volcengine/DeepSeek
    volcengine_key = _get_env("VOLCENGINE_API_KEY")
    volcengine_url = _get_env("VOLCENGINE_BASE_URL")
    volcengine_model = _get_env("VOLCENGINE_MODEL_NAME")
    
    temperature = config.temperature if temperature_override is None else float(temperature_override)

    if volcengine_key and volcengine_url:
        llm = ChatOpenAI(
            model=volcengine_model or config.model_name,
            openai_api_key=volcengine_key,
            openai_api_base=volcengine_url,
            temperature=temperature,
        )
    else:
        kwargs = {"model": config.model_name, "temperature": temperature}
        if api_key:
            kwargs["openai_api_key"] = api_key
        if base_url:
            kwargs["openai_api_base"] = base_url
        kwargs = _apply_openai_compatible_provider_workarounds(
            kwargs,
            base_url=base_url,
            env_flag_name="OPENAI_FORCE_STREAMING",
        )
        llm = ChatOpenAI(**kwargs)
    
    if temperature_override is None and not force_new:
        _global_llm = llm
    return llm


def get_restart_summary_llm(config: KernelOptimizationConfig) -> Any | None:
    """Create LLM client for restart-note summarization from LLM_SUMMARY_* env."""
    if not LANGCHAIN_AVAILABLE:
        return None

    api_key = _get_env("LLM_SUMMARY_API_KEY")
    base_url = _get_env("LLM_SUMMARY_BASE_URL")
    if not api_key or not base_url:
        return None

    model_name = (
        config.summary_model_name
        or _get_env("LLM_SUMMARY_MODEL_NAME")
        or config.model_name
    )
    kwargs: dict[str, Any] = {
        "model": model_name,
        "openai_api_key": api_key,
        "openai_api_base": base_url,
        "temperature": 1.0,
        "max_tokens": 256,
    }
    kwargs = _apply_openai_compatible_provider_workarounds(
        kwargs,
        base_url=base_url,
        env_flag_name="LLM_SUMMARY_FORCE_STREAMING",
    )
    return ChatOpenAI(**kwargs)


# =============================================================================
# API Corrections
# =============================================================================

_api_corrections_cache: dict | None = None


def _make_json_safe(value: Any) -> Any:
    """Best-effort conversion to JSON-serializable types."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_make_json_safe(v) for v in value]
    return str(value)


def load_api_corrections() -> dict:
    """Load API corrections from knowledge base."""
    global _api_corrections_cache
    
    if _api_corrections_cache is not None:
        return _api_corrections_cache
    
    # Find the corrections file
    kb_dir = Path(__file__).parent.parent / "knowledge_base"
    corrections_path = kb_dir / "api_corrections.json"
    
    if not corrections_path.exists():
        _api_corrections_cache = {}
        return _api_corrections_cache
    
    with open(corrections_path, "r") as f:
        _api_corrections_cache = json.load(f)
    
    return _api_corrections_cache


_TL_METHOD_TO_MATH_FN: dict[str, str] = {
    "tanh": "libdevice.tanh",
    "exp": "tl.math.exp",
    "log": "tl.math.log",
    "sqrt": "tl.math.sqrt",
    "rsqrt": "tl.math.rsqrt",
    "sin": "tl.math.sin",
    "cos": "tl.math.cos",
    # sigmoid and softmax are in triton.language.standard, not triton.language.math
    "sigmoid": "tl.sigmoid",
    "softmax": "tl.softmax",
}


def _ensure_triton_math_helpers(code: str) -> tuple[str, list[str]]:
    """Inject helper functions for missing Triton math ops if needed."""
    applied: list[str] = []
    if "tl_math_tanh(" not in code or "def tl_math_tanh" in code:
        return code, applied

    helper = (
        "\n\ndef tl_math_tanh(x):\n"
        "    x2 = x + x\n"
        "    exp2x = tl.math.exp(x2)\n"
        "    return (exp2x - 1) / (exp2x + 1)\n"
    )

    lines = code.splitlines()
    insert_idx = None
    for i, line in enumerate(lines):
        if line.strip() == "import triton.language as tl":
            insert_idx = i + 1
            break

    if insert_idx is None:
        lines = [helper.strip()] + lines
    else:
        lines = lines[:insert_idx] + [helper.rstrip()] + lines[insert_idx:]

    applied.append("inject tl_math_tanh helper")
    return "\n".join(lines), applied


def _rewrite_simple_tensor_method_calls(code: str) -> tuple[str, list[str]]:
    """Rewrite simple tensor method calls like `x.tanh()` -> `tl.math.tanh(x)`.

    This fixes a common LLM failure mode where Triton tensors are treated as
    if they had PyTorch-like methods.
    """
    applied: list[str] = []
    for method, fn in _TL_METHOD_TO_MATH_FN.items():
        # Only rewrite the simplest/common pattern: <identifier>.<method>()
        pattern = re.compile(rf"\b([A-Za-z_][A-Za-z0-9_]*)\.{method}\(\)")

        def _repl(m: re.Match) -> str:
            applied.append(f"{m.group(1)}.{method}() -> {fn}({m.group(1)})")
            return f"{fn}({m.group(1)})"

        code, _ = pattern.subn(_repl, code)
    return code, applied


def _rewrite_triton_noop_multiple_of(code: str) -> tuple[str, list[str]]:
    """Remove no-op or harmful `tl.multiple_of(..., 1)` patterns.

    These hints carry no optimization value and can trigger Triton compilation
    failures when applied to scalar/meta values such as strides.
    """
    applied: list[str] = []

    assign_pat = re.compile(
        r'(?m)^(?P<indent>[ 	]*)(?P<lhs>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*tl\.multiple_of\(\s*(?P<rhs>[A-Za-z_][A-Za-z0-9_]*)\s*,\s*1\s*\)\s*$'
    )

    def _assign_repl(m: re.Match) -> str:
        lhs = m.group('lhs')
        rhs = m.group('rhs')
        indent = m.group('indent')
        applied.append(f"remove noop tl.multiple_of assignment: {lhs} = tl.multiple_of({rhs}, 1)")
        if lhs == rhs:
            return ''
        return f"{indent}{lhs} = {rhs}"

    code = assign_pat.sub(_assign_repl, code)

    stmt_pat = re.compile(
        r'(?m)^[ \t]*tl\.multiple_of\(\s*[^,\n]+\s*,\s*1\s*\)\s*$'
    )

    def _stmt_repl(m: re.Match) -> str:
        applied.append('remove noop tl.multiple_of(..., 1)')
        return ''

    code = stmt_pat.sub(_stmt_repl, code)
    return code, applied


def _rewrite_triton_harmful_multiple_of(code: str) -> tuple[str, list[str]]:
    """Strip unsafe `tl.multiple_of(...)` hints while preserving semantics.

    Triton's `tl.multiple_of` is only a compiler hint. LLM-generated kernels
    often apply it to pointer/tensor expressions with incompatible value shapes,
    which leads to compilation failures such as:
    `Shape of input to multiple_of does not match the length of values`.

    Replacing the hint with the original expression preserves semantics.
    """
    applied: list[str] = []

    nested_pat = re.compile(
        r'tl\.max_contiguous\(\s*tl\.multiple_of\(\s*(?P<expr>[^,\n][^)]*?)\s*,\s*(?P<vals>[^)]*?)\s*\)\s*,\s*(?P<outer>[^)]*?)\s*\)'
    )

    def _nested_repl(m: re.Match) -> str:
        expr = m.group('expr').strip()
        outer = m.group('outer').strip()
        applied.append(f"strip nested tl.multiple_of hint inside tl.max_contiguous: {expr}")
        return f"tl.max_contiguous({expr}, {outer})"

    code = nested_pat.sub(_nested_repl, code)

    assign_pat = re.compile(
        r'(?m)^(?P<indent>[ \t]*)(?P<lhs>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*tl\.multiple_of\(\s*(?P<rhs>[^,\n][^)]*?)\s*,\s*(?P<vals>[^)]*?)\s*\)\s*$'
    )

    def _assign_repl(m: re.Match) -> str:
        lhs = m.group('lhs')
        rhs = m.group('rhs').strip()
        vals = m.group('vals').strip()
        indent = m.group('indent')
        applied.append(f"strip tl.multiple_of assignment hint: {lhs} = tl.multiple_of(..., {vals})")
        if lhs == rhs:
            return ''
        return f"{indent}{lhs} = {rhs}"

    code = assign_pat.sub(_assign_repl, code)

    stmt_pat = re.compile(
        r'(?m)^(?P<indent>[ \t]*)tl\.multiple_of\(\s*(?P<expr>[^,\n][^)]*?)\s*,\s*(?P<vals>[^)]*?)\s*\)\s*$'
    )

    def _stmt_repl(m: re.Match) -> str:
        expr = m.group('expr').strip()
        vals = m.group('vals').strip()
        applied.append(f"strip tl.multiple_of statement hint: {expr}, {vals}")
        return ''

    code = stmt_pat.sub(_stmt_repl, code)
    return code, applied




def _rewrite_prefill_empty_cache_fastpath(code: str) -> tuple[str, list[str]]:
    """Allow generic LM prefill fastpaths when `generate(use_cache=True)` creates an empty cache object.

    In real autoregressive generation, Hugging Face often constructs a cache object before the
    prefill call. Kernels that require `past_key_values is None` therefore never enter the
    optimized prefill path end-to-end, even though the cache is still logically empty.

    This rewrite keeps the existing cache update semantics, but gates the fastpath on whether
    the layer-local cache length was zero *before* the update.
    """
    applied: list[str] = []
    if '_cache_was_empty' in code or '_forward_prefill_fastpath' not in code or 'past_key_values.update' not in code:
        return code, applied

    replacements = [
        (
            """        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        use_fastpath = (
            past_key_values is None
            and query_states.shape[2] > 1
""",
            """        _cache_was_empty = True
        if past_key_values is not None:
            try:
                _cache_was_empty = past_key_values.get_seq_length(self.layer_idx) == 0
            except Exception:
                _cache_was_empty = False
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        use_fastpath = (
            _cache_was_empty
            and query_states.shape[2] > 1
""",
            "allow empty-cache prefill fastpath (shape[2])",
        ),
        (
            """        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        use_fastpath = (
            query_states.shape[-2] > 1
            and past_key_values is None
""",
            """        _cache_was_empty = True
        if past_key_values is not None:
            try:
                _cache_was_empty = past_key_values.get_seq_length(self.layer_idx) == 0
            except Exception:
                _cache_was_empty = False
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        use_fastpath = (
            query_states.shape[-2] > 1
            and _cache_was_empty
""",
            "allow empty-cache prefill fastpath (shape[-2])",
        ),
    ]

    for old, new, msg in replacements:
        if old in code:
            code = code.replace(old, new, 1)
            applied.append(msg)

    return code, applied


def _rewrite_qwen_prefill_empty_cache_fastpath(code: str) -> tuple[str, list[str]]:
    """Backward-compatible alias for the generic prefill empty-cache rewrite."""
    return _rewrite_prefill_empty_cache_fastpath(code)


def apply_api_corrections(
    code: str,
    backend: str = "triton",
    verbose: bool = False,
    return_applied: bool = False,
) -> str | tuple[str, list[str]]:
    """Apply API corrections to generated code.
    
    Args:
        code: Generated kernel code.
        backend: Target backend ('triton', 'cuda', 'tilelang').
        verbose: Print applied corrections.
        
    Returns:
        Corrected code, or (code, applied_corrections) when return_applied=True.
    """
    corrections = load_api_corrections()
    
    if not corrections:
        return (code, []) if return_applied else code
    
    # Get backend-specific corrections
    backend_key = f"{backend}_corrections"
    backend_corrections = corrections.get(backend_key, [])
    
    applied = []
    for item in backend_corrections:
        sources = item.get("sources", [])
        target = item.get("target", "")
        
        for src in sources:
            if src in code:
                code = code.replace(src, target)
                applied.append(f"{src} -> {target}")
    
    # Apply regex pattern corrections
    method_applied: list[str] = []
    code, method_applied = _rewrite_simple_tensor_method_calls(code)

    helper_applied: list[str] = []
    noop_multiple_applied: list[str] = []
    harmful_multiple_applied: list[str] = []
    prefill_empty_cache_applied: list[str] = []
    if backend == "triton":
        code, helper_applied = _ensure_triton_math_helpers(code)
        code, noop_multiple_applied = _rewrite_triton_noop_multiple_of(code)
        code, harmful_multiple_applied = _rewrite_triton_harmful_multiple_of(code)
        code, prefill_empty_cache_applied = _rewrite_prefill_empty_cache_fastpath(code)
    
    # Ensure libdevice import is present if libdevice functions are used
    # This is critical: after corrections, code may now use libdevice.xxx but lack the import
    import_applied: list[str] = []
    if backend == "triton":
        libdevice_import = "from triton.language.extra import libdevice"
        # Check for direct libdevice usage pattern (libdevice.tanh, libdevice.erf, etc.)
        uses_libdevice = bool(re.search(r'\blibdevice\.\w+', code))
        has_libdevice_import = libdevice_import in code
        if uses_libdevice and not has_libdevice_import:
            code, import_applied = _ensure_import_line(code, libdevice_import)
    
    merged = applied + method_applied + helper_applied + noop_multiple_applied + harmful_multiple_applied + prefill_empty_cache_applied + import_applied
    if verbose and merged:
        print(f"[KernelOpt] Applied {len(merged)} API corrections: {merged[:3]}...")
    if return_applied:
        return code, merged
    return code


def _is_shape_mismatch_error(error_text: str) -> bool:
    lowered = error_text.lower()
    patterns = [
        "shape mismatch",
        "size mismatch",
        "matmul",
        "incompatible dimensions",
        "cannot reshape",
        "view size",
        "expected shape",
        "got shape",
    ]
    return any(p in lowered for p in patterns)


def _is_layout_error(error_text: str) -> bool:
    lowered = error_text.lower()
    return "contiguous" in lowered or "non-contiguous" in lowered


def _inject_primary_output_wrapper(source: str, class_names: tuple[str, ...] = ("Model", "ModelNew")) -> str:
    helper = """

def _llm4llm_primary_output(value):
    import torch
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

def _llm4llm_wrap_model_output(class_name):
    cls = globals().get(class_name)
    if cls is None or getattr(cls, "_llm4llm_output_wrapped", False):
        return
    orig_forward = cls.forward
    def _wrapped_forward(self, *args, **kwargs):
        return _llm4llm_primary_output(orig_forward(self, *args, **kwargs))
    cls.forward = _wrapped_forward
    cls._llm4llm_output_wrapped = True

"""
    if "_llm4llm_primary_output" not in source or "_llm4llm_wrap_model_output" not in source:
        source = source + helper
    for class_name in class_names:
        marker = f'_llm4llm_wrap_model_output("{class_name}")'
        if marker not in source:
            source = source + f'\n_llm4llm_wrap_model_output("{class_name}")\n'
    return source


def _extract_captured_input_spec_assignment(source: str) -> str | None:
    lines = source.splitlines()
    for idx, line in enumerate(lines):
        if not line.startswith("CAPTURED_INPUT_SPEC"):
            continue
        collected = [line]
        for follow in lines[idx + 1:]:
            stripped = follow.lstrip()
            if follow and not follow.startswith((" ", "	")) and (
                stripped.startswith("class ")
                or stripped.startswith("def ")
                or ("=" in stripped and not stripped.startswith(("]", ")", "}", ",")))
            ):
                break
            collected.append(follow)
        return "\n".join(collected).rstrip()
    return None


def _inject_flattened_forward_adapter(source: str, ref_source: str) -> str:
    captured_assignment = _extract_captured_input_spec_assignment(ref_source)
    if not captured_assignment:
        return source
    if "_llm4llm_adapt_flat_forward" in source:
        return source

    if "CAPTURED_INPUT_SPEC" not in source:
        source = source + "\n" + captured_assignment + "\n"

    helper = """

def _llm4llm_adapt_flat_forward(class_name="ModelNew"):
    import inspect

    cls = globals().get(class_name)
    if cls is None or getattr(cls, "_llm4llm_flat_forward_adapted", False):
        return
    spec = globals().get("CAPTURED_INPUT_SPEC")
    if not isinstance(spec, list) or not spec:
        return

    orig_forward = cls.forward
    try:
        sig = inspect.signature(orig_forward)
    except Exception:
        return

    params = list(sig.parameters.values())
    if params and params[0].name == "self":
        params = params[1:]
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return

    def _wrapped_forward(self, *flat_inputs, **call_kwargs):
        if call_kwargs:
            return orig_forward(self, *flat_inputs, **call_kwargs)
        if len(flat_inputs) != len(spec):
            return orig_forward(self, *flat_inputs)
        args = []
        kwargs = {}
        for entry, value in zip(spec, flat_inputs):
            if entry.get("role") == "kwarg":
                kwargs[entry["name"]] = value
            else:
                args.append(value)
        return orig_forward(self, *args, **kwargs)

    cls.forward = _wrapped_forward
    cls._llm4llm_flat_forward_adapted = True

"""
    source = source + helper
    marker = '_llm4llm_adapt_flat_forward("ModelNew")'
    if marker not in source:
        source = source + f"\n{marker}\n"
    return source

def _subprocess_eval_worker(args: tuple) -> dict | None:
    """Run kernel evaluation in isolated subprocess.
    
    This must be a top-level function for multiprocessing to pickle it.
    All CUDA imports happen inside the subprocess to get a fresh context.
    
    Args:
        args: Tuple of (code, ref_torch_str, config_dict) where config_dict contains
              the necessary eval parameters.
    
    Returns:
        Dictionary representation of KernelExecResult, or None on error.
    """
    code, ref_torch_str, config_dict = args
    code = _inject_flattened_forward_adapter(code, ref_torch_str)
    code = _inject_primary_output_wrapper(code)
    ref_torch_str = _inject_primary_output_wrapper(ref_torch_str, class_names=("Model",))
    
    # Import inside subprocess to get fresh CUDA context
    try:
        import torch
        
        # Warm-cache mode: replace L2 flush with a no-op so KernelBench
        # measures warm-cache performance (matching real inference conditions).
        if config_dict.get("warm_cache", False):
            import src.timing as _timing_mod
            _timing_mod.clear_l2_cache = lambda device="cuda": None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        precision_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }
        precision = precision_map.get(config_dict.get("precision", "fp32"), torch.float32)
        
        result = _eval_kernel_against_ref_safe(
            original_model_src=ref_torch_str,
            custom_model_src=code,
            verbose=config_dict.get("verbose", False),
            measure_performance=config_dict.get("measure_performance", True),
            num_correct_trials=config_dict.get("num_correct_trials", 5),
            num_perf_trials=config_dict.get("num_perf_trials", 100),
            backend=config_dict.get("backend", "triton"),
            precision=precision,
            check_for_excessive_speedup=config_dict.get("check_for_excessive_speedup", True),
        )
        
        if result is None:
            return None
        
        # Convert KernelExecResult to dict for pickling back to main process
        return {
            "compiled": result.compiled,
            "correctness": result.correctness,
            "runtime": result.runtime,
            "runtime_stats": result.runtime_stats,
            "ref_runtime": result.ref_runtime,
            "ref_runtime_stats": result.ref_runtime_stats,
            "metadata": result.metadata,
        }
    except Exception as e:
        # Return error info as dict
        return {
            "error": True,
            "error_type": type(e).__name__,
            "error_message": str(e)[:500],
        }

def _runtime_safety_check_worker(args: tuple) -> dict:
    """Runtime safety probe: execute kernel under CUDA_LAUNCH_BLOCKING=1 + allocator jitter.

    Must be a top-level function so multiprocessing can pickle it.
    Returns a dict with keys: pass (bool), error (str|None), input_source (str).
    """
    (code, ref_torch_str, trial_idx, task_dir_str, worker_config) = args

    import os
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    try:
        import gc
        import random
        import tempfile
        import importlib.util
        from pathlib import Path

        import torch

        # --- Allocator jitter: disrupt memory topology to expose OOB reads ----
        _anchors: list = []
        if worker_config.get("allocator_jitter", True):
            rng = random.Random(trial_idx * 137 + 1)
            for _ in range(8):
                sz = rng.randint(1, 512) * 1024  # 1 KiB – 512 KiB
                _anchors.append(torch.empty(sz, dtype=torch.uint8, device="cuda"))
            # Keep every other one as an anchor; delete the rest to create holes.
            _anchors = _anchors[::2]

        # --- Load ModelNew/reference from temp python files --------------------
        # Triton @jit functions require a real .py source file, not exec("...").
        with tempfile.TemporaryDirectory(prefix="llm4llm_safety_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            model_new_path = tmp_path / "model_new_runtime_safety.py"
            ref_path = tmp_path / "model_ref_runtime_safety.py"
            model_new_path.write_text(code)
            ref_path.write_text(ref_torch_str)

            spec_new = importlib.util.spec_from_file_location("_llm4llm_runtime_safety_model_new", model_new_path)
            if spec_new is None or spec_new.loader is None:
                return {
                    "pass": False,
                    "error": "Failed to create module spec for ModelNew",
                    "input_source": "unknown",
                }
            mod_new = importlib.util.module_from_spec(spec_new)
            spec_new.loader.exec_module(mod_new)

            spec_ref = importlib.util.spec_from_file_location("_llm4llm_runtime_safety_ref", ref_path)
            if spec_ref is None or spec_ref.loader is None:
                return {
                    "pass": False,
                    "error": "Failed to create module spec for reference code",
                    "input_source": "unknown",
                }
            mod_ref = importlib.util.module_from_spec(spec_ref)
            spec_ref.loader.exec_module(mod_ref)

            ModelNew = getattr(mod_new, "ModelNew", None)
            if ModelNew is None:
                return {
                    "pass": False,
                    "error": "ModelNew class not found in generated code",
                    "input_source": "unknown",
                }

            get_inputs_fn = getattr(mod_ref, "get_inputs", None)
            get_init_inputs_fn = getattr(mod_ref, "get_init_inputs", None)

            def _to_cuda(value: Any):
                if isinstance(value, torch.Tensor):
                    return value.cuda(non_blocking=False)
                if isinstance(value, (list, tuple)):
                    return type(value)(_to_cuda(v) for v in value)
                if isinstance(value, dict):
                    return {k: _to_cuda(v) for k, v in value.items()}
                return value

            # --- Resolve input source: prefer captured, fall back to random ---
            input_source = "random"
            inputs: list | None = None
            state_dict_payload: dict[str, Any] | None = None

            if task_dir_str:
                task_dir_path = Path(task_dir_str)
                captured = task_dir_path / "input_tensors.pt"
                state_pt = task_dir_path / "module_state.pt"
                if captured.exists():
                    try:
                        raw = torch.load(captured, map_location="cpu", weights_only=False)
                        raw_inputs = _flatten_captured_inputs(raw)
                        inputs = [_to_cuda(x) for x in raw_inputs]
                        input_source = "captured"
                    except Exception:
                        inputs = None
                if state_pt.exists():
                    try:
                        raw_state = torch.load(state_pt, map_location="cpu", weights_only=False)
                        if isinstance(raw_state, dict):
                            state_dict_payload = raw_state
                    except Exception:
                        state_dict_payload = None

            if inputs is None:
                if get_inputs_fn is None:
                    return {
                        "pass": False,
                        "error": "No inputs available: get_inputs() not found and no input_tensors.pt",
                        "input_source": "unknown",
                    }
                try:
                    raw_inputs = get_inputs_fn()
                    raw_inputs = list(raw_inputs) if isinstance(raw_inputs, (list, tuple)) else [raw_inputs]
                    inputs = [_to_cuda(x) for x in raw_inputs]
                except Exception as e:
                    return {"pass": False, "error": f"get_inputs() raised: {e}", "input_source": "random"}

            init_inputs: list = []
            if get_init_inputs_fn is not None:
                try:
                    raw_init = get_init_inputs_fn()
                    raw_init = list(raw_init) if isinstance(raw_init, (list, tuple)) else [raw_init]
                    init_inputs = [_to_cuda(x) for x in raw_init]
                except Exception:
                    init_inputs = []

            # --- Instantiate ModelNew -----------------------------------------
            try:
                model = ModelNew(*init_inputs) if init_inputs else ModelNew()
                if hasattr(model, "cuda"):
                    model = model.cuda()
                _load_state_dict_compat(model, state_dict_payload)
                if hasattr(model, "eval"):
                    model.eval()
            except Exception as e:
                return {
                    "pass": False,
                    "error": f"ModelNew() instantiation failed: {type(e).__name__}: {e}",
                    "input_source": input_source,
                }

            # --- Forward pass + synchronize -----------------------------------
            try:
                with torch.no_grad():
                    _ = model(*inputs)
                torch.cuda.synchronize()
            except Exception as e:
                del _anchors
                return {
                    "pass": False,
                    "error": f"Forward pass raised: {type(e).__name__}: {e}",
                    "input_source": input_source,
                }

            # Best effort cleanup between trials.
            del model
            gc.collect()

        del _anchors
        return {"pass": True, "error": None, "input_source": input_source}

    except Exception as e:
        return {"pass": False, "error": f"{type(e).__name__}: {e}", "input_source": "unknown"}


def _static_triton_oob_risk_check(code: str) -> str | None:
    """Best-effort static lint for Triton tail-block OOB-read patterns.

    Detects a common unsafe pattern seen in fused conv kernels:
    - row index `rm` decoded to `batch_idx` / spatial positions,
    - `mask_m = rm < BATCH * ...` used only for `tl.store`,
    - input `tl.load(x_ptrs, ...)` mask does not include `mask_m`.

    Returns:
        A short failure reason if a high-risk pattern is found, else None.
    """
    if "@triton.jit" not in code:
        return None

    # Narrow to the specific decode pattern that triggered the resnet fault.
    has_rm_decode = (
        "batch_idx = rm //" in code
        and "mask_m = rm < BATCH" in code
        and "x_ptrs = X +" in code
        and "y_ptrs = Y +" in code
        and "tl.store(y_ptrs" in code
    )
    if not has_rm_decode:
        return None

    # If store uses mask_m, but load on x_ptrs does not reference mask_m,
    # the tail rows may read OOB while writes remain masked.
    store_has_mask_m = bool(re.search(r"tl\.store\(\s*y_ptrs\s*,[^\n]*mask\s*=\s*[^\n]*mask_m", code))
    load_x_calls = re.findall(r"tl\.load\(\s*x_ptrs\s*,\s*mask\s*=\s*([^\n\)]*)", code)
    if not store_has_mask_m or not load_x_calls:
        return None

    missing_row_guard = all("mask_m" not in mask_expr and "rm <" not in mask_expr for mask_expr in load_x_calls)
    if missing_row_guard:
        return (
            "Static Triton lint: potential tail-block OOB read risk "
            "(x_ptrs load mask does not include row bound while y_ptrs store is row-masked)."
        )

    return None


def run_runtime_safety_gate(
    code: str,
    ref_torch_str: str,
    task_dir: "str | Path | None",
    config: "KernelOptimizationConfig",
) -> dict:
    """Run multi-trial runtime safety probes in isolated subprocesses.

    Returns a dict with keys:
        pass          (bool)  – True iff all trials succeeded
        reason        (str|None) – failure description, or None on success
        trials        (int)   – number of trials actually run
        input_source  (str)   – 'captured', 'random', or 'unknown'
    """
    # Fast static lint first: catches known UB patterns even when runtime does
    # not crash due to allocator mapping behavior.
    static_reason = _static_triton_oob_risk_check(code)
    if static_reason:
        return {
            "pass": False,
            "reason": static_reason,
            "trials": 0,
            "input_source": "static_lint",
        }

    task_dir_str = str(task_dir) if task_dir else None
    worker_cfg = {"allocator_jitter": config.runtime_safety_allocator_jitter}
    input_source = "unknown"

    for trial_idx in range(config.runtime_safety_trials):
        args = (code, ref_torch_str, trial_idx, task_dir_str, worker_cfg)
        try:
            ctx = mp.get_context("spawn")
            with ctx.Pool(1) as pool:
                async_result = pool.apply_async(_runtime_safety_check_worker, (args,))
                result = async_result.get(timeout=config.runtime_safety_timeout)
        except mp.TimeoutError:
            return {
                "pass": False,
                "reason": f"Safety trial {trial_idx} timed out after {config.runtime_safety_timeout}s",
                "trials": trial_idx + 1,
                "input_source": input_source,
            }
        except Exception as e:
            return {
                "pass": False,
                "reason": f"Safety trial {trial_idx} subprocess crashed: {type(e).__name__}: {e}",
                "trials": trial_idx + 1,
                "input_source": input_source,
            }

        if result is None:
            return {
                "pass": False,
                "reason": f"Safety trial {trial_idx}: worker returned None",
                "trials": trial_idx + 1,
                "input_source": input_source,
            }

        input_source = result.get("input_source", "unknown")
        if not result.get("pass", False):
            return {
                "pass": False,
                "reason": f"Safety trial {trial_idx}: {result.get('error', 'unknown error')}",
                "trials": trial_idx + 1,
                "input_source": input_source,
            }

    return {
        "pass": True,
        "reason": None,
        "trials": config.runtime_safety_trials,
        "input_source": input_source,
    }


def _default_real_input_abs_tol(precision: str) -> float:
    return 1e-2


def _real_input_validation_worker(args: tuple) -> dict:
    """Validate kernel correctness with real captured inputs (possibly non-contiguous)."""
    (code, ref_torch_str, task_dir_str, rel_tol, abs_tol) = args

    try:
        import gc
        import tempfile
        import importlib.util
        from pathlib import Path
        from typing import Any

        import torch

        task_dir_path = Path(task_dir_str)
        captured_path = task_dir_path / "input_tensors.pt"
        state_path = task_dir_path / "module_state.pt"

        if not captured_path.exists():
            return {"pass": True, "error": None, "skipped": True,
                    "reason": "no input_tensors.pt"}

        raw = torch.load(captured_path, map_location="cpu", weights_only=False)
        structured_call = _load_structured_captured_call(raw)

        def _first_floating_dtype(value: Any):
            if isinstance(value, torch.Tensor):
                return value.dtype if torch.is_floating_point(value) else None
            if isinstance(value, (list, tuple)):
                for item in value:
                    dt = _first_floating_dtype(item)
                    if dt is not None:
                        return dt
                return None
            if isinstance(value, dict):
                for item in value.values():
                    dt = _first_floating_dtype(item)
                    if dt is not None:
                        return dt
                return None
            try:
                attrs = vars(value)
            except TypeError:
                return None
            for item in attrs.values():
                dt = _first_floating_dtype(item)
                if dt is not None:
                    return dt
            return None

        if structured_call is not None:
            raw_args, raw_kwargs = structured_call
            raw_kwargs = _normalize_structured_replay_kwargs(raw_kwargs)
            inputs_contig = (
                _move_replay_value_to_cuda(raw_args),
                _move_replay_value_to_cuda(raw_kwargs),
            )
            inputs_noncontig = (
                _make_replay_value_noncontiguous(inputs_contig[0]),
                _make_replay_value_noncontiguous(inputs_contig[1]),
            )
            input_mode = "structured"
            model_eval_dtype = _first_floating_dtype(inputs_contig[0]) or _first_floating_dtype(inputs_contig[1])
        else:
            raw_inputs = _flatten_captured_inputs(raw)
            flat_inputs = [_move_replay_value_to_cuda(x) for x in raw_inputs]
            inputs_contig = (flat_inputs, {})
            inputs_noncontig = ([_make_replay_value_noncontiguous(x) for x in flat_inputs], {})
            input_mode = "flattened"
            model_eval_dtype = None
            for item in flat_inputs:
                model_eval_dtype = _first_floating_dtype(item)
                if model_eval_dtype is not None:
                    break

        state_dict_payload = None
        if state_path.exists():
            try:
                raw_state = torch.load(state_path, map_location="cpu", weights_only=False)
                if isinstance(raw_state, dict):
                    state_dict_payload = raw_state
            except Exception:
                pass

        with tempfile.TemporaryDirectory(prefix="llm4llm_riv_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            model_new_path = tmp_path / "model_new_riv.py"
            ref_path = tmp_path / "model_ref_riv.py"
            code_eval = code if input_mode == "structured" else _inject_flattened_forward_adapter(code, ref_torch_str)
            model_new_path.write_text(code_eval)
            ref_path.write_text(ref_torch_str)

            def _load_module(filepath, name):
                spec = importlib.util.spec_from_file_location(name, filepath)
                if spec is None or spec.loader is None:
                    raise RuntimeError(f"Cannot load {filepath}")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod

            mod_new = _load_module(model_new_path, "_llm4llm_riv_new")
            mod_ref = _load_module(ref_path, "_llm4llm_riv_ref")

            ModelNew = getattr(mod_new, "ModelNew", None)
            ModelRef = _resolve_reference_model_class(mod_ref, prefer_structured=(input_mode == "structured"))
            get_init_inputs_fn = getattr(mod_ref, "get_init_inputs", None)
            repair_module_fn = getattr(mod_ref, "_repair_legacy_module", None)

            if ModelNew is None:
                return {"pass": False, "error": "ModelNew not found in code"}
            if ModelRef is None:
                return {"pass": False, "error": "Model (reference) not found in ref code"}

            init_inputs = []
            if get_init_inputs_fn is not None:
                try:
                    raw_init = get_init_inputs_fn()
                    init_inputs = list(raw_init) if isinstance(raw_init, (list, tuple)) else [raw_init]
                    init_inputs = [_move_replay_value_to_cuda(x) for x in init_inputs]
                except Exception:
                    init_inputs = []

            try:
                model_new = ModelNew(*init_inputs) if init_inputs else ModelNew()
                model_new = model_new.cuda().eval()
                _load_state_dict_compat(model_new, state_dict_payload)
                if callable(repair_module_fn):
                    repair_module_fn(model_new)
                if model_eval_dtype is not None:
                    model_new = model_new.to(dtype=model_eval_dtype)
            except Exception as e:
                return {"pass": False, "error": f"ModelNew init failed: {e}"}

            try:
                model_ref = ModelRef(*init_inputs) if init_inputs else ModelRef()
                model_ref = model_ref.cuda().eval()
                _load_state_dict_compat(model_ref, state_dict_payload)
                if callable(repair_module_fn):
                    repair_module_fn(model_ref)
                if model_eval_dtype is not None:
                    model_ref = model_ref.to(dtype=model_eval_dtype)
            except Exception as e:
                return {"pass": False, "error": f"Model (ref) init failed: {e}"}

            def _compare(ref_out, new_out, label: str) -> tuple[bool, dict[str, float], str | None]:
                if isinstance(ref_out, (tuple, list)):
                    ref_out = ref_out[0] if len(ref_out) > 0 else ref_out
                if isinstance(new_out, (tuple, list)):
                    new_out = new_out[0] if len(new_out) > 0 else new_out

                if not isinstance(ref_out, torch.Tensor) or not isinstance(new_out, torch.Tensor):
                    return True, {
                        "max_rel_err": 0.0,
                        "max_abs_err": 0.0,
                        "p99_rel_err": 0.0,
                        "rel_l2": 0.0,
                    }, None

                if ref_out.shape != new_out.shape:
                    return False, {
                        "max_rel_err": float("inf"),
                        "max_abs_err": float("inf"),
                        "p99_rel_err": float("inf"),
                        "rel_l2": float("inf"),
                    }, f"{label}: shape mismatch ref={list(ref_out.shape)} vs new={list(new_out.shape)}"

                ref_f = ref_out.float()
                new_f = new_out.float()
                diff = (ref_f - new_f).abs()
                denom = ref_f.abs().clamp(min=1e-6)
                rel = diff / denom
                flat_rel = rel.reshape(-1)
                ref_norm = torch.linalg.vector_norm(ref_f.reshape(-1)).clamp(min=1e-12)
                stats = {
                    "max_rel_err": rel.max().item(),
                    "max_abs_err": diff.max().item(),
                    "p99_rel_err": torch.quantile(flat_rel, 0.99).item() if flat_rel.numel() else 0.0,
                    "rel_l2": (torch.linalg.vector_norm((ref_f - new_f).reshape(-1)) / ref_norm).item(),
                }
                allowed = abs_tol + rel_tol * ref_f.abs()
                ok = bool(torch.all(diff <= allowed).item())
                if not ok:
                    return False, stats, (
                        f"{label}: max_abs={stats['max_abs_err']:.6f}, max_rel={stats['max_rel_err']:.4f}, "
                        f"p99_rel={stats['p99_rel_err']:.4f}, rel_l2={stats['rel_l2']:.6f} "
                        f"(atol={abs_tol}, rtol={rel_tol})"
                    )
                return True, stats, None

            def _run_model(model, args_template, kwargs_template):
                args_run = _clone_replay_value(args_template)
                kwargs_run = _clone_replay_value(kwargs_template)
                with torch.no_grad():
                    return model(*args_run, **kwargs_run)

            contig_ok, contig_stats, contig_err = True, {
                "max_rel_err": 0.0,
                "max_abs_err": 0.0,
                "p99_rel_err": 0.0,
                "rel_l2": 0.0,
            }, None
            try:
                ref_out = _run_model(model_ref, *inputs_contig)
                new_out = _run_model(model_new, *inputs_contig)
                torch.cuda.synchronize()
                contig_ok, contig_stats, contig_err = _compare(ref_out, new_out, "contiguous")
            except Exception as e:
                contig_ok = False
                contig_err = f"contiguous forward failed: {type(e).__name__}: {e}"

            noncontig_ok, noncontig_stats, noncontig_err = True, {
                "max_rel_err": 0.0,
                "max_abs_err": 0.0,
                "p99_rel_err": 0.0,
                "rel_l2": 0.0,
            }, None
            try:
                ref_out_nc = _run_model(model_ref, *inputs_noncontig)
                new_out_nc = _run_model(model_new, *inputs_noncontig)
                torch.cuda.synchronize()
                noncontig_ok, noncontig_stats, noncontig_err = _compare(ref_out_nc, new_out_nc, "non-contiguous")
            except Exception as e:
                noncontig_ok = False
                noncontig_err = f"non-contiguous forward failed: {type(e).__name__}: {e}"

            del model_new, model_ref
            gc.collect()

        passed = contig_ok and noncontig_ok
        error_parts = [e for e in (contig_err, noncontig_err) if e]
        return {
            "pass": passed,
            "error": "; ".join(error_parts) if error_parts else None,
            "contiguous_ok": contig_ok,
            "noncontig_ok": noncontig_ok,
            "max_rel_err_contig": contig_stats["max_rel_err"],
            "max_rel_err_noncontig": noncontig_stats["max_rel_err"],
            "max_abs_err_contig": contig_stats["max_abs_err"],
            "max_abs_err_noncontig": noncontig_stats["max_abs_err"],
            "p99_rel_err_contig": contig_stats["p99_rel_err"],
            "p99_rel_err_noncontig": noncontig_stats["p99_rel_err"],
            "rel_l2_contig": contig_stats["rel_l2"],
            "rel_l2_noncontig": noncontig_stats["rel_l2"],
        }

    except Exception as e:
        return {"pass": False, "error": f"{type(e).__name__}: {e}"}


def run_real_input_validation(

    code: str,
    ref_torch_str: str,
    task_dir: "str | Path | None",
    config: "KernelOptimizationConfig",
) -> dict:
    """Validate kernel with real captured inputs + non-contiguous layouts.

    Returns dict with keys:
        pass                   (bool)
        reason                 (str|None)
        skipped                (bool)     – True if no input_tensors.pt
        contiguous_ok          (bool|None)
        noncontig_ok           (bool|None)
        max_rel_err_contig     (float|None)
        max_rel_err_noncontig  (float|None)
    """
    if not task_dir:
        return {"pass": True, "reason": None, "skipped": True}

    task_dir_str = str(task_dir)
    abs_tol = config.real_input_abs_tol
    if abs_tol is None:
        abs_tol = _default_real_input_abs_tol(config.precision)

    args = (code, ref_torch_str, task_dir_str, config.real_input_rel_tol, abs_tol)

    try:
        ctx = mp.get_context("spawn")
        with ctx.Pool(1) as pool:
            async_result = pool.apply_async(_real_input_validation_worker, (args,))
            result = async_result.get(timeout=config.real_input_validation_timeout)
    except mp.TimeoutError:
        return {
            "pass": False,
            "reason": f"Real-input validation timed out after {config.real_input_validation_timeout}s",
            "skipped": False,
        }
    except Exception as e:
        return {
            "pass": False,
            "reason": f"Real-input validation subprocess crashed: {type(e).__name__}: {e}",
            "skipped": False,
        }

    if result is None:
        return {"pass": False, "reason": "Worker returned None", "skipped": False}

    if result.get("skipped"):
        return {"pass": True, "reason": None, "skipped": True}

    return {
        "pass": result.get("pass", False),
        "reason": result.get("error"),
        "skipped": False,
        "contiguous_ok": result.get("contiguous_ok"),
        "noncontig_ok": result.get("noncontig_ok"),
        "max_rel_err_contig": result.get("max_rel_err_contig"),
        "max_rel_err_noncontig": result.get("max_rel_err_noncontig"),
        "max_abs_err_contig": result.get("max_abs_err_contig"),
        "max_abs_err_noncontig": result.get("max_abs_err_noncontig"),
        "p99_rel_err_contig": result.get("p99_rel_err_contig"),
        "p99_rel_err_noncontig": result.get("p99_rel_err_noncontig"),
        "rel_l2_contig": result.get("rel_l2_contig"),
        "rel_l2_noncontig": result.get("rel_l2_noncontig"),
    }


def _captured_input_perf_worker(args: tuple) -> dict:
    (code, ref_torch_str, task_dir_str, warmup_runs, timed_runs) = args

    try:
        import gc
        import tempfile
        import importlib.util
        from pathlib import Path
        from typing import Any

        import torch

        task_dir_path = Path(task_dir_str)
        captured_path = task_dir_path / "input_tensors.pt"
        state_path = task_dir_path / "module_state.pt"

        if not captured_path.exists():
            return {"pass": True, "skipped": True, "reason": "no input_tensors.pt"}

        raw = torch.load(captured_path, map_location="cpu", weights_only=False)
        structured_call = _load_structured_captured_call(raw)
        if structured_call is None:
            return {"pass": True, "skipped": True, "reason": "captured inputs are flat-only"}

        raw_args, raw_kwargs = structured_call
        raw_kwargs = _normalize_structured_replay_kwargs(raw_kwargs)
        args_template = _move_replay_value_to_cuda(raw_args)
        kwargs_template = _move_replay_value_to_cuda(raw_kwargs)

        def _first_floating_dtype(value: Any):
            if isinstance(value, torch.Tensor):
                return value.dtype if torch.is_floating_point(value) else None
            if isinstance(value, (list, tuple)):
                for item in value:
                    dt = _first_floating_dtype(item)
                    if dt is not None:
                        return dt
                return None
            if isinstance(value, dict):
                for item in value.values():
                    dt = _first_floating_dtype(item)
                    if dt is not None:
                        return dt
                return None
            try:
                attrs = vars(value)
            except TypeError:
                return None
            for item in attrs.values():
                dt = _first_floating_dtype(item)
                if dt is not None:
                    return dt
            return None

        model_eval_dtype = _first_floating_dtype(args_template) or _first_floating_dtype(kwargs_template)

        state_dict_payload = None
        if state_path.exists():
            try:
                raw_state = torch.load(state_path, map_location="cpu", weights_only=False)
                if isinstance(raw_state, dict):
                    state_dict_payload = raw_state
            except Exception:
                pass

        with tempfile.TemporaryDirectory(prefix="llm4llm_cip_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            model_new_path = tmp_path / "model_new_cip.py"
            ref_path = tmp_path / "model_ref_cip.py"
            model_new_path.write_text(code)
            ref_path.write_text(ref_torch_str)

            def _load_module(filepath, name):
                spec = importlib.util.spec_from_file_location(name, filepath)
                if spec is None or spec.loader is None:
                    raise RuntimeError(f"Cannot load {filepath}")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod

            mod_new = _load_module(model_new_path, "_llm4llm_cip_new")
            mod_ref = _load_module(ref_path, "_llm4llm_cip_ref")
            ModelNew = getattr(mod_new, "ModelNew", None)
            ModelRef = _resolve_reference_model_class(mod_ref, prefer_structured=True)
            get_init_inputs_fn = getattr(mod_ref, "get_init_inputs", None)
            repair_module_fn = getattr(mod_ref, "_repair_legacy_module", None)
            if ModelNew is None:
                return {"pass": False, "skipped": False, "reason": "ModelNew not found in code"}
            if ModelRef is None:
                return {"pass": False, "skipped": False, "reason": "Model (reference) not found in ref code"}

            init_inputs = []
            if get_init_inputs_fn is not None:
                try:
                    raw_init = get_init_inputs_fn()
                    init_inputs = list(raw_init) if isinstance(raw_init, (list, tuple)) else [raw_init]
                    init_inputs = [_move_replay_value_to_cuda(x) for x in init_inputs]
                except Exception:
                    init_inputs = []

            model_new = ModelNew(*init_inputs) if init_inputs else ModelNew()
            model_new = model_new.cuda().eval()
            _load_state_dict_compat(model_new, state_dict_payload)
            if callable(repair_module_fn):
                repair_module_fn(model_new)
            if model_eval_dtype is not None:
                model_new = model_new.to(dtype=model_eval_dtype)

            model_ref = ModelRef(*init_inputs) if init_inputs else ModelRef()
            model_ref = model_ref.cuda().eval()
            _load_state_dict_compat(model_ref, state_dict_payload)
            if callable(repair_module_fn):
                repair_module_fn(model_ref)
            if model_eval_dtype is not None:
                model_ref = model_ref.to(dtype=model_eval_dtype)

            def _time_model(model) -> float:
                for _ in range(max(1, warmup_runs)):
                    with torch.no_grad():
                        model(*_clone_replay_value(args_template), **_clone_replay_value(kwargs_template))
                torch.cuda.synchronize()

                elapsed_ms: list[float] = []
                for _ in range(max(1, timed_runs)):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    with torch.no_grad():
                        model(*_clone_replay_value(args_template), **_clone_replay_value(kwargs_template))
                    end.record()
                    torch.cuda.synchronize()
                    elapsed_ms.append(float(start.elapsed_time(end)))
                elapsed_ms.sort()
                return elapsed_ms[len(elapsed_ms) // 2]

            ref_ms = _time_model(model_ref)
            new_ms = _time_model(model_new)
            del model_new, model_ref
            gc.collect()

        return {
            "pass": True,
            "skipped": False,
            "reason": None,
            "baseline_time_ms": ref_ms,
            "kernel_time_ms": new_ms,
            "speedup": (ref_ms / new_ms) if (ref_ms and new_ms and new_ms > 0) else None,
        }
    except Exception as e:
        return {"pass": False, "skipped": False, "reason": f"{type(e).__name__}: {e}"}


def run_captured_input_performance(
    code: str,
    ref_torch_str: str,
    task_dir: "str | Path | None",
    config: "KernelOptimizationConfig",
) -> dict:
    if not task_dir:
        return {"pass": True, "skipped": True, "reason": "no task_dir"}

    args = (code, ref_torch_str, str(task_dir), 2, 5)
    try:
        ctx = mp.get_context("spawn")
        with ctx.Pool(1) as pool:
            async_result = pool.apply_async(_captured_input_perf_worker, (args,))
            result = async_result.get(timeout=config.real_input_validation_timeout)
    except mp.TimeoutError:
        return {
            "pass": False,
            "skipped": False,
            "reason": f"Captured-input replay perf timed out after {config.real_input_validation_timeout}s",
        }
    except Exception as e:
        return {
            "pass": False,
            "skipped": False,
            "reason": f"Captured-input replay perf subprocess crashed: {type(e).__name__}: {e}",
        }

    if result is None:
        return {"pass": False, "skipped": False, "reason": "Worker returned None"}
    return result


def _ensure_import_line(code: str, import_line: str) -> tuple[str, list[str]]:
    applied: list[str] = []
    if import_line in code:
        return code, applied
    lines = code.splitlines()
    insert_idx = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            insert_idx = i + 1
            continue
        break
    lines.insert(insert_idx, import_line)
    applied.append(f"insert {import_line}")
    return "\n".join(lines), applied


def _inject_contiguous_in_forward(code: str) -> tuple[str, list[str]]:
    lines = code.splitlines()
    applied: list[str] = []
    def_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith("def forward("):
            def_idx = i
            break
    if def_idx is None:
        return code, applied

    signature = lines[def_idx].strip()
    match = re.match(r"def forward\(\s*self\s*,\s*(.*?)\s*\)\s*:", signature)
    if not match:
        return code, applied
    raw_args = [a.strip() for a in match.group(1).split(",") if a.strip()]
    arg_names: list[str] = []
    for arg in raw_args:
        if arg.startswith("*"):
            continue
        name = arg.split("=")[0].strip()
        if name:
            arg_names.append(name)

    if not arg_names:
        return code, applied

    existing_contiguous = set()
    for arg in arg_names:
        if f"{arg}.contiguous()" in code or f"{arg} = {arg}.contiguous()" in code:
            existing_contiguous.add(arg)

    inject_lines: list[str] = []
    for arg in arg_names:
        if arg in existing_contiguous:
            continue
        inject_lines.append(f"        if hasattr({arg}, \"contiguous\"):")
        inject_lines.append(f"            {arg} = {arg}.contiguous()")

    if not inject_lines:
        return code, applied

    insert_idx = def_idx + 1
    # Skip blank lines
    while insert_idx < len(lines) and lines[insert_idx].strip() == "":
        insert_idx += 1
    # Skip docstring if present
    if insert_idx < len(lines):
        stripped = lines[insert_idx].lstrip()
        if stripped.startswith('"""') or stripped.startswith("'''"):
            quote = stripped[:3]
            if stripped.count(quote) >= 2 and stripped.rstrip().endswith(quote):
                insert_idx += 1
            else:
                insert_idx += 1
                while insert_idx < len(lines) and quote not in lines[insert_idx]:
                    insert_idx += 1
                if insert_idx < len(lines):
                    insert_idx += 1

    lines[insert_idx:insert_idx] = inject_lines
    applied.append("inject forward contiguous guards")
    return "\n".join(lines), applied


def _attempt_error_auto_fix(
    kernel_code: str,
    error_text: str,
    backend: str,
) -> tuple[str, list[str]] | None:
    if not kernel_code:
        return None
    if _is_shape_mismatch_error(error_text):
        return None

    applied: list[str] = []
    updated = kernel_code

    # Re-apply known API corrections (safe, idempotent).
    corrected = apply_api_corrections(updated, backend=backend, verbose=False)
    if corrected != updated:
        applied.append("apply_api_corrections")
        updated = corrected

    # Check if code uses libdevice functions directly (libdevice.xxx) without import
    # Pattern: uses 'libdevice.tanh' or similar but lacks the import
    # Note: 'tl.extra.libdevice.xxx' pattern does NOT work in Triton, only direct 'libdevice.xxx' works
    libdevice_import = "from triton.language.extra import libdevice"
    uses_libdevice = bool(re.search(r'\blibdevice\.\w+', updated))
    has_libdevice_import = libdevice_import in updated
    if uses_libdevice and not has_libdevice_import:
        updated, added = _ensure_import_line(updated, libdevice_import)
        applied.extend(added)
    if "name 'tl' is not defined" in error_text.lower() and "import triton.language as tl" not in updated:
        updated, added = _ensure_import_line(updated, "import triton.language as tl")
        applied.extend(added)

    if _is_layout_error(error_text):
        updated, added = _inject_contiguous_in_forward(updated)
        applied.extend(added)

    if updated == kernel_code or not applied:
        return None

    return updated, applied


def _should_hint_linear(ref_torch_str: str) -> bool:
    return "nn.Linear" in ref_torch_str or "torch.nn.Linear" in ref_torch_str


def _should_hint_conv_bn_fusion(ref_torch_str: str) -> bool:
    has_conv = "nn.Conv2d" in ref_torch_str or "torch.nn.Conv2d" in ref_torch_str
    has_bn = "nn.BatchNorm2d" in ref_torch_str or "torch.nn.BatchNorm2d" in ref_torch_str
    return has_conv and has_bn


_CONV_BN_FUSION_HINT = """\
## Conv + BatchNorm + Activation Fusion Strategy

This module contains Conv2d followed by BatchNorm2d (and possibly an activation like ReLU).
Write a **single fused Triton kernel** that computes everything in one pass:

### For 1x1 Conv (kernel_size=1, no padding):
- Treat Conv2d as a matrix multiplication: reshape input to (IC, H*W), weight is (OC, IC).
- Use a GEMM-style Triton kernel with `tl.dot` for the inner product.

### For 3x3 Conv (or other spatial convolutions):
- Use an implicit GEMM approach: flatten the (IC, KH, KW) dimension as the K-loop,
  compute input coordinates with padding offsets, accumulate with `tl.dot`.

### BatchNorm as Epilogue (essentially free):
After computing the convolution output accumulator `acc` in registers, apply BN + activation
**before writing to memory**. This costs nothing extra — just register arithmetic:

```python
# Load per-channel BN parameters (loaded once, reused across spatial positions)
mean_v = tl.load(mean_ptr + offs_oc, mask=mask_oc, other=0.0)
var_v  = tl.load(var_ptr  + offs_oc, mask=mask_oc, other=1.0)
gamma  = tl.load(gamma_ptr + offs_oc, mask=mask_oc, other=1.0)
beta   = tl.load(beta_ptr  + offs_oc, mask=mask_oc, other=0.0)
inv_std = tl.math.rsqrt(var_v + eps)
acc = (acc - mean_v[:, None]) * (gamma[:, None] * inv_std[:, None]) + beta[:, None]
acc = tl.maximum(acc, 0.0)   # ReLU (if activation is present)
```

### Key Requirements:
- ModelNew must keep the same `nn.Conv2d` and `nn.BatchNorm2d` sub-modules (same parameter
  and buffer structure) so that weights can be loaded from the original module.
- In `forward`, pass `self.normalization.running_mean`, `self.normalization.running_var`,
  `self.normalization.weight` (gamma), `self.normalization.bias` (beta) directly to the
  fused Triton kernel.
- Use `@triton.autotune` with multiple (BLOCK_M, BLOCK_N, BLOCK_K) configs.
- Do NOT keep Conv2d and BatchNorm2d as separate calls — the whole point is ONE kernel.
"""


_sol_report_cache: dict[str, dict[str, dict[str, Any]]] = {}


def _load_sol_mapping(sol_report_path: str) -> dict[str, dict[str, Any]]:
    if sol_report_path in _sol_report_cache:
        return _sol_report_cache[sol_report_path]
    try:
        data = json.loads(Path(sol_report_path).read_text())
    except Exception:
        _sol_report_cache[sol_report_path] = {}
        return _sol_report_cache[sol_report_path]

    mapping: dict[str, dict[str, Any]] = {}
    for entry in data.get("problems", []) if isinstance(data, dict) else []:
        if not isinstance(entry, dict):
            continue
        name = entry.get("problem_name")
        if name:
            mapping[str(name)] = entry
    _sol_report_cache[sol_report_path] = mapping
    return mapping



def _load_phase_task_metadata(task_dir: str | Path | None) -> dict[str, Any] | None:
    if not task_dir:
        return None
    try:
        meta_path = Path(task_dir) / "meta_data.json"
        if not meta_path.exists():
            return None
        data = json.loads(meta_path.read_text())
        if not isinstance(data, dict):
            return None
        stage_role = str(data.get("stage_role") or "").strip().lower()
        if stage_role not in {"prefill", "decode"}:
            return None
        return data
    except Exception:
        return None



def _load_phase_runtime_hints(task_dir: str | Path | None) -> dict[str, Any]:
    meta = _load_phase_task_metadata(task_dir)
    hints: dict[str, Any] = {}
    if not meta or not task_dir:
        return hints
    try:
        task_path = Path(task_dir)
        inputs_path = task_path / "input_tensors.pt"
        if not inputs_path.exists():
            return hints
        inputs = torch.load(inputs_path, map_location="cpu")
        if not isinstance(inputs, (list, tuple)):
            return hints
        captured = meta.get("captured_input_spec") if isinstance(meta, dict) else None
        if not isinstance(captured, list):
            captured = []
        for idx, entry in enumerate(captured):
            if idx >= len(inputs):
                break
            if not isinstance(entry, dict):
                continue
            role = str(entry.get("role") or entry.get("name") or "").strip().lower()
            tensor = inputs[idx]
            if not isinstance(tensor, torch.Tensor):
                continue
            if "attention_mask" in role:
                hints["has_attention_mask"] = True
                if tensor.numel() > 0 and tensor.is_floating_point() and bool(torch.count_nonzero(tensor).item() == 0):
                    hints["zero_attention_mask"] = True
                    hints["attention_mask_shape"] = list(tensor.shape)
    except Exception:
        return hints
    return hints


def _build_phase_runtime_hint_text(task_dir: str | Path | None) -> str:
    meta = _load_phase_task_metadata(task_dir)
    if not meta:
        return ""
    stage_role = str(meta.get("stage_role") or "").strip().lower()
    hints = _load_phase_runtime_hints(task_dir)
    lines: list[str] = []
    if stage_role == "decode" and hints.get("zero_attention_mask"):
        lines.extend([
            "## Phase Runtime Hints",
            "This decode benchmark bucket uses an all-zero additive attention mask in practice.",
            "Generate code so the decode fast path itself assumes the zero-mask bucket: set `_decode_assume_zero_mask = True` in `__init__` and ensure the no-mask Triton kernel is the main optimized path for this task.",
            "Keep a masked fallback for correctness on other buckets, but do not route this benchmark through per-step zero-mask discovery.",
            "Do NOT call `tl.multiple_of` on loaded tensors such as `q`; only use it on loop indices / pointer-aligned values like `start_n`.",
            "Cache fused qkv weights on the module (for example `self._fused_qkv_weight`) instead of rebuilding them with `torch.cat(...)` every forward.",
            "This decode kernel will later be paired with the prefill fast path in multi-step `generate(use_cache=True)`, so preserve exact cache-update semantics and prioritize stable logits over tiny one-step shortcuts.",
        ])
    elif stage_role == "prefill":
        lines.extend([
            "## Phase Runtime Hints",
            "This prefill kernel will later hand off to decode during multi-step `generate(use_cache=True)`.",
            "During `generate(use_cache=True)`, Hugging Face may still pass an empty cache object on the prefill call.",
            "Do NOT use `past_key_values is None` as the only prefill predicate; treat the empty-cache prefill call as prefill and gate the fast path on sequence length / phase semantics instead.",
            "Preserve exact cache-update, RoPE, dtype, and output-layout semantics so the decode phase sees the same state/layout as eager.",
        ])
    return "\n".join(lines)

def _build_phase_method_only_context(task_dir: str | Path | None) -> str:
    meta = _load_phase_task_metadata(task_dir)
    if not meta:
        return ""

    stage_role = str(meta.get("stage_role") or "").strip().lower()
    original_module_type = str(meta.get("original_module_type") or meta.get("module_name") or "Module")
    template_module_type = str(meta.get("template_module_type") or "")
    method_name = "_forward_prefill_fastpath" if stage_role == "prefill" else "_forward_decode_fastpath"
    seq_rule = "query_len > 1" if stage_role == "prefill" else "query_len == 1"

    dispatch_template = None
    try:
        task_path = Path(task_dir)
        workspace_model_dir = task_path.parents[1]
        if template_module_type:
            candidate = workspace_model_dir / template_module_type / "0" / "dispatch_template.py"
            if candidate.exists():
                dispatch_template = candidate
    except Exception:
        dispatch_template = None

    lines = [
        "## Phase-Specialized Optimization Contract",
        f"This task is ONLY for the `{stage_role}` phase of `{original_module_type}`.",
        f"The system handles runtime dispatch separately and routes `{seq_rule}` into this phase.",
        f"Your primary deliverable is a high-performance `{method_name}(...)` implementation plus any Triton helpers it needs.",
        "These phase-specific constraints and family-skill instructions take precedence over any generic guidance later in the prompt.",
        "Preserve the external forward signature and keep unsupported cases on a strict eager fallback.",
        "Treat the reference snippet as one-shot guidance for fresh generation; do not optimize only small surrounding ops while leaving the attention hot path eager.",
    ]
    if stage_role == "prefill":
        lines.append(
            "In `generate(use_cache=True)`, the prefill call may receive an empty cache object; do not require `past_key_values is None` to enter the prefill fast path."
        )
    if dispatch_template is not None:
        lines.append(f"System dispatch template: `{dispatch_template}`")
    return "\n".join(lines)


def _should_use_fresh_retry_messages(task_dir: str | Path | None) -> bool:
    return _load_phase_task_metadata(task_dir) is not None


_PROMPT_HELPER_MARKER = """# ============================================================
# HELPER FUNCTIONS TO LOAD AND TEST"""


def _compact_phase_extract_source_for_prompt(task_dir: str | Path | None) -> str | None:
    meta = _load_phase_task_metadata(task_dir)
    if not meta or not task_dir:
        return None

    try:
        task_path = Path(task_dir)
        extract_path = task_path / "extract_source.py"
        if not extract_path.exists():
            return None
        text = extract_path.read_text()
    except Exception:
        return None

    if _PROMPT_HELPER_MARKER in text:
        text = text.split(_PROMPT_HELPER_MARKER, 1)[0].rstrip() + "\n"

    # Keep prompt-side reference initialization semantics aligned with the
    # benchmark wrapper. This is especially important for Mamba direct params
    # like A_log/D, where torch.empty(...) can immediately create NaNs.
    text = rewrite_safe_empty_initializers(text)

    config = meta.get("config") if isinstance(meta, dict) else None
    if isinstance(config, dict) and config:
        compact_cfg_keys = [
            "head_dim",
            "num_key_value_groups",
            "scaling",
            "attention_dropout",
            "is_causal",
            "layer_idx",
            "sliding_window",
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "rope_theta",
            "rms_norm_eps",
        ]
        compact_cfg_lines = [
            f"            {json.dumps(key)}: {json.dumps(config[key])},"
            for key in compact_cfg_keys
            if key in config
        ]
        if compact_cfg_lines:
            compact_cfg = (
                "        self.config = type('_Config', (), {\n"
                + "\n".join(compact_cfg_lines)
                + "\n        })()"
            )
            text = re.sub(
                r"(?s)\n\s*self\.config\s*=\s*type\('_Config',\s*\(\),\s*\{.*?\}\)\(\)",
                "\n" + compact_cfg,
                text,
                count=1,
            )

    stage_role = str(meta.get("stage_role") or "").strip().lower()
    header = [
        "### Prompt-Side Compact Reference",
        f"- stage_role: {stage_role}",
        "- This is a prompt-only compacted reference view.",
        "- The on-disk benchmark_case.py used for evaluation remains unchanged.",
    ]
    return "\n".join(header) + "\n\n" + text


def _build_prompt_ref_arch_src(
    ref_torch_str: str,
    task_dir: str | Path | None,
) -> str:
    compact_phase_src = _compact_phase_extract_source_for_prompt(task_dir)
    if compact_phase_src:
        return compact_phase_src
    return ref_torch_str


def _build_phase_wrapper_contract(task_dir: str | Path | None) -> str:
    meta = _load_phase_task_metadata(task_dir)
    if not meta:
        return ""

    captured = meta.get("captured_input_spec") if isinstance(meta, dict) else None
    if not isinstance(captured, list) or not captured:
        return ""

    ordered_names = []
    for idx, entry in enumerate(captured):
        if not isinstance(entry, dict):
            ordered_names.append(f"arg{idx}")
            continue
        name = str(entry.get("name") or f"arg{idx}")
        role = str(entry.get("role") or "arg")
        ordered_names.append(f"{name} ({role})")

    lines = [
        "## Benchmark Wrapper Calling Contract",
        "KernelBench will call `ModelNew(*flat_inputs)` using the flattened captured inputs below.",
        "Your `ModelNew.forward(...)` must be compatible with this flat positional calling convention, or reconstruct kwargs from `*flat_inputs` internally.",
        f"Flattened input order: {', '.join(ordered_names)}",
        "Do not expose only the inner module signature if the benchmark wrapper expects flattened inputs.",
    ]
    return "\n".join(lines)


def _compose_retry_messages(state: KernelOptimizationState, retry_message: str) -> list[tuple[str, str]]:
    if _should_use_fresh_retry_messages(state.get("task_dir")):
        base_prompt = str(state.get("base_prompt") or "").strip()
        msgs: list[tuple[str, str]] = []
        if base_prompt:
            msgs.append(("user", base_prompt))
        msgs.append(("user", retry_message))
        return msgs
    messages = state.get("messages", [])
    return messages + [("user", retry_message)]


def _format_sol_guidance(
    module_name: str,
    baseline_time_ms: float | None,
    config: KernelOptimizationConfig,
) -> str:
    sol_path = config.sol_report_path or os.getenv("KERNELBENCH_SOL_REPORT")
    if not sol_path:
        return ""
    mapping = _load_sol_mapping(sol_path)
    entry = mapping.get(module_name)
    if not entry:
        return ""

    bound = entry.get("bound") or entry.get("roofline_bound") or "unknown"
    ai = entry.get("arithmetic_intensity")
    sol_ms = entry.get("sol_time_ms")
    headroom = entry.get("headroom_pct")
    baseline = baseline_time_ms if baseline_time_ms is not None else entry.get("baseline_time_ms")

    parts: list[str] = []
    parts.append(f"bound={bound}")
    if isinstance(ai, (int, float)):
        parts.append(f"AI={ai:.2f}")
    if isinstance(sol_ms, (int, float)):
        parts.append(f"SOL={sol_ms:.4f}ms")
    if isinstance(baseline, (int, float)):
        parts.append(f"baseline={baseline:.4f}ms")
    if isinstance(headroom, (int, float)):
        parts.append(f"headroom={headroom:.2f}%")

    lines = ["## SOL guidance (rough roofline)"]
    lines.append("- " + ", ".join(parts))
    if bound == "memory":
        lines.append("- Focus: fuse ops / reduce intermediate writes; improve coalescing & reuse.")
    elif bound == "compute":
        lines.append("- Focus: tensor cores (`tl.dot`/TF32 if allowed), tiling, num_warps/stages.")
    return "\n".join(lines)


def _build_phase_compact_base_prompt(
    prompt_ref_arch_src: str,
    module_name: str,
    config: KernelOptimizationConfig,
) -> str:
    precision = (config.precision or "float32").upper()
    lines = [
        f"## Phase Task Reference for {module_name}",
        prompt_ref_arch_src,
        "",
        "## Task",
        "Implement a complete `ModelNew` in Python with Triton helpers as needed.",
        "Preserve the parameter/buffer structure required for `load_state_dict(strict=False)`.",
        "Preserve exact output layout semantics.",
        "Preserve real-input semantics, including cache update behavior, dtype behavior, and fallback behavior.",
        f"Optimize for {precision} precision on the target GPU.",
        "",
        "## Output requirements",
        "Return ONLY complete Python code.",
        "Do NOT include markdown fences, prose, tests, or explanations.",
        "The code must define a fully functional `ModelNew` class.",
    ]
    return "\n".join(lines)


def _build_custom_prompt(
    ref_torch_str: str,
    module_name: str,
    config: KernelOptimizationConfig,
    baseline_time_ms: float | None = None,
    seed_kernel_code: str | None = None,
    task_dir: str | Path | None = None,
) -> str:
    phase_task = _load_phase_task_metadata(task_dir) is not None
    prompt_ref_arch_src = _build_prompt_ref_arch_src(ref_torch_str, task_dir)

    skill_context = ""
    if config.use_family_skills and task_dir:
        try:
            from llm4llm.family_skills import get_skill_prompt_context

            skill_context = get_skill_prompt_context(task_dir=task_dir, backend=config.backend) or ""
            if skill_context:
                print(f"[KernelOpt] Family skill: Added context for {module_name} ({config.backend})")
        except Exception as e:
            print(f"[KernelOpt] Family skill lookup failed: {e}")

    rag_context = ""
    if config.use_rag and not phase_task:
        try:
            from llm4llm.optimizer.rag_retriever import get_rag_context

            rag_context = get_rag_context(module_name, prompt_ref_arch_src, backend=config.backend) or ""
            if rag_context:
                print(f"[KernelOpt] RAG: Added context for {module_name} ({config.backend})")
        except Exception as e:
            print(f"[KernelOpt] RAG failed: {e}")
    elif config.use_rag and phase_task:
        print(f"[KernelOpt] RAG: Skipped generic RAG for phase-specialized task {module_name} ({config.backend})")

    if phase_task:
        custom_prompt = _build_phase_compact_base_prompt(prompt_ref_arch_src, module_name, config)
    else:
        prompts_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts", "prompts.toml")
        custom_prompt = render_prompt_by_option(
            prompts_toml=prompts_path,
            backend=config.backend,
            option=config.prompt_option,
            precision=config.precision,
            include_hardware=config.include_hardware,
            gpu_name=config.hardware_gpu_name,
            context={"ref_arch_src": prompt_ref_arch_src},
        )

    if skill_context:
        custom_prompt = f"{custom_prompt}\n\n{skill_context}"
    if rag_context:
        custom_prompt = f"{custom_prompt}\n\n{rag_context}"

    if not phase_task:
        if _should_hint_linear(ref_torch_str):
            custom_prompt = (
                f"{custom_prompt}\n\nHint: PyTorch nn.Linear uses weight shape [out_features, in_features] "
                "and computes X @ W.T. Ensure your kernel uses the transposed weight (stride swap or explicit "
                "transpose) when implementing GEMM."
            )

        if _should_hint_conv_bn_fusion(ref_torch_str):
            custom_prompt = f"{custom_prompt}\n\n{_CONV_BN_FUSION_HINT}"

        if seed_kernel_code:
            custom_prompt = (
                f"{custom_prompt}\n\nPrevious candidate (for reference, you may improve/fix it):\n"
                f"{seed_kernel_code}"
            )

        if config.use_sol_guidance:
            sol_guidance = _format_sol_guidance(module_name, baseline_time_ms, config)
            if sol_guidance:
                custom_prompt = f"{custom_prompt}\n\n{sol_guidance}"

        if config.prompt_autotune and config.backend == "triton":
            autotune_tips = """
## @triton.autotune Requirements

Your kernel MUST include `@triton.autotune` decorator for automatic performance tuning:

```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 512}, num_warps=8),
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=8, num_stages=3),
    ],
    key=['n_elements'],
)
@triton.jit
def my_kernel(..., BLOCK_SIZE: tl.constexpr):
    ...
```

**IMPORTANT Rules:**
1. BLOCK_SIZE (or BLOCK_M/N/K) must be `tl.constexpr` parameter
2. `key` should be input dimensions that affect optimal config
3. When calling autotuned kernel, do NOT pass BLOCK_SIZE/num_warps/num_stages
4. Define BLOCK_SIZE variable before grid calculation for reference
"""
            custom_prompt = f"{custom_prompt}\n\n{autotune_tips}"

        if config.include_case_study_playbook:
            custom_prompt = f"{custom_prompt}\n\n{KERNELBENCH_SHORT_PLAYBOOK}"

    custom_prompt = f"{custom_prompt}\n\n{FORMAT_CONSTRAINT}"
    return custom_prompt

_GENERIC_ERROR_CLASS_NAMES = {
    "Exception",
    "RuntimeError",
    "ValueError",
    "TypeError",
    "AssertionError",
    "CompilationError",
}


def _normalize_inline_text(text: str) -> str:
    return " ".join(str(text).split()).strip()


def _iter_meaningful_error_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        lowered = line.lower()
        if lowered in {"traceback (most recent call last):", "[full traceback]:"}:
            continue
        if line == "^":
            continue
        if re.match(r"^at\s+\d+:\d+:?$", line, flags=re.IGNORECASE):
            continue
        lines.append(line)
    return lines


def _short_error_text(error_details: str) -> str:
    if not error_details:
        return ""
    for line in _iter_meaningful_error_lines(error_details):
        cleaned = re.sub(
            r"^(Runtime error|Compilation failed|Correctness failed):\s*",
            "",
            line,
            flags=re.IGNORECASE,
        ).strip()
        if cleaned:
            return cleaned[:220]
    return _normalize_inline_text(error_details)[:220]


def _extract_actionable_error(error_details: str, metadata: dict | None) -> str:
    text_candidates: list[str] = []
    if metadata:
        for key in ("runtime_error_traceback", "runtime_error", "compilation_error", "error_message"):
            value = metadata.get(key)
            if value:
                text_candidates.append(str(value))
    if error_details:
        text_candidates.append(str(error_details))

    for text in text_candidates:
        assertion_with_msg = re.search(r"AssertionError\((['\"])(.+?)\1\)", text, flags=re.DOTALL)
        if assertion_with_msg:
            detail = _normalize_inline_text(assertion_with_msg.group(2))
            if detail:
                return f"AssertionError: {detail[:180]}"

    for text in text_candidates:
        for line in _iter_meaningful_error_lines(text):
            match = re.search(r"([A-Za-z_][\w.]*Error)\s*:\s*(.+)", line)
            if not match:
                continue
            error_name = match.group(1).split(".")[-1]
            detail = _normalize_inline_text(match.group(2))
            if not detail or detail.lower() in {"unknown", "none"}:
                continue
            if re.match(r"^at\s+\d+:\d+:?$", detail, flags=re.IGNORECASE):
                continue
            return f"{error_name}: {detail[:170]}"

    for text in text_candidates:
        short = _short_error_text(text)
        if short:
            return short
    return ""


def _collect_hints(error_details: str, metadata: dict | None, backend: str) -> list[str]:
    hints: list[str] = []
    text_parts = [str(error_details or "")]
    if metadata:
        for key in ("runtime_error", "compilation_error", "correctness_issue"):
            value = metadata.get(key)
            if value:
                text_parts.append(str(value))
    text = "\n".join(text_parts).lower()
    if "output format violation" in text:
        hints.append("Return ONLY python code with class ModelNew, no markdown.")
        
    if backend == "triton":
        if "tl.math.max" in text:
            hints.append("Use tl.maximum instead of tl.math.max.")
        if "tl.math.min" in text:
            hints.append("Use tl.minimum instead of tl.math.min.")
        if "tl.math.tanh" in text or "tl.tanh" in text or "tl.extra.libdevice" in text:
            hints.append("Use libdevice.tanh for tanh (with 'from triton.language.extra import libdevice').")
        # sigmoid and softmax are in triton.language.standard, not triton.language.math
        if "tl.math.sigmoid" in text or "'sigmoid'" in text:
            hints.append("Use tl.sigmoid (from triton.language.standard), not tl.math.sigmoid.")
        if "tl.math.softmax" in text or "'softmax'" in text:
            hints.append("Use tl.softmax (from triton.language.standard), not tl.math.softmax.")
        # Deprecated tl.extra.cuda.libdevice pattern
        if "tl.extra.cuda.libdevice" in text or "tl.extra.cuda" in text:
            hints.append("Use 'from triton.language.extra import libdevice' then call libdevice.xxx directly, not tl.extra.cuda.libdevice.xxx.")
        # libdevice functions only support float32/float64, not float16/bfloat16
        if "keyerror" in text and ("float16" in text or "bfloat16" in text):
            hints.append(
                "libdevice functions (tanh, erf, etc.) only support float32/float64. "
                "Cast inputs to float32 first: x_fp32 = x.to(tl.float32), then call libdevice.tanh(x_fp32), "
                "then cast back: result.to(x.dtype)."
            )
        if "cannot call @triton.jit'd outside of the scope of a kernel" in text:
            hints.append("Do not call Triton kernels as python functions; use launch syntax kernel[grid](...).")
        if "tl.assume" in text and "pointer" in text:
            hints.append("Use tl.multiple_of(ptr, alignment) instead of ptr % alignment.")
        if "conflicting meta-parameters" in text and "block_size" in text:
            hints.append("Do not re-define BLOCK_SIZE when using @triton.autotune.")
            
    if "shape mismatch" in text or "size mismatch" in text:
        hints.append("Re-check output shape and weight transpose semantics for matmul/linear.")
    if "loop-carried variable" in text and "type stays consistent" in text:
        hints.append("Keep loop-carried accumulators type-consistent; avoid assigning tensor values to scalar accumulators.")
    if metadata:
        runtime_name = str(metadata.get("runtime_error_name") or "").strip()
        runtime_detail = str(metadata.get("runtime_error") or "").strip()
        if runtime_name and not runtime_detail:
            short_name = runtime_name.split(".")[-1]
            if short_name not in _GENERIC_ERROR_CLASS_NAMES:
                hints.append(f"Runtime error: {runtime_name}")

        compilation_name = str(metadata.get("compilation_error_name") or "").strip()
        compilation_detail = str(metadata.get("compilation_error") or "").strip()
        if compilation_name and not compilation_detail:
            short_name = compilation_name.split(".")[-1]
            if short_name not in _GENERIC_ERROR_CLASS_NAMES:
                hints.append(f"Compilation error: {compilation_name}")
    return hints


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _most_common(items: list[str]) -> str | None:
    counts: dict[str, int] = {}
    best: str | None = None
    for item in items:
        if not item:
            continue
        counts[item] = counts.get(item, 0) + 1
        if best is None or counts[item] > counts.get(best, 0):
            best = item
    return best


def _candidate_passes_validation(cand: dict[str, Any], config: KernelOptimizationConfig) -> bool:
    if not (bool(cand.get("compiled")) and bool(cand.get("correctness"))):
        return False
    if config.runtime_safety_gate and cand.get("runtime_safety_pass") is False:
        return False
    if config.real_input_validation and cand.get("real_input_validation_pass") is False:
        return False
    return True


def _candidate_effective_kernel_time_ms(cand: dict[str, Any] | None) -> float | None:
    if not isinstance(cand, dict):
        return None
    for key in ("captured_input_kernel_time_ms", "kernel_time_ms"):
        value = cand.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return None


def _candidate_effective_baseline_time_ms(cand: dict[str, Any] | None) -> float | None:
    if not isinstance(cand, dict):
        return None
    for key in ("captured_input_baseline_time_ms", "baseline_time_ms"):
        value = cand.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return None


def _candidate_effective_speedup(cand: dict[str, Any] | None) -> float | None:
    if not isinstance(cand, dict):
        return None
    for key in ("captured_input_speedup", "speedup"):
        value = cand.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return None


def _resolve_microbenchmark_baseline_time_ms(state: dict[str, Any]) -> float | None:
    for key in ("microbenchmark_baseline_time_ms", "baseline_time_ms"):
        value = state.get(key)
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return None


def _emit_verified_candidate_perf_logs(
    *,
    captured_input_perf: dict[str, Any] | None,
    kernel_time_ms: float | None,
    microbenchmark_baseline_time_ms: float | None,
    speedup: float | None,
) -> None:
    perf = captured_input_perf or {}
    if perf.get("pass") and not perf.get("skipped") and perf.get("kernel_time_ms"):
        cip_ms = perf.get("kernel_time_ms")
        cip_base = perf.get("baseline_time_ms")
        cip_speedup = perf.get("speedup")
        print(
            f"[KernelOpt] ✓ Captured-input replay perf: {cip_ms:.3f} ms "
            f"(baseline: {cip_base:.3f} ms, speedup: {cip_speedup:.2f}x)"
        )
        return

    if perf.get("skipped") and perf.get("reason") == "no task_dir":
        if kernel_time_ms and microbenchmark_baseline_time_ms and speedup is not None:
            print(
                f"[KernelOpt] Microbenchmark perf: {kernel_time_ms:.3f} ms "
                f"(baseline: {microbenchmark_baseline_time_ms:.3f} ms, speedup: {speedup:.2f}x)"
            )
        return

    if perf.get("skipped"):
        print(f"[KernelOpt] ⊘ Captured-input replay perf skipped ({perf.get('reason')})")
    else:
        print(f"[KernelOpt] ⊘ Captured-input replay perf unavailable: {perf.get('reason')}")

    if kernel_time_ms and microbenchmark_baseline_time_ms and speedup is not None:
        print(
            f"[KernelOpt] Microbenchmark perf: {kernel_time_ms:.3f} ms "
            f"(baseline: {microbenchmark_baseline_time_ms:.3f} ms, speedup: {speedup:.2f}x)"
        )


def _select_best_validated_candidate(
    candidates: list[dict[str, Any]],
    config: KernelOptimizationConfig,
) -> dict[str, Any] | None:
    best_candidate: dict[str, Any] | None = None
    for cand in candidates:
        if not _candidate_passes_validation(cand, config):
            continue
        if best_candidate is None:
            best_candidate = cand
            continue

        cand_time = _candidate_effective_kernel_time_ms(cand)
        best_time = _candidate_effective_kernel_time_ms(best_candidate)
        if cand_time is not None and best_time is not None:
            if cand_time < best_time:
                best_candidate = cand
                continue
            if cand_time > best_time:
                continue
        elif cand_time is not None:
            best_candidate = cand
            continue
        elif best_time is not None:
            continue

        cand_speedup = _candidate_effective_speedup(cand)
        best_speedup = _candidate_effective_speedup(best_candidate)
        if cand_speedup is not None and best_speedup is not None:
            if cand_speedup > best_speedup:
                best_candidate = cand
                continue
            if cand_speedup < best_speedup:
                continue
        elif cand_speedup is not None:
            best_candidate = cand
            continue

        cand_raw_time = cand.get("kernel_time_ms")
        best_raw_time = best_candidate.get("kernel_time_ms")
        if isinstance(cand_raw_time, (int, float)) and isinstance(best_raw_time, (int, float)) and cand_raw_time < best_raw_time:
            best_candidate = cand

    return best_candidate


def _build_restart_candidate_snapshot(
    cand: dict[str, Any],
    config: KernelOptimizationConfig,
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "iteration": cand.get("iteration"),
        "compiled": bool(cand.get("compiled")),
        "correctness": bool(cand.get("correctness")),
        "validated": _candidate_passes_validation(cand, config),
    }
    speedup = cand.get("speedup")
    if isinstance(speedup, (int, float)):
        snapshot["speedup"] = round(float(speedup), 4)
    kernel_time_ms = cand.get("kernel_time_ms")
    if isinstance(kernel_time_ms, (int, float)):
        snapshot["kernel_time_ms"] = round(float(kernel_time_ms), 4)
    captured_kernel_time_ms = cand.get("captured_input_kernel_time_ms")
    if isinstance(captured_kernel_time_ms, (int, float)):
        snapshot["captured_input_kernel_time_ms"] = round(float(captured_kernel_time_ms), 4)
    metadata = cand.get("metadata")
    meta_dict = metadata if isinstance(metadata, dict) else None
    actionable = _extract_actionable_error(str(cand.get("error_details") or ""), meta_dict)
    if actionable:
        snapshot["failure"] = actionable

    applied_api = cand.get("api_corrections_applied")
    if isinstance(applied_api, (list, tuple)):
        cleaned = [_normalize_inline_text(str(x))[:120] for x in applied_api if str(x).strip()]
        if cleaned:
            snapshot["api_corrections_applied"] = cleaned[:5]

    if meta_dict:
        auto_fix = meta_dict.get("auto_fix")
        if isinstance(auto_fix, (list, tuple)):
            cleaned_fix = [_normalize_inline_text(str(x))[:120] for x in auto_fix if str(x).strip()]
            if cleaned_fix:
                snapshot["auto_fix"] = cleaned_fix[:5]

    return snapshot


def _build_reflection_evidence(
    state: KernelOptimizationState,
    config: KernelOptimizationConfig,
) -> dict[str, Any]:
    candidates = list(state.get("candidates") or [])
    recent_n = int(config.experience_recent_candidates or 0)
    recent = candidates[-recent_n:] if recent_n > 0 else candidates

    failed_recent = [
        _build_restart_candidate_snapshot(cand, config)
        for cand in recent
        if not _candidate_passes_validation(cand, config)
    ]
    validated_recent = [
        _build_restart_candidate_snapshot(cand, config)
        for cand in recent
        if _candidate_passes_validation(cand, config)
    ]

    best_candidate = _select_best_validated_candidate(candidates, config)

    return {
        "best_kernel_time_ms": state.get("best_kernel_time_ms"),
        "baseline_time_ms": state.get("baseline_time_ms"),
        "best_speedup": state.get("best_speedup"),
        "best_candidate": _build_restart_candidate_snapshot(best_candidate, config) if best_candidate else {},
        "validated_recent": validated_recent[-3:],
        "failed_recent": failed_recent[-5:],
    }


def _trim_restart_bullets(
    bullets: list[str],
    max_bullets: int,
    max_chars: int,
) -> list[str]:
    trimmed: list[str] = []
    total_len = 0
    for bullet in _dedupe_keep_order([b.strip() for b in bullets if b and b.strip()]):
        if len(trimmed) >= max_bullets:
            break
        add_len = len(bullet) + 3  # "- " + "\n"
        if trimmed and total_len + add_len > max_chars:
            break
        trimmed.append(bullet)
        total_len += add_len
    return trimmed


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item)
                continue
            if isinstance(item, dict):
                item_type = str(item.get("type") or "").lower()
                if item_type in {"reasoning", "thinking", "analysis"}:
                    continue
                for key in ("text", "output_text", "content"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        parts.append(value)
                        break
                continue
            text_attr = getattr(item, "text", None)
            if isinstance(text_attr, str) and text_attr.strip():
                parts.append(text_attr)
        if parts:
            return "\n".join(parts)
    return str(content or "")


def _strip_thinking_sections(text: str) -> str:
    cleaned = str(text or "")
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<thinking>.*?</thinking>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<thinking>.*$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    return cleaned.strip()


def _is_meta_reasoning_note(note: str) -> bool:
    lowered = note.strip().lower()
    if not lowered:
        return True
    if any(token in lowered for token in ("<think", "</think>", "<thinking", "</thinking>")):
        return True
    if "output format: return only the complete python code" in lowered:
        return True
    if "no explanations, no markdown fences" in lowered:
        return True
    if lowered.startswith(("we need to ", "i need to ", "let's ", "let me ", "i should ")):
        return True
    if re.search(r'^file\s+"[^"]+",\s*line\s+\d+,\s*in\s+\w+', note.strip(), flags=re.IGNORECASE):
        return True
    if "run_and_check_correctness" in lowered and "line " in lowered and "file " in lowered:
        return True
    if lowered.startswith(("latest failure:", "common failure:")):
        detail = note.split(":", 1)[1].strip() if ":" in note else ""
        if re.search(r'^file\s+"[^"]+",\s*line\s+\d+', detail, flags=re.IGNORECASE):
            return True
    return False


def _parse_restart_summary_response(content: Any, max_bullets: int, max_chars: int) -> list[str]:
    raw = _strip_thinking_sections(_extract_message_text(content))
    if not raw:
        return []

    extracted: list[str] = []
    json_candidates = [raw]
    fenced_blocks = re.findall(r"```(?:json)?\s*(.*?)```", raw, flags=re.IGNORECASE | re.DOTALL)
    json_candidates.extend([block.strip() for block in fenced_blocks if block.strip()])

    for candidate in json_candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                notes = parsed.get("notes")
                if isinstance(notes, list):
                    extracted = [str(x).strip() for x in notes if str(x).strip()]
                    break
            elif isinstance(parsed, list):
                extracted = [str(x).strip() for x in parsed if str(x).strip()]
                break
        except Exception:
            continue

    if not extracted:
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if not re.match(r"^([-*•]|\d+\.)\s+", stripped):
                continue
            cleaned = re.sub(r"^\s*[-*•]\s*", "", stripped)
            cleaned = re.sub(r"^\s*\d+\.\s*", "", cleaned)
            cleaned = cleaned.strip()
            if cleaned:
                extracted.append(cleaned)

    sanitized: list[str] = []
    for note in extracted:
        normalized = _normalize_inline_text(note)
        if _is_meta_reasoning_note(normalized):
            continue
        sanitized.append(normalized)

    return _trim_restart_bullets(sanitized, max_bullets=max_bullets, max_chars=max_chars)


def _has_actionable_restart_bullet(bullets: list[str]) -> bool:
    for bullet in bullets:
        lowered = bullet.strip().lower()
        if not lowered:
            continue
        if lowered.startswith("best so far:"):
            continue
        if _is_meta_reasoning_note(bullet):
            continue
        return True
    return False


def _build_restart_experience_bullets_heuristic(
    state: KernelOptimizationState,
    config: KernelOptimizationConfig,
) -> list[str]:
    candidates = list(state.get("candidates") or [])
    recent_n = int(config.experience_recent_candidates or 0)
    recent = candidates[-recent_n:] if recent_n > 0 else candidates

    errors: list[str] = []
    hints: list[str] = []
    for cand in recent:
        if bool(cand.get("compiled")) and bool(cand.get("correctness")):
            continue
        metadata = cand.get("metadata")
        meta_dict = metadata if isinstance(metadata, dict) else None
        err = str(cand.get("error_details") or "")

        actionable_error = _extract_actionable_error(err, meta_dict)
        if actionable_error:
            errors.append(actionable_error)
        elif err:
            errors.append(_short_error_text(err))
        hints.extend(_collect_hints(err, meta_dict, config.backend))

        applied_api = cand.get("api_corrections_applied")
        if isinstance(applied_api, (list, tuple)):
            cleaned = [_normalize_inline_text(str(x))[:90] for x in applied_api if str(x).strip()]
            if cleaned:
                hints.append(f"API corrections were applied post-generation: {', '.join(cleaned[:3])}.")

        if meta_dict:
            auto_fix = meta_dict.get("auto_fix")
            if isinstance(auto_fix, (list, tuple)):
                cleaned_fix = [_normalize_inline_text(str(x))[:90] for x in auto_fix if str(x).strip()]
                if cleaned_fix:
                    hints.append(f"Auto-fix applied: {', '.join(cleaned_fix[:3])}.")

    bullets: list[str] = []
    best_time = state.get("best_kernel_time_ms")
    baseline = state.get("baseline_time_ms")
    if isinstance(best_time, (int, float)) and best_time > 0:
        if isinstance(baseline, (int, float)) and baseline > 0:
            bullets.append(f"Best so far: {best_time:.3f} ms ({baseline / best_time:.2f}x).")
        else:
            bullets.append(f"Best so far: {best_time:.3f} ms.")

    latest_error = errors[-1] if errors else None
    if latest_error:
        bullets.append(f"Latest failure: {latest_error}")

    common_error = _most_common(errors)
    if common_error and common_error != latest_error and errors.count(common_error) > 1:
        bullets.append(f"Common failure: {common_error}")

    bullets.extend(_dedupe_keep_order(hints))
    if not bullets:
        bullets.append("Try a different fusion/parallelization strategy; don't repeat the last approach.")

    max_bullets = max(1, int(config.experience_max_bullets))
    max_chars = max(80, int(config.experience_max_chars))
    return _trim_restart_bullets(bullets, max_bullets=max_bullets, max_chars=max_chars)


def _build_restart_experience_bullets_with_llm(
    state: KernelOptimizationState,
    config: KernelOptimizationConfig,
    heuristic_bullets: list[str],
) -> list[str]:
    llm = get_restart_summary_llm(config)
    if llm is None:
        return []

    max_bullets = max(1, int(config.experience_max_bullets))
    max_chars = max(80, int(config.experience_max_chars))
    reflection_evidence = _build_reflection_evidence(state, config)
    payload = {
        "purpose": "Short notes for next kernel generation to avoid repeating mistakes.",
        **reflection_evidence,
        "heuristic_hints": heuristic_bullets,
    }
    system_prompt = (
        "You summarize kernel optimization failures into short notes for the next generation step.\n"
        "Goal: prevent repeating mistakes.\n"
        f"Keep notes as short as possible; at most {max_bullets} bullets.\n"
        "Prioritize concrete latest root causes and actionable constraints.\n"
        "If api_corrections/auto_fix were applied, mention them so the generator knows.\n"
        "Do not output generic labels without detail.\n"
        "Output only bullet lines that start with '- '."
    )
    user_prompt = json.dumps(payload, ensure_ascii=False, indent=2)

    try:
        response = llm.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
    except Exception as e:
        print(f"[KernelOpt] Restart summary LLM failed, fallback to heuristic: {type(e).__name__}: {e}")
        return []

    response_content = getattr(response, "content", response)
    return _parse_restart_summary_response(response_content, max_bullets=max_bullets, max_chars=max_chars)


def _build_restart_experience_bullets(
    state: KernelOptimizationState,
    config: KernelOptimizationConfig,
) -> list[str]:
    heuristic_bullets = _build_restart_experience_bullets_heuristic(state, config)
    if not config.use_llm_restart_summary:
        return heuristic_bullets

    llm_bullets = _build_restart_experience_bullets_with_llm(state, config, heuristic_bullets)
    if not llm_bullets:
        return heuristic_bullets
    if not _has_actionable_restart_bullet(llm_bullets):
        return heuristic_bullets
    return llm_bullets


# =============================================================================
# Workflow Nodes
# =============================================================================


def _is_transient_llm_error(exc: Exception) -> bool:
    transient_types = tuple(
        cls for cls in (OpenAIAPIConnectionError, OpenAIAPITimeoutError, OpenAIInternalServerError) if cls is not None
    )
    if transient_types and isinstance(exc, transient_types):
        return True

    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code >= 500:
        return True

    lower_msg = str(exc).lower()
    type_name = type(exc).__name__.lower()
    if "apiconnectionerror" in type_name or "apitimeouterror" in type_name or "internalservererror" in type_name:
        return True
    transient_message_fragments = (
        "connection error",
        "timed out",
        "timeout",
        "peer closed",
        "incomplete chunked read",
        "chunked read",
        "remote protocol error",
        "server disconnected",
        "connection reset",
    )
    if any(fragment in lower_msg for fragment in transient_message_fragments):
        return True

    cur = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if _is_transient_llm_error(cur):
            return True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False


def _iter_exception_chain(exc: Exception):
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)


def _get_llm_error_status_code(exc: Exception) -> int | None:
    for cur in _iter_exception_chain(exc):
        status_code = getattr(cur, "status_code", None)
        if isinstance(status_code, int):
            return status_code

        match = re.search(r"error code:\s*(\d{3})", str(cur), flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _is_fatal_llm_client_error(exc: Exception) -> bool:
    status_code = _get_llm_error_status_code(exc)
    if status_code in {400, 401, 402, 403, 404}:
        return True

    fatal_type_names = {
        "badrequesterror",
        "authenticationerror",
        "permissiondeniederror",
        "paymentrequirederror",
        "notfounderror",
    }
    return any(type(cur).__name__.lower() in fatal_type_names for cur in _iter_exception_chain(exc))


def create_generate_node(config: KernelOptimizationConfig) -> Callable[[KernelOptimizationState], KernelOptimizationState]:
    """Create the generate node function."""
    
    def generate(state: KernelOptimizationState) -> KernelOptimizationState:
        """Generate kernel code using LLM."""
        iteration = state.get("iterations", 0) + 1
        module_name = state.get("module_name", "Module")
        print(
            f"[KernelOpt] [{module_name}] Generating {config.backend} kernel (iteration {iteration})..."
        )
        llm = get_llm(config)
        messages = state.get("messages", [])
        
        # Build message list for LLM
        llm_messages = []
        llm_messages_snapshot: list[dict[str, str]] = []
        for role, content in messages:
            if role == "user":
                llm_messages.append(HumanMessage(content=content))
                llm_messages_snapshot.append({"role": "user", "content": str(content)})
            elif role == "assistant":
                llm_messages.append(AIMessage(content=content))
                llm_messages_snapshot.append({"role": "assistant", "content": str(content)})
            elif role == "system":
                llm_messages.append(SystemMessage(content=content))
                llm_messages_snapshot.append({"role": "system", "content": str(content)})
        
        # Invoke LLM with error handling
        attempt = 0
        max_connection_retries = 5
        max_empty_response_retries = 5
        max_json_retries = 3
        while True:
            try:
                response = llm.invoke(llm_messages)
                response_content = getattr(response, "content", response)
                if response_content is None:
                    response_content = ""
                if not isinstance(response_content, str):
                    response_content = str(response_content)
                if not response_content.strip():
                    attempt += 1
                    if attempt < max_empty_response_retries:
                        wait_s = 5
                        print(
                            f"[KernelOpt] [{module_name}] Provider returned empty content. "
                            f"Sleeping {wait_s}s then retrying (attempt {attempt}/{max_empty_response_retries})..."
                        )
                        time.sleep(wait_s)
                        continue
                    print(
                        f"[KernelOpt] [{module_name}] Provider returned empty content "
                        f"after {attempt} attempts; recording a format retry without adding an empty assistant turn."
                    )
                    return {
                        **state,
                        "generation": "",
                        "messages": messages,
                        "iterations": iteration,
                        "last_api_corrections": [],
                        "last_llm_messages": llm_messages_snapshot,
                    }
                break
            except Exception as e:
                attempt += 1
                error_str = str(e)

                # Simple retry for 429 rate limits (e.g., TPM exceeded). Sleep then retry.
                is_429 = "Error code: 429" in error_str
                if not is_429:
                    cur = e
                    seen: set[int] = set()
                    while cur is not None and id(cur) not in seen:
                        seen.add(id(cur))
                        if getattr(cur, "status_code", None) == 429:
                            is_429 = True
                            break
                        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)

                if is_429:
                    wait_s = 60
                    print(
                        f"[KernelOpt] [{module_name}] Rate limited (429). "
                        f"Sleeping {wait_s}s then retrying (attempt {attempt})..."
                    )
                    time.sleep(wait_s)
                    continue

                if _is_transient_llm_error(e):
                    if attempt < max_connection_retries:
                        wait_s = min(5 * attempt, 30)
                        print(
                            f"[KernelOpt] [{module_name}] Transient LLM connection/server error. "
                            f"Sleeping {wait_s}s then retrying (attempt {attempt}/{max_connection_retries})..."
                        )
                        time.sleep(wait_s)
                        continue

                # Treat malformed/empty provider JSON as transient and retry a few times.
                is_json_decode = (
                    "JSONDecodeError" in str(type(e).__name__)
                    or "jsondecodeerror" in error_str.lower()
                    or "expecting value" in error_str.lower()
                )
                if is_json_decode:
                    if attempt < max_json_retries:
                        wait_s = 5
                        print(
                            f"[KernelOpt] [{module_name}] Provider returned malformed JSON. "
                            f"Sleeping {wait_s}s then retrying (attempt {attempt}/{max_json_retries})..."
                        )
                        time.sleep(wait_s)
                        continue
                    print(f"[KernelOpt] [{module_name}] Fatal error: repeated malformed provider JSON")
                    return {
                        **state,
                        "fatal_error": True,
                        "fatal_error_message": f"Malformed provider JSON after {attempt} attempts: {error_str[:500]}",
                        "route": "end",
                    }

                if _is_fatal_llm_client_error(e):
                    status_code = _get_llm_error_status_code(e)
                    status_label = status_code if status_code is not None else type(e).__name__
                    print(f"[KernelOpt] [{module_name}] Fatal error: OpenAI/provider {status_label} error detected")
                    print(f"[KernelOpt] [{module_name}] Error: {error_str[:200]}")
                    print(f"[KernelOpt] [{module_name}] Stopping generation to prevent further API waste")

                    return {
                        **state,
                        "fatal_error": True,
                        "fatal_error_message": f"OpenAI/provider {status_label} error: {error_str[:500]}",
                        "route": "end",
                    }

                # Re-raise other errors
                raise
        
        # Extract code using KernelBench utility
        if KERNELBENCH_AVAILABLE:
            kernel_code = extract_first_code(response_content, ["python", "cpp"])
        else:
            kernel_code = response_content
        
        if kernel_code is None:
            kernel_code = response_content
            
        # Fix for Gemini occasionally regurgitating the prompt at the end of the output
        if isinstance(kernel_code, str):
            if "[instruction]" in kernel_code:
                kernel_code = kernel_code.split("[instruction]")[0].strip()
            if "Optimize the architecture named Model" in kernel_code:
                # In case it doesn't prepend [instruction] but still regurgitates this specific instruction
                # We only want to split if it's clearly at the end (after Python code) 
                # but splitting is safe here since this string shouldn't appear in valid kernel code.
                kernel_code = kernel_code.split("Optimize the architecture named Model")[0].strip()
        
        # Apply API corrections (post-processing)
        applied_api_corrections: list[str] = []
        if config.use_api_corrections:
            corrected = apply_api_corrections(
                kernel_code,
                backend=config.backend,
                verbose=config.verbose,
                return_applied=True,
            )
            if isinstance(corrected, tuple):
                kernel_code, applied_api_corrections = corrected
            else:
                kernel_code = corrected
        
        # Update state
        new_messages = messages + [("assistant", response_content)]
        
        return {
            **state,
            "generation": kernel_code,
            "messages": new_messages,
            "iterations": iteration,
            "last_api_corrections": applied_api_corrections,
            "last_llm_messages": llm_messages_snapshot,
        }
    
    return generate


def create_verify_node(config: KernelOptimizationConfig) -> Callable[[KernelOptimizationState], KernelOptimizationState]:
    """Create the verification node using KernelBench eval."""
    
    def verify(state: KernelOptimizationState) -> KernelOptimizationState:
        """Verify generated kernel against PyTorch reference using KernelBench."""
        module_name = state.get("module_name", "Module")
        if state.get("fatal_error"):
            print(f"[KernelOpt] [{module_name}] Skipping verification after fatal generation error.")
            return {**state, "route": "end"}

        print(f"[KernelOpt] [{module_name}] Verifying kernel correctness...")
        no_improve_iters = int(state.get("no_improve_iters") or 0)
        applied_api_corrections = [
            str(item) for item in (state.get("last_api_corrections") or []) if str(item).strip()
        ]
        llm_messages_snapshot = _make_json_safe(state.get("last_llm_messages") or [])
        
        if not KERNELBENCH_AVAILABLE:
            print("[KernelOpt] Warning: KernelBench not available, skipping verification")
            return {
                **state,
                "compiled": False,
                "correctness": False,
                "error": "yes",
                "error_details": "KernelBench not available for verification",
                "no_improve_iters": no_improve_iters + 1,
            }
        
        kernel_code = state.get("generation", "")
        ref_torch_str = state.get("ref_torch_str", "")
        _micro = state.get("microbenchmark_baseline_time_ms")
        microbenchmark_baseline_time_ms = float(_micro) if isinstance(_micro, (int, float)) and _micro > 0 else None
        baseline_time_ms = state.get("baseline_time_ms")
        task_dir = state.get("task_dir")
        prepared_kernel_code = kernel_code
        eval_kernel_code = _inject_flattened_forward_adapter(prepared_kernel_code, ref_torch_str)
        eval_kernel_code = _inject_primary_output_wrapper(eval_kernel_code)
        eval_ref_torch_str = _inject_primary_output_wrapper(ref_torch_str, class_names=("Model",))

        def _fail_fast_format(error_details: str) -> KernelOptimizationState:
            candidates = list(state.get("candidates", []))
            candidates.append(
                {
                    "iteration": state.get("iterations", 0),
                    "backend": config.backend,
                    "precision": config.precision,
                    "compiled": False,
                    "correctness": False,
                    "kernel_time_ms": None,
                    "baseline_time_ms": microbenchmark_baseline_time_ms,
                    "speedup": None,
                    "metadata": {"format_violation": True},
                    "kernel_runtime_stats": None,
                    "ref_runtime_stats": None,
                    "error_details": error_details,
                    "kernel_code": prepared_kernel_code,
                    "api_corrections_applied": applied_api_corrections,
                    "llm_messages": llm_messages_snapshot,
                }
            )
            return {
                **state,
                "compiled": False,
                "correctness": False,
                "error": "yes",
                "error_details": error_details,
                "candidates": candidates,
                "no_improve_iters": no_improve_iters + 1,
            }

        # Fast-path: the LLM sometimes outputs explanations instead of code.
        # Avoid wasting an eval attempt on obviously invalid Python.
        if not isinstance(kernel_code, str) or not kernel_code.strip():
            return _fail_fast_format("Output format violation: empty output (expected python code).")
        if "class ModelNew" not in kernel_code:
            first_line = kernel_code.strip().splitlines()[0] if kernel_code.strip() else ""
            return _fail_fast_format(
                f"Output format violation: missing `class ModelNew` (first line: {first_line!r})."
            )
        try:
            ast.parse(kernel_code)
        except SyntaxError as e:
            return _fail_fast_format(
                f"Output format violation: invalid python syntax ({e.msg} at line {e.lineno})."
            )
        
        def _run_eval(code: str) -> KernelExecResult | None:
            """Run kernel evaluation, optionally in isolated subprocess."""
            
            if config.use_isolated_eval:
                # Run in isolated subprocess to prevent CUDA context corruption
                config_dict = {
                    "precision": config.precision,
                    "verbose": config.verbose,
                    "measure_performance": config.measure_performance,
                    "num_correct_trials": config.num_correct_trials,
                    "num_perf_trials": config.num_perf_trials,
                    "backend": config.backend,
                    "check_for_excessive_speedup": baseline_time_ms is None,
                    "warm_cache": config.warm_cache,
                }
                
                try:
                    ctx = mp.get_context("spawn")
                    with ctx.Pool(1) as pool:
                        async_result = pool.apply_async(
                            _subprocess_eval_worker,
                            ((eval_kernel_code, eval_ref_torch_str, config_dict),)
                        )
                        result_dict = async_result.get(timeout=config.eval_timeout)
                except mp.TimeoutError:
                    print(f"[KernelOpt] Subprocess eval timed out after {config.eval_timeout}s")
                    return None
                except Exception as e:
                    # Subprocess crashed (likely CUDA error) - this is the isolation working!
                    print(f"[KernelOpt] Subprocess eval failed (CUDA isolated): {type(e).__name__}: {e}")
                    return None
                
                if result_dict is None:
                    return None
                
                # Check if subprocess returned an error
                if result_dict.get("error"):
                    print(f"[KernelOpt] Subprocess error: {result_dict.get('error_type')}: {result_dict.get('error_message')}")
                    # Create a failed result
                    return KernelExecResult(
                        compiled=False,
                        correctness=False,
                        metadata={
                            "subprocess_error": True,
                            "error_type": result_dict.get("error_type"),
                            "error_message": result_dict.get("error_message"),
                        },
                    )
                
                # Convert dict back to KernelExecResult
                return KernelExecResult(
                    compiled=result_dict.get("compiled", False),
                    correctness=result_dict.get("correctness", False),
                    runtime=result_dict.get("runtime", -1.0),
                    runtime_stats=result_dict.get("runtime_stats", {}),
                    ref_runtime=result_dict.get("ref_runtime", -1.0),
                    ref_runtime_stats=result_dict.get("ref_runtime_stats", {}),
                    metadata=result_dict.get("metadata", {}),
                )
            
            else:
                # Original in-process eval (not isolated)
                if config.warm_cache:
                    import src.timing as _timing_mod
                    _timing_mod.clear_l2_cache = lambda device="cuda": None

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                precision_map = {
                    "fp32": torch.float32,
                    "fp16": torch.float16,
                    "bf16": torch.bfloat16,
                }
                precision = precision_map.get(config.precision, torch.float32)

                check_for_excessive_speedup = baseline_time_ms is None
                return _eval_kernel_against_ref_safe(
                    original_model_src=eval_ref_torch_str,
                    custom_model_src=eval_kernel_code,
                    verbose=config.verbose,
                    measure_performance=config.measure_performance,
                    num_correct_trials=config.num_correct_trials,
                    num_perf_trials=config.num_perf_trials,
                    backend=config.backend,
                    precision=precision,
                    check_for_excessive_speedup=check_for_excessive_speedup,
                )

        try:
            result = _run_eval(prepared_kernel_code)
            
            if result is None:
                candidates = list(state.get("candidates", []))
                candidates.append(
                    {
                        "iteration": state.get("iterations", 0),
                        "backend": config.backend,
                        "precision": config.precision,
                        "compiled": False,
                        "correctness": False,
                        "kernel_time_ms": None,
                        "baseline_time_ms": baseline_time_ms,
                        "speedup": None,
                        "metadata": {},
                        "kernel_runtime_stats": None,
                        "ref_runtime_stats": None,
                        "error_details": "Evaluation returned None (possible lock file error)",
                        "kernel_code": prepared_kernel_code,
                        "api_corrections_applied": applied_api_corrections,
                        "llm_messages": llm_messages_snapshot,
                    }
                )
                return {
                    **state,
                    "compiled": False,
                    "correctness": False,
                    "error": "yes",
                    "error_details": "Evaluation returned None (possible lock file error)",
                    "candidates": candidates,
                    "no_improve_iters": no_improve_iters + 1,
                }
            
            compiled = result.compiled
            correctness = result.correctness
            kernel_time_ms = result.runtime if result.runtime and result.runtime > 0 else None
            if microbenchmark_baseline_time_ms is None:
                microbenchmark_baseline_time_ms = (
                    result.ref_runtime if result.ref_runtime and result.ref_runtime > 0 else None
                )
            speedup = (
                (microbenchmark_baseline_time_ms / kernel_time_ms)
                if (microbenchmark_baseline_time_ms and kernel_time_ms and kernel_time_ms > 0)
                else None
            )

            candidates = list(state.get("candidates", []))
            metadata_payload = _make_json_safe(getattr(result, "metadata", {}))
            if not isinstance(metadata_payload, dict):
                metadata_payload = {}

            candidates.append(
                {
                    "iteration": state.get("iterations", 0),
                    "backend": config.backend,
                    "precision": config.precision,
                    "compiled": compiled,
                    "correctness": correctness,
                    "kernel_time_ms": kernel_time_ms,
                    "baseline_time_ms": baseline_time_ms,
                    "speedup": speedup,
                    "metadata": metadata_payload,
                    "kernel_runtime_stats": _make_json_safe(getattr(result, "runtime_stats", None)),
                    "ref_runtime_stats": _make_json_safe(getattr(result, "ref_runtime_stats", None)),
                    "error_details": "",
                    "kernel_code": prepared_kernel_code,
                    "api_corrections_applied": applied_api_corrections,
                    "llm_messages": llm_messages_snapshot,
                }
            )

            # --- Runtime safety gate (before accepting a correct candidate) ---
            safety_blocked = False
            if compiled and correctness and config.runtime_safety_gate:
                _sg_task_dir = state.get("task_dir")
                print(
                    f"[KernelOpt] Running runtime safety gate "
                    f"({config.runtime_safety_trials} trial(s), "
                    f"input: {'captured' if _sg_task_dir else 'random'})..."
                )
                _sg = run_runtime_safety_gate(
                    code=prepared_kernel_code,
                    ref_torch_str=ref_torch_str,
                    task_dir=_sg_task_dir,
                    config=config,
                )
                candidates[-1]["runtime_safety_pass"] = _sg["pass"]
                candidates[-1]["runtime_safety_reason"] = _sg.get("reason")
                candidates[-1]["runtime_safety_trials"] = _sg.get("trials", 0)
                candidates[-1]["runtime_safety_input_source"] = _sg.get("input_source", "unknown")
                safety_blocked = not _sg["pass"]
                if safety_blocked:
                    print(f"[KernelOpt] ✗ Runtime safety gate FAILED: {_sg['reason']}")
                else:
                    print(
                        f"[KernelOpt] ✓ Runtime safety gate passed "
                        f"({_sg.get('trials', 0)} trial(s), "
                        f"input: {_sg.get('input_source', 'unknown')})"
                    )
            # -------------------------------------------------------------------

            # --- Real-input validation (non-contiguous + precision check) ---
            riv_blocked = False
            if compiled and correctness and not safety_blocked and config.real_input_validation:
                _riv_task_dir = state.get("task_dir")
                if _riv_task_dir:
                    print("[KernelOpt] Running real-input validation (contiguous + non-contiguous)...")
                    _riv = run_real_input_validation(
                        code=prepared_kernel_code,
                        ref_torch_str=ref_torch_str,
                        task_dir=_riv_task_dir,
                        config=config,
                    )
                    candidates[-1]["real_input_validation_pass"] = _riv["pass"]
                    candidates[-1]["real_input_validation_reason"] = _riv.get("reason")
                    candidates[-1]["real_input_validation_skipped"] = _riv.get("skipped", False)
                    candidates[-1]["real_input_contiguous_ok"] = _riv.get("contiguous_ok")
                    candidates[-1]["real_input_noncontig_ok"] = _riv.get("noncontig_ok")
                    candidates[-1]["real_input_rel_err_contig"] = _riv.get("max_rel_err_contig")
                    candidates[-1]["real_input_rel_err_noncontig"] = _riv.get("max_rel_err_noncontig")
                    candidates[-1]["real_input_abs_err_contig"] = _riv.get("max_abs_err_contig")
                    candidates[-1]["real_input_abs_err_noncontig"] = _riv.get("max_abs_err_noncontig")
                    candidates[-1]["real_input_p99_rel_err_contig"] = _riv.get("p99_rel_err_contig")
                    candidates[-1]["real_input_p99_rel_err_noncontig"] = _riv.get("p99_rel_err_noncontig")
                    candidates[-1]["real_input_rel_l2_contig"] = _riv.get("rel_l2_contig")
                    candidates[-1]["real_input_rel_l2_noncontig"] = _riv.get("rel_l2_noncontig")
                    riv_blocked = not _riv["pass"]
                    if riv_blocked:
                        print(f"[KernelOpt] ✗ Real-input validation FAILED: {_riv['reason']}")
                    elif _riv.get("skipped"):
                        print("[KernelOpt] ⊘ Real-input validation skipped (no input_tensors.pt)")
                    else:
                        contig_rel = _riv.get("max_rel_err_contig", 0) or 0
                        nc_rel = _riv.get("max_rel_err_noncontig", 0) or 0
                        contig_abs = _riv.get("max_abs_err_contig", 0) or 0
                        nc_abs = _riv.get("max_abs_err_noncontig", 0) or 0
                        print(
                            f"[KernelOpt] ✓ Real-input validation passed "
                            f"(contig abs={contig_abs:.6f}, rel={contig_rel:.4f}; "
                            f"noncontig abs={nc_abs:.6f}, rel={nc_rel:.4f})"
                        )
            # -------------------------------------------------------------------

            if compiled and correctness and not safety_blocked and not riv_blocked:
                _cip = run_captured_input_performance(
                    code=prepared_kernel_code,
                    ref_torch_str=ref_torch_str,
                    task_dir=state.get("task_dir"),
                    config=config,
                )
                candidates[-1]["captured_input_perf_pass"] = _cip.get("pass")
                candidates[-1]["captured_input_perf_skipped"] = _cip.get("skipped", False)
                candidates[-1]["captured_input_perf_reason"] = _cip.get("reason")
                candidates[-1]["captured_input_kernel_time_ms"] = _cip.get("kernel_time_ms")
                candidates[-1]["captured_input_baseline_time_ms"] = _cip.get("baseline_time_ms")
                candidates[-1]["captured_input_speedup"] = _cip.get("speedup")

            if compiled and correctness and not safety_blocked and not riv_blocked:
                print("[KernelOpt] ✓ Verification passed!")
                _emit_verified_candidate_perf_logs(
                    captured_input_perf=_cip,
                    kernel_time_ms=kernel_time_ms,
                    microbenchmark_baseline_time_ms=microbenchmark_baseline_time_ms,
                    speedup=speedup,
                )

                best_candidate = _select_best_validated_candidate(candidates, config)
                best_kernel_time_ms = _candidate_effective_kernel_time_ms(best_candidate)
                best_speedup = _candidate_effective_speedup(best_candidate)
                best_kernel_code = (best_candidate or {}).get("kernel_code")
                improved_best = best_candidate is candidates[-1]
                updated_no_improve = 0 if improved_best else (no_improve_iters + 1)

                return {
                    **state,
                    "compiled": True,
                    "correctness": True,
                    "error": "no",
                    "error_details": "",
                    "kernel_time_ms": _candidate_effective_kernel_time_ms(candidates[-1]) or kernel_time_ms,
                    "microbenchmark_baseline_time_ms": microbenchmark_baseline_time_ms,
                    "baseline_time_ms": _candidate_effective_baseline_time_ms(candidates[-1]) or microbenchmark_baseline_time_ms,
                    "speedup": _candidate_effective_speedup(candidates[-1]) or speedup,
                    "best_kernel_time_ms": best_kernel_time_ms,
                    "best_speedup": best_speedup,
                    "best_kernel_code": best_kernel_code,
                    "candidates": candidates,
                    "no_improve_iters": updated_no_improve,
                }
            else:
                metadata = getattr(result, "metadata", {}) or {}
                error_msg = ""
                if safety_blocked:
                    error_msg = (
                        f"Runtime safety gate failed: "
                        f"{candidates[-1].get('runtime_safety_reason', 'unknown')}"
                    )
                elif riv_blocked:
                    error_msg = (
                        f"Real-input validation failed: "
                        f"{candidates[-1].get('real_input_validation_reason', 'unknown')}"
                    )
                elif not compiled:
                    err_name = metadata.get("compilation_error_name")
                    err = metadata.get("compilation_error", "Unknown")
                    prefix = f"{err_name}: " if err_name else ""
                    error_msg = f"Compilation failed: {prefix}{err}"
                elif not correctness:
                    if metadata.get("runtime_error"):
                        err_name = metadata.get("runtime_error_name")
                        err = metadata.get("runtime_error")
                        prefix = f"{err_name}: " if err_name else ""
                        error_msg = f"Runtime error: {prefix}{err}"
                    else:
                        issue = metadata.get("correctness_issue", "Output mismatch")
                        error_msg = f"Correctness failed: {issue}"
                        if "max_difference" in metadata:
                            error_msg += f" (max_diff: {metadata['max_difference']})"

                print(f"[KernelOpt] ✗ {error_msg}")
                candidates[-1]["error_details"] = error_msg

                if config.auto_fix_errors and not safety_blocked and not riv_blocked:
                    error_text = ""
                    if metadata.get("runtime_error"):
                        error_text = str(metadata.get("runtime_error"))
                    elif metadata.get("compilation_error"):
                        error_text = str(metadata.get("compilation_error"))
                    else:
                        error_text = error_msg
                    auto_fixable = (
                        bool(metadata.get("runtime_error"))
                        or bool(metadata.get("compilation_error"))
                        or "Compilation failed" in error_msg
                        or "Runtime error" in error_msg
                    )

                    auto_fix = (
                        _attempt_error_auto_fix(prepared_kernel_code, error_text, config.backend)
                        if auto_fixable
                        else None
                    )
                    if auto_fix:
                        fixed_code, fixes = auto_fix
                        print(f"[KernelOpt] Auto-fix: {fixes}")
                        fixed_result = _run_eval(fixed_code)
                        if fixed_result is None:
                            candidates.append(
                                {
                                    "iteration": state.get("iterations", 0),
                                    "backend": config.backend,
                                    "precision": config.precision,
                                    "compiled": False,
                                    "correctness": False,
                                    "kernel_time_ms": None,
                                    "baseline_time_ms": baseline_time_ms,
                                    "speedup": None,
                                    "metadata": {"auto_fix": fixes},
                                    "kernel_runtime_stats": None,
                                    "ref_runtime_stats": None,
                                    "error_details": "Auto-fix evaluation returned None",
                                    "kernel_code": fixed_code,
                                    "api_corrections_applied": applied_api_corrections,
                                    "llm_messages": llm_messages_snapshot,
                                }
                            )
                        else:
                            fixed_compiled = fixed_result.compiled
                            fixed_correctness = fixed_result.correctness
                            fixed_kernel_time_ms = (
                                fixed_result.runtime
                                if fixed_result.runtime and fixed_result.runtime > 0
                                else None
                            )
                            fixed_microbenchmark_baseline = microbenchmark_baseline_time_ms
                            if fixed_microbenchmark_baseline is None:
                                fixed_microbenchmark_baseline = (
                                    fixed_result.ref_runtime
                                    if fixed_result.ref_runtime and fixed_result.ref_runtime > 0
                                    else None
                                )
                            fixed_baseline = fixed_microbenchmark_baseline
                            fixed_speedup = (
                                (fixed_microbenchmark_baseline / fixed_kernel_time_ms)
                                if (fixed_microbenchmark_baseline and fixed_kernel_time_ms and fixed_kernel_time_ms > 0)
                                else None
                            )
                            fixed_metadata = _make_json_safe(getattr(fixed_result, "metadata", {}))
                            if not isinstance(fixed_metadata, dict):
                                fixed_metadata = {}
                            fixed_metadata["auto_fix"] = fixes
                            candidates.append(
                                {
                                    "iteration": state.get("iterations", 0),
                                    "backend": config.backend,
                                    "precision": config.precision,
                                    "compiled": fixed_compiled,
                                    "correctness": fixed_correctness,
                                    "kernel_time_ms": fixed_kernel_time_ms,
                                    "baseline_time_ms": fixed_baseline,
                                    "speedup": fixed_speedup,
                                    "metadata": fixed_metadata,
                                    "kernel_runtime_stats": _make_json_safe(
                                        getattr(fixed_result, "runtime_stats", None)
                                    ),
                                    "ref_runtime_stats": _make_json_safe(
                                        getattr(fixed_result, "ref_runtime_stats", None)
                                    ),
                                    "error_details": "",
                                    "kernel_code": fixed_code,
                                    "api_corrections_applied": applied_api_corrections,
                                    "llm_messages": llm_messages_snapshot,
                                }
                            )
                            # --- Safety gate for auto-fixed code --------------
                            _fixed_safety_blocked = False
                            if fixed_compiled and fixed_correctness and config.runtime_safety_gate:
                                _sg2 = run_runtime_safety_gate(
                                    code=fixed_code,
                                    ref_torch_str=ref_torch_str,
                                    task_dir=state.get("task_dir"),
                                    config=config,
                                )
                                candidates[-1]["runtime_safety_pass"] = _sg2["pass"]
                                candidates[-1]["runtime_safety_reason"] = _sg2.get("reason")
                                candidates[-1]["runtime_safety_trials"] = _sg2.get("trials", 0)
                                candidates[-1]["runtime_safety_input_source"] = _sg2.get("input_source", "unknown")
                                _fixed_safety_blocked = not _sg2["pass"]
                                if _fixed_safety_blocked:
                                    print(f"[KernelOpt] ✗ Auto-fix runtime safety gate FAILED: {_sg2['reason']}")
                            # -------------------------------------------------

                            # --- Real-input validation for auto-fixed code ----
                            _fixed_riv_blocked = False
                            if (fixed_compiled and fixed_correctness
                                    and not _fixed_safety_blocked
                                    and config.real_input_validation):
                                _riv_td = state.get("task_dir")
                                if _riv_td:
                                    print("[KernelOpt] Running real-input validation on auto-fix...")
                                    _riv2 = run_real_input_validation(
                                        code=fixed_code,
                                        ref_torch_str=ref_torch_str,
                                        task_dir=_riv_td,
                                        config=config,
                                    )
                                    candidates[-1]["real_input_validation_pass"] = _riv2["pass"]
                                    candidates[-1]["real_input_validation_reason"] = _riv2.get("reason")
                                    candidates[-1]["real_input_validation_skipped"] = _riv2.get("skipped", False)
                                    candidates[-1]["real_input_contiguous_ok"] = _riv2.get("contiguous_ok")
                                    candidates[-1]["real_input_noncontig_ok"] = _riv2.get("noncontig_ok")
                                    candidates[-1]["real_input_rel_err_contig"] = _riv2.get("max_rel_err_contig")
                                    candidates[-1]["real_input_rel_err_noncontig"] = _riv2.get("max_rel_err_noncontig")
                                    _fixed_riv_blocked = not _riv2["pass"]
                                    if _fixed_riv_blocked:
                                        print(f"[KernelOpt] ✗ Auto-fix real-input validation FAILED: {_riv2['reason']}")
                            # -------------------------------------------------

                            if fixed_compiled and fixed_correctness and not _fixed_safety_blocked and not _fixed_riv_blocked:
                                _fixed_cip = run_captured_input_performance(
                                    code=fixed_code,
                                    ref_torch_str=ref_torch_str,
                                    task_dir=state.get("task_dir"),
                                    config=config,
                                )
                                candidates[-1]["captured_input_perf_pass"] = _fixed_cip.get("pass")
                                candidates[-1]["captured_input_perf_skipped"] = _fixed_cip.get("skipped", False)
                                candidates[-1]["captured_input_perf_reason"] = _fixed_cip.get("reason")
                                candidates[-1]["captured_input_kernel_time_ms"] = _fixed_cip.get("kernel_time_ms")
                                candidates[-1]["captured_input_baseline_time_ms"] = _fixed_cip.get("baseline_time_ms")
                                candidates[-1]["captured_input_speedup"] = _fixed_cip.get("speedup")
                                print("[KernelOpt] ✓ Auto-fix passed verification!")
                                _emit_verified_candidate_perf_logs(
                                    captured_input_perf=_fixed_cip,
                                    kernel_time_ms=fixed_kernel_time_ms,
                                    microbenchmark_baseline_time_ms=fixed_microbenchmark_baseline,
                                    speedup=fixed_speedup,
                                )
                                best_candidate = _select_best_validated_candidate(candidates, config)
                                best_kernel_time_ms = _candidate_effective_kernel_time_ms(best_candidate)
                                best_speedup = _candidate_effective_speedup(best_candidate)
                                best_kernel_code = (best_candidate or {}).get("kernel_code")
                                improved_best = best_candidate is candidates[-1]

                                updated_no_improve = 0 if improved_best else (no_improve_iters + 1)
                                return {
                                    **state,
                                    "compiled": True,
                                    "correctness": True,
                                    "error": "no",
                                    "error_details": "",
                                    "kernel_time_ms": _candidate_effective_kernel_time_ms(candidates[-1]) or fixed_kernel_time_ms,
                                    "microbenchmark_baseline_time_ms": fixed_microbenchmark_baseline,
                                    "baseline_time_ms": _candidate_effective_baseline_time_ms(candidates[-1]) or fixed_microbenchmark_baseline,
                                    "speedup": _candidate_effective_speedup(candidates[-1]) or fixed_speedup,
                                    "best_kernel_time_ms": best_kernel_time_ms,
                                    "best_speedup": best_speedup,
                                    "best_kernel_code": best_kernel_code,
                                    "candidates": candidates,
                                    "no_improve_iters": updated_no_improve,
                                }
                            fixed_error_msg = ""
                            fixed_meta = getattr(fixed_result, "metadata", {}) or {}
                            if _fixed_riv_blocked:
                                fixed_error_msg = (
                                    f"Real-input validation failed: "
                                    f"{candidates[-1].get('real_input_validation_reason', 'unknown')}"
                                )
                            elif not fixed_compiled:
                                err_name = fixed_meta.get("compilation_error_name")
                                err = fixed_meta.get("compilation_error", "Unknown")
                                prefix = f"{err_name}: " if err_name else ""
                                fixed_error_msg = f"Compilation failed: {prefix}{err}"
                            elif not fixed_correctness:
                                if fixed_meta.get("runtime_error"):
                                    err_name = fixed_meta.get("runtime_error_name")
                                    err = fixed_meta.get("runtime_error")
                                    prefix = f"{err_name}: " if err_name else ""
                                    fixed_error_msg = f"Runtime error: {prefix}{err}"
                                else:
                                    issue = fixed_meta.get("correctness_issue", "Output mismatch")
                                    fixed_error_msg = f"Correctness failed: {issue}"
                            error_msg = f"{error_msg} | Auto-fix failed: {fixed_error_msg}"

                return {
                    **state,
                    "compiled": compiled,
                    "correctness": correctness,
                    "error": "yes",
                    "error_details": error_msg,
                    "kernel_time_ms": kernel_time_ms,
                    "baseline_time_ms": baseline_time_ms,
                    "speedup": speedup,
                    "candidates": candidates,
                    "no_improve_iters": no_improve_iters + 1,
                }
        
        except Exception as e:
            traceback.print_exc()
            candidates = list(state.get("candidates", []))
            candidates.append(
                {
                    "iteration": state.get("iterations", 0),
                    "backend": config.backend,
                    "precision": config.precision,
                    "compiled": False,
                    "correctness": False,
                    "kernel_time_ms": None,
                    "baseline_time_ms": baseline_time_ms,
                    "speedup": None,
                    "error_details": f"Exception during verification: {e}",
                    "exception_traceback": traceback.format_exc(),
                    "kernel_code": prepared_kernel_code,
                    "api_corrections_applied": applied_api_corrections,
                    "llm_messages": llm_messages_snapshot,
                }
            )
            return {
                **state,
                "compiled": False,
                "correctness": False,
                "error": "yes",
                "error_details": f"Exception during verification: {e}",
                "candidates": candidates,
                "no_improve_iters": no_improve_iters + 1,
            }
    
    return verify


def create_decide_node(config: KernelOptimizationConfig) -> Callable[[KernelOptimizationState], KernelOptimizationState]:
    """Create the decision node (state update + routing)."""
    
    triton_issue = "5. Triton constraints (e.g., tl.program_id axis must be 0/1/2; don't rely on pointer.shape inside kernels)\n6. " if config.backend == "triton" else "5. "

    RETRY_PROMPT = """Your solution failed verification.

Error: {error}

Please fix the kernel. Common issues:
1. Shape mismatches in output tensors
2. Incorrect stride calculations — inputs may be NON-CONTIGUOUS in real inference (strides != element-size order). Always use each tensor's own strides or call .contiguous() before assuming standard layout.
3. Missing bounds checking (mask)
4. Data type mismatches
""" + triton_issue + """For GEMM/matmul, use Triton `tl.dot`. You may keep convolution ops already best served by vendor libraries (e.g., cuDNN conv) and focus on fusing surrounding pointwise ops to reduce memory traffic / kernel launches

Provide the corrected complete code with ModelNew class."""

    FORMAT_RETRY_PROMPT = """Your previous response did NOT contain valid python code.

Issue: {error}

Requirements:
1. Output ONLY valid python code (no explanations, no markdown fences).
2. The code must define `class ModelNew(nn.Module)` and implement `forward()` with the same semantics as `Model`.
3. Include all necessary imports and helper functions.

Return ONLY the complete python code."""
    
    triton_perf_sug = "1. Use better tiling / block sizes and add tl.multiple_of / tl.assume for alignment where valid.\n2. Tune num_warps / num_stages and reduce unnecessary casts.\n3. " if config.backend == "triton" else "1. Use better block/grid dimensions and memory coalescing.\n2. "

    PERF_IMPROVE_PROMPT = """Your solution passed correctness. Please further optimize the kernel for performance while preserving correctness.

Current runtime: {kernel_time_ms} ms
Best runtime so far: {best_kernel_time_ms} ms
Baseline runtime: {baseline_time_ms} ms
Current speedup: {speedup}x

Suggestions:
""" + triton_perf_sug + """Fuse operations to reduce memory traffic and avoid extra writes.

Return the corrected COMPLETE code with ModelNew class."""

    PERF_RETRY_PROMPT = """Your solution passed correctness, but it is not fast enough.

Current runtime: {kernel_time_ms} ms
Baseline runtime: {baseline_time_ms} ms
Current speedup: {speedup}x
Target speedup: {target_speedup}x

Please optimize the kernel for performance while preserving correctness. Suggestions:
""" + triton_perf_sug + """Fuse operations to reduce memory traffic and avoid extra writes.

Return the corrected COMPLETE code with ModelNew class."""

    def decide(state: KernelOptimizationState) -> KernelOptimizationState:
        """Update state with a retry prompt and set route."""
        # Check if there was a format violation (empty output, no code, etc.)
        error = state.get("error", "yes")
        error_details = state.get("error_details", "")
        
        # CRITICAL: Check for fatal errors - do NOT retry if fatal error occurred
        if state.get("fatal_error"):
            fatal_msg = state.get("fatal_error_message", "Unknown fatal error")
            print(f"[KernelOpt] Fatal error detected - skipping retry")
            print(f"[KernelOpt] Reason: {fatal_msg[:150]}")
            return {**state, "route": "end"}
        
        if error == "yes" and ("format" in error_details.lower() or "empty" in error_details.lower()):
            # If it's a format violation, we don't increment iterations, just retry with format prompt
            retry_message = FORMAT_RETRY_PROMPT.format(error=error_details)
            retry_message = f"{retry_message}\n\n{FORMAT_CONSTRAINT}"
            messages = _compose_retry_messages(state, retry_message)
            print(f"[KernelOpt] Retrying (format error: {error_details[:80]})")
            return {**state, "messages": messages, "route": "generate"}

        iterations = state.get("iterations", 0)

        if error == "no":
            target = config.target_speedup
            baseline_time_ms = state.get("baseline_time_ms")
            speedup = state.get("speedup")
            if target is not None and baseline_time_ms is not None and speedup is not None and speedup >= target:
                print("[KernelOpt] Target speedup reached; stopping.")
                return {**state, "route": "end"}
            if target is None and config.stop_on_first_success:
                print("[KernelOpt] Optimization successful!")
                return {**state, "route": "end"}

            # Correct but below target speedup: continue optimizing if budget remains.
            if iterations >= config.max_iterations:
                print(f"[KernelOpt] Max iterations ({config.max_iterations}) reached.")
                return {**state, "route": "end"}

            if target is not None:
                retry_message = PERF_RETRY_PROMPT.format(
                    kernel_time_ms=f"{state.get('kernel_time_ms'):.3f}" if state.get("kernel_time_ms") else "N/A",
                    baseline_time_ms=f"{baseline_time_ms:.3f}" if baseline_time_ms else "N/A",
                    speedup=f"{speedup:.2f}" if speedup else "N/A",
                    target_speedup=f"{target:.2f}",
                )
            else:
                best_kernel_time_ms = state.get("best_kernel_time_ms") or state.get("kernel_time_ms")
                retry_message = PERF_IMPROVE_PROMPT.format(
                    kernel_time_ms=f"{state.get('kernel_time_ms'):.3f}" if state.get("kernel_time_ms") else "N/A",
                    best_kernel_time_ms=f"{best_kernel_time_ms:.3f}" if best_kernel_time_ms else "N/A",
                    baseline_time_ms=f"{baseline_time_ms:.3f}" if baseline_time_ms else "N/A",
                    speedup=f"{speedup:.2f}" if speedup else "N/A",
                )
            retry_message = f"{retry_message}\n\n{FORMAT_CONSTRAINT}"
            messages = _compose_retry_messages(state, retry_message)
            if target is not None and speedup is not None:
                print(f"[KernelOpt] Retrying for performance... (speedup={speedup:.2f}x < {target:.2f}x)")
            else:
                print("[KernelOpt] Retrying for performance...")
            return {**state, "messages": messages, "route": "generate"}

        if iterations >= config.max_iterations:
            print(f"[KernelOpt] Max iterations ({config.max_iterations}) reached.")
            return {**state, "route": "end"}

        # Prepare retry message for correctness/compile failures
        error_details = state.get("error_details", "Unknown error")
        if str(error_details).startswith("Output format violation:"):
            retry_message = FORMAT_RETRY_PROMPT.format(error=error_details)
        else:
            retry_message = RETRY_PROMPT.format(error=error_details)
        retry_message = f"{retry_message}\n\n{FORMAT_CONSTRAINT}"
        messages = _compose_retry_messages(state, retry_message)

        print(f"[KernelOpt] Retrying... (error: {error_details[:80]})")
        return {**state, "messages": messages, "route": "generate"}
    
    return decide


def create_restart_node(config: KernelOptimizationConfig) -> Callable[[KernelOptimizationState], KernelOptimizationState]:
    """Optionally restart the conversation while keeping short experience."""

    def maybe_restart(state: KernelOptimizationState) -> KernelOptimizationState:
        if not config.restart_on_plateau:
            return state
        if str(state.get("route", "end")) != "generate":
            return state

        patience = max(1, int(config.restart_patience))
        no_improve_iters = int(state.get("no_improve_iters") or 0)
        if no_improve_iters < patience:
            return state

        restart_count = int(state.get("restart_count") or 0)
        if restart_count >= int(config.restart_max_resets):
            return state

        base_prompt = state.get("base_prompt", "")
        if not isinstance(base_prompt, str) or not base_prompt.strip():
            return state

        module_name = state.get("module_name", "Module")
        bullets = _build_restart_experience_bullets(state, config)
        memory = "\n".join(f"- {b}" for b in bullets)
        experience_prompt = (
            "Short notes from recent failed attempts for your internal planning. "
            "Use them to avoid repeating mistakes (do NOT mention them in output):\n"
            f"{memory}\n\n{FORMAT_CONSTRAINT}"
        )

        print(
            f"[KernelOpt] [{module_name}] Plateau detected (no improvement for {no_improve_iters} iters). "
            f"Restarting conversation ({restart_count + 1}/{config.restart_max_resets})..."
        )
        return {
            **state,
            "messages": [("user", base_prompt), ("user", experience_prompt)],
            "restart_count": restart_count + 1,
            "no_improve_iters": 0,
        }

    return maybe_restart


# =============================================================================
# Main Agent Class
# =============================================================================

class KernelOptimizationAgent:
    """Kernel optimization agent for PyTorch reference -> backend kernel.
    
    Uses KernelBench format for input/output:
    - Input: Reference code with Model, get_inputs(), get_init_inputs()
    - Output: Kernel code with ModelNew class
    
    Example:
        >>> agent = KernelOptimizationAgent(backend="triton")
        >>> result = agent.optimize_task("workspace/model/Qwen2MLP/0")
    """
    
    def __init__(
        self,
        model_name: str = "gpt-4",
        backend: Literal["triton", "cuda", "tilelang"] = "triton",
        max_iterations: int = 5,
        use_rag: bool = True,
        temperature: float = 0.0,
        **kwargs,
    ):
        """Initialize the optimization agent."""
        self.config = KernelOptimizationConfig(
            model_name=model_name,
            backend=backend,
            max_iterations=max_iterations,
            use_rag=use_rag,
            temperature=temperature,
            **{k: v for k, v in kwargs.items() if hasattr(KernelOptimizationConfig, k)},
        )
        
        self._graph: CompiledStateGraph | None = None
    
    def _build_graph(self) -> CompiledStateGraph:
        """Build the LangGraph workflow."""
        if not LANGGRAPH_AVAILABLE:
            raise RuntimeError("langgraph not installed")
        
        builder = StateGraph(KernelOptimizationState)
        
        builder.add_node("generate", create_generate_node(self.config))
        builder.add_node("verify", create_verify_node(self.config))
        builder.add_node("decide", create_decide_node(self.config))
        builder.add_node("restart", create_restart_node(self.config))
        
        builder.add_edge(START, "generate")
        builder.add_edge("generate", "verify")
        builder.add_edge("verify", "decide")
        builder.add_edge("decide", "restart")

        def _route(state: KernelOptimizationState) -> str:
            return str(state.get("route", "end"))

        builder.add_conditional_edges("restart", _route, {"end": END, "generate": "generate"})
        
        return builder.compile()
    
    @property
    def graph(self) -> CompiledStateGraph:
        """Get compiled graph (lazy initialization)."""
        if self._graph is None:
            self._graph = self._build_graph()
        return self._graph
    
    def optimize_task(
        self,
        task_dir: str | Path,
        output_name: str = "triton_kernel.py",
        save_output: bool = True,
        baseline_time_ms: float | None = None,
        on_progress: Callable[[KernelOptimizationState], None] | None = None,
    ) -> dict[str, Any]:
        """Optimize a task from extracted artifacts.
        
        Expects task_dir to contain benchmark_case.py with KernelBench format.
        """
        task_dir = Path(task_dir)
        
        # Find reference source (KernelBench format)
        # Check adapter output directory first, then root
        benchmark_path = task_dir / "adapter_output" / "benchmark_case.py"
        if not benchmark_path.exists():
            benchmark_path = task_dir / "benchmark_case.py"
        
        if not benchmark_path.exists():
            return {"success": False, "error": f"benchmark_case.py not found in {task_dir} or adapter_output/"}
        
        with open(benchmark_path, "r") as f:
            ref_torch_str = f.read()
        
        # Load metadata for context
        meta_path = task_dir / "meta_data.json"
        module_name = "Module"
        inductor_baseline_ms = None
        if meta_path.exists():
            with open(meta_path, "r") as f:
                metadata = json.load(f)
            module_name = metadata.get("module_name", "Module")
            inductor_meta = metadata.get("inductor_baseline")
            if inductor_meta and inductor_meta.get("inductor_ms"):
                inductor_baseline_ms = inductor_meta["inductor_ms"]
                vs_eager = inductor_meta.get("vs_eager", "?")
                print(f"  [inductor baseline] {inductor_baseline_ms:.4f} ms ({vs_eager}x vs eager)")

        # Run optimization
        result = self.optimize_ref(
            ref_torch_str=ref_torch_str,
            module_name=module_name,
            baseline_time_ms=baseline_time_ms,
            inductor_baseline_ms=inductor_baseline_ms,
            on_progress=on_progress,
            task_dir=task_dir,
        )
        
        # Save output
        if save_output and result.get("success"):
            # Create optimizer output folder
            output_dir = task_dir / "optimizer_output"
            output_dir.mkdir(exist_ok=True)
            
            output_path = output_dir / output_name
            with open(output_path, "w") as f:
                f.write(result["kernel_code"])
            result["output_path"] = str(output_path)
        
        return result

    # Backward-compatible method names


    
    def optimize_ref(
        self,
        ref_torch_str: str,
        module_name: str = "Module",
        baseline_time_ms: float | None = None,
        inductor_baseline_ms: float | None = None,
        on_progress: Callable[[KernelOptimizationState], None] | None = None,
        task_dir: "str | Path | None" = None,
    ) -> dict[str, Any]:
        """Optimize KernelBench-format reference code to a backend kernel.

        Args:
            ref_torch_str: Reference code with Model, get_inputs(), get_init_inputs()
            module_name: Name of the module for context
            baseline_time_ms: Optional precomputed baseline runtime in milliseconds.
            inductor_baseline_ms: Optional inductor (torch.compile) baseline in ms.
            on_progress: Optional callback invoked after each new candidate is verified.
            task_dir: Task directory path; used by runtime_safety_gate to load
                real captured inputs (input_tensors.pt / module_state.pt).

        Returns:
            Dictionary with translation results
        """
        if not KERNELBENCH_AVAILABLE:
            return {"success": False, "error": "KernelBench not available"}

        def _finalize_state(final_state: KernelOptimizationState) -> dict[str, Any]:
            candidates = final_state.get("candidates", [])
            any_correct = any(
                bool(c.get("correctness"))
                and (
                    not self.config.runtime_safety_gate
                    or c.get("runtime_safety_pass") is not False
                )
                and (
                    not self.config.real_input_validation
                    or c.get("real_input_validation_pass") is not False
                )
                for c in candidates
            )

            success = any_correct or (final_state.get("error") == "no")
            best_candidate = _select_best_validated_candidate(candidates, self.config)
            kernel_time_ms = _candidate_effective_kernel_time_ms(best_candidate) or final_state.get("best_kernel_time_ms") or final_state.get("kernel_time_ms")
            final_baseline_time_ms = _candidate_effective_baseline_time_ms(best_candidate) or final_state.get("baseline_time_ms")
            speedup = _candidate_effective_speedup(best_candidate)
            if speedup is None:
                speedup = (
                    (final_baseline_time_ms / kernel_time_ms)
                    if (final_baseline_time_ms and kernel_time_ms and kernel_time_ms > 0)
                    else final_state.get("best_speedup") or final_state.get("speedup")
                )
            inductor_speedup = (
                (inductor_baseline_ms / kernel_time_ms)
                if (inductor_baseline_ms and kernel_time_ms and kernel_time_ms > 0)
                else None
            )

            error_msg = None
            if not success:
                error_msg = final_state.get("error_details", "")

            return {
                "success": success,
                "kernel_code": (best_candidate or {}).get("kernel_code") or final_state.get("best_kernel_code") or final_state.get("generation", ""),
                "iterations": final_state.get("iterations", 0),
                "error": error_msg,
                "compiled": final_state.get("compiled", False),
                "kernel_time_ms": kernel_time_ms,
                "baseline_time_ms": final_baseline_time_ms,
                "speedup": speedup,
                "inductor_baseline_ms": inductor_baseline_ms,
                "inductor_speedup": inductor_speedup,
                "candidates": candidates,
                "fatal_error": final_state.get("fatal_error"),
                "fatal_error_message": final_state.get("fatal_error_message"),
            }
        if not LANGGRAPH_AVAILABLE:
            return {"success": False, "error": "langgraph not installed", "iterations": 0, "candidates": []}

        custom_prompt = _build_custom_prompt(
            ref_torch_str=ref_torch_str,
            module_name=module_name,
            config=self.config,
            seed_kernel_code=None,
            task_dir=task_dir,
        )
        if inductor_baseline_ms is not None:
            custom_prompt = (
                f"{custom_prompt}\n\n"
                f"## Inductor (torch.compile) baseline\n"
                f"Inductor compiles this module to {inductor_baseline_ms:.4f} ms. "
                f"Your kernel must beat this, not just the eager baseline."
            )
        initial_state: KernelOptimizationState = {
            "ref_torch_str": ref_torch_str,
            "module_name": module_name,
            "microbenchmark_baseline_time_ms": baseline_time_ms,
            "baseline_time_ms": baseline_time_ms,
            "base_prompt": custom_prompt,
            "messages": [("user", custom_prompt)],
            "generation": "",
            "iterations": 0,
            "no_improve_iters": 0,
            "restart_count": 0,
            "last_api_corrections": [],
            "last_llm_messages": [],
            "compiled": False,
            "correctness": False,
            "error": "",
            "error_details": "",
            "kernel_time_ms": None,
            "speedup": None,
            "best_kernel_time_ms": None,
            "best_speedup": None,
            "best_kernel_code": None,
            "candidates": [],
            "task_dir": str(task_dir) if task_dir else None,
            "route": "generate",
        }
        final_state: KernelOptimizationState = initial_state
        try:
            recursion_limit = max(100, int(self.config.max_iterations) * 10 + 50)
            graph_config = {"recursion_limit": recursion_limit}
            if on_progress is None:
                final_state = self.graph.invoke(initial_state, config=graph_config)
            else:
                last_candidates = 0
                for s in self.graph.stream(initial_state, config=graph_config, stream_mode="values"):
                    if not isinstance(s, dict):
                        continue
                    final_state = s
                    candidates = s.get("candidates") or []
                    try:
                        cur = len(candidates)
                    except Exception:
                        cur = last_candidates
                    if cur > last_candidates:
                        last_candidates = cur
                        try:
                            on_progress(s)
                        except Exception:
                            traceback.print_exc()
        except Exception as e:
            traceback.print_exc()
            failed_state = {
                **final_state,
                "error": "yes",
                "error_details": str(e),
            }
            result = _finalize_state(failed_state)
            if not result.get("success"):
                result["error"] = str(e)
            else:
                result["warning"] = str(e)
            return result
        result = _finalize_state(final_state)
        if task_dir and self.config.use_family_skills:
            try:
                from llm4llm.family_skills import update_skill_from_run

                reflection_evidence = _build_reflection_evidence(final_state, self.config)
                reflection_llm = get_restart_summary_llm(self.config) if self.config.use_llm_restart_summary else None
                skill_update = update_skill_from_run(
                    task_dir=task_dir,
                    backend=self.config.backend,
                    result=result,
                    reflection_evidence=reflection_evidence,
                    llm=reflection_llm,
                )
                if skill_update:
                    result["family_skill_update"] = skill_update
                    print(
                        "[KernelOpt] Family skill updated: "
                        f"{skill_update.get('family_id')} "
                        f"({skill_update.get('shape_bucket')})"
                    )
            except Exception as e:
                print(f"[KernelOpt] Family skill update failed: {type(e).__name__}: {e}")
        return result




# =============================================================================
# Convenience Functions
# =============================================================================

def optimize_task(
    task_dir: str | Path,
    backend: Literal["triton", "cuda", "tilelang"] = "triton",
    model_name: str = "gpt-4",
    **kwargs,
) -> dict[str, Any]:
    """Convenience function to optimize a task directory."""
    agent = KernelOptimizationAgent(model_name=model_name, backend=backend, **kwargs)
    return agent.optimize_task(task_dir)


def optimize_code(
    ref_torch_str: str,
    backend: Literal["triton", "cuda", "tilelang"] = "triton",
    **kwargs,
) -> dict[str, Any]:
    """Convenience function to optimize reference code."""
    agent = KernelOptimizationAgent(backend=backend, **kwargs)
    return agent.optimize_ref(ref_torch_str)
