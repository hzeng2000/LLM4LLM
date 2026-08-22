"""Phase-specialized extraction and runtime dispatch helpers.

This module splits dynamic generation workloads into phase-specialized tasks
(e.g. attention prefill vs decode), and emits a deterministic dispatch template
that can be reassembled at patch time.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

STAGE_PREFILL = "prefill"
STAGE_DECODE = "decode"
_VALID_STAGES = (STAGE_PREFILL, STAGE_DECODE)


def _normalized_module_name(module_name: str | None, module: nn.Module | None = None) -> str:
    return (module_name or (module.__class__.__name__ if module is not None else "") or "").lower()


def _is_mamba_like(module_name: str | None, module: nn.Module | None = None) -> bool:
    name = _normalized_module_name(module_name, module)
    return "mamba" in name


def _phase_split_mode(module_name: str | None, module: nn.Module | None = None) -> str | None:
    name = _normalized_module_name(module_name, module)
    if "attention" in name:
        return "seq_len"
    if _is_mamba_like(module_name, module) and "mixer" in name:
        return "seq_len"
    return None


def is_phase_split_candidate(module_name: str | None, module: nn.Module | None = None) -> bool:
    """Return True for modules that benefit from prefill/decode specialization."""
    return _phase_split_mode(module_name, module) is not None


def _iter_tensor_values(args: tuple[Any, ...] | list[Any], kwargs: dict[str, Any]):
    preferred = []
    if isinstance(kwargs, dict) and "hidden_states" in kwargs:
        preferred.append(kwargs["hidden_states"])
    for value in preferred:
        yield value
    for value in args:
        yield value
    if isinstance(kwargs, dict):
        for key, value in kwargs.items():
            if key == "hidden_states":
                continue
            yield value


def infer_seq_len_from_call(args: tuple[Any, ...] | list[Any], kwargs: dict[str, Any]) -> int | None:
    """Infer sequence length from a module call.

    Tuned for autoregressive attention modules where ``hidden_states`` (or the
    first rank>=2 tensor argument) has shape ``[batch, seq, hidden]``.
    """
    for value in _iter_tensor_values(args, kwargs):
        if isinstance(value, torch.Tensor) and value.ndim >= 2:
            try:
                return int(value.shape[1])
            except Exception:
                return None
    return None


def infer_stage_role_from_call(
    args: tuple[Any, ...] | list[Any],
    kwargs: dict[str, Any],
    module_name: str | None = None,
) -> str | None:
    """Infer phase role for one captured call."""
    if module_name and not is_phase_split_candidate(module_name):
        return None
    seq_len = infer_seq_len_from_call(args, kwargs)
    if seq_len is None:
        return None
    if seq_len == 1:
        return STAGE_DECODE
    if seq_len > 1:
        return STAGE_PREFILL
    return None


def split_captured_samples(
    captured_inputs: list[tuple[tuple[Any, ...], dict[str, Any]]],
    captured_outputs: list[Any],
    module_name: str | None = None,
) -> dict[str, list[tuple[tuple[tuple[Any, ...], dict[str, Any]], Any]]]:
    """Bucket captured samples by phase role."""
    buckets: dict[str, list[tuple[tuple[tuple[Any, ...], dict[str, Any]], Any]]] = {
        STAGE_PREFILL: [],
        STAGE_DECODE: [],
    }
    for idx, sample in enumerate(captured_inputs):
        args, kwargs = sample
        stage = infer_stage_role_from_call(args, kwargs, module_name=module_name)
        if stage not in buckets:
            continue
        output = captured_outputs[idx] if idx < len(captured_outputs) else None
        buckets[stage].append((sample, output))
    return {stage: items for stage, items in buckets.items() if items}


def stage_task_name(module_type: str, stage_role: str) -> str:
    if stage_role not in _VALID_STAGES:
        raise ValueError(f"Unknown stage role: {stage_role}")
    return f"{module_type}{stage_role.capitalize()}"


def template_task_name(module_type: str) -> str:
    return f"{module_type}Template"


def build_template_metadata(
    original_module_type: str,
    available_stages: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    available = [stage for stage in (available_stages or list(_VALID_STAGES)) if stage in _VALID_STAGES]
    dispatch_kind = _phase_split_mode(original_module_type) or "seq_len"
    return {
        "template_kind": "phase_dispatch_v1",
        "original_module_type": original_module_type,
        "template_module_type": template_task_name(original_module_type),
        "phase_module_types": {
            STAGE_PREFILL: stage_task_name(original_module_type, STAGE_PREFILL),
            STAGE_DECODE: stage_task_name(original_module_type, STAGE_DECODE),
        },
        "available_stages": available,
        "dispatch_rule": {
            "kind": dispatch_kind,
            "prefill_when_seq_len_gt": 1,
            "decode_when_seq_len_eq": 1,
        },
    }


def _template_source(original_module_type: str) -> str:
    dispatch_kind = _phase_split_mode(original_module_type) or "seq_len"
    return f'''"""Dispatch template for {original_module_type}."""

from __future__ import annotations

import torch
import torch.nn as nn

_DISPATCH_KIND = {dispatch_kind!r}


def _infer_seq_len(args, kwargs):
    hidden_states = kwargs.get("hidden_states") if isinstance(kwargs, dict) else None
    if isinstance(hidden_states, torch.Tensor) and hidden_states.ndim >= 2:
        return int(hidden_states.shape[1])
    for value in args:
        if isinstance(value, torch.Tensor) and value.ndim >= 2:
            return int(value.shape[1])
    if isinstance(kwargs, dict):
        for key, value in kwargs.items():
            if key == "hidden_states":
                continue
            if isinstance(value, torch.Tensor) and value.ndim >= 2:
                return int(value.shape[1])
    return None


def _infer_stage(args, kwargs):
    seq_len = _infer_seq_len(args, kwargs)
    if seq_len is not None and seq_len > 1:
        return "prefill"
    if seq_len == 1:
        return "decode"
    return None


class PhaseDispatchModule(nn.Module):
    def __init__(self, original_module, prefill_impl=None, decode_impl=None):
        super().__init__()
        self.original_module = original_module
        self.prefill_impl = prefill_impl
        self.decode_impl = decode_impl

    def forward(self, *args, **kwargs):
        stage = _infer_stage(args, kwargs)
        if stage == "prefill" and self.prefill_impl is not None:
            return self.prefill_impl(*args, **kwargs)
        if stage == "decode" and self.decode_impl is not None:
            return self.decode_impl(*args, **kwargs)
        return self.original_module(*args, **kwargs)


def build_dispatch_module(original_module, prefill_impl=None, decode_impl=None):
    return PhaseDispatchModule(original_module, prefill_impl=prefill_impl, decode_impl=decode_impl).eval()
'''


def write_dispatch_template(
    workspace_dir: str | Path,
    model_name: str,
    original_module_type: str,
    available_stages: list[str] | tuple[str, ...] | None = None,
) -> Path:
    """Create or update the deterministic dispatch template artifact."""
    template_dir = Path(workspace_dir) / model_name / template_task_name(original_module_type) / "0"
    template_dir.mkdir(parents=True, exist_ok=True)
    meta = build_template_metadata(original_module_type, available_stages=available_stages)
    (template_dir / "template_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (template_dir / "dispatch_template.py").write_text(_template_source(original_module_type), encoding="utf-8")
    return template_dir
