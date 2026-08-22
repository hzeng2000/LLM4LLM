#!/usr/bin/env python3
"""Detect illegal-memory-access kernel patches in a workspace.

This script isolates each patch candidate in a fresh subprocess so a bad CUDA
kernel cannot poison the parent process. It focuses on the same patching path
used by scripts/run_patch.py and reports which module instance / variant fails
when running the real model.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch
from torch import nn

from llm4llm.patcher.hotswap import ModelPatcher


def _move_globals_to_device(g: dict, device: torch.device) -> None:
    for key, val in list(g.items()):
        if key.startswith("__"):
            continue
        try:
            if isinstance(val, torch.Tensor):
                if val.device != device:
                    g[key] = val.to(device)
            elif isinstance(val, (dict, collections.UserDict)):
                for inner_key in list(val.keys()):
                    inner_val = val[inner_key]
                    if isinstance(inner_val, torch.Tensor) and inner_val.device != device:
                        val[inner_key] = inner_val.to(device)
            elif isinstance(val, (list, tuple)):
                moved = [
                    item.to(device) if isinstance(item, torch.Tensor) and item.device != device else item
                    for item in val
                ]
                if any(moved_item is not orig_item for moved_item, orig_item in zip(moved, val)):
                    g[key] = type(val)(moved)
        except Exception:
            pass


def _load_script(script_path: Path) -> dict:
    import transformers

    orig_generate = transformers.GenerationMixin.generate

    def _capped_generate(self, *args, **kwargs):
        kwargs["max_new_tokens"] = min(kwargs.get("max_new_tokens", 32), 32)
        return orig_generate(self, *args, **kwargs)

    transformers.GenerationMixin.generate = _capped_generate
    globals_dict = {"__name__": "__main__"}
    try:
        exec(compile(script_path.read_text(), script_path, "exec"), globals_dict)
    finally:
        transformers.GenerationMixin.generate = orig_generate
    return globals_dict


def _find_model_and_run_fn(globals_dict: dict):
    model = next((value for value in globals_dict.values() if isinstance(value, nn.Module)), None)
    run_fn = globals_dict.get("run_fn")
    if run_fn is None and model is not None:
        inputs = globals_dict.get("model_inputs") or globals_dict.get("inputs")
        if inputs is not None:
            def run_fn(m):
                m.generate(**inputs, max_new_tokens=32)
    return model, run_fn


def _benchmark_model(model: nn.Module, run_fn, warmup: int, runs: int) -> float:
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            run_fn(model)
        torch.cuda.synchronize()
        latencies = []
        for _ in range(runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run_fn(model)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
    return sum(latencies) / len(latencies)


def _set_submodule(model: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_mod)


def _resolve_user_script(workspace_dir: Path, user_script: str | None) -> Path:
    benchmark_dir = workspace_dir / "benchmark"
    if user_script is not None:
        path = Path(user_script)
        if not path.is_absolute():
            path = benchmark_dir / user_script
        return path

    preferred = benchmark_dir / f"{workspace_dir.name}.py"
    if preferred.exists():
        return preferred

    candidates = [
        path for path in benchmark_dir.glob("*.py")
        if path.name != "benchmark.py"
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(
        f"Could not resolve user script under {benchmark_dir}; pass --user-script explicitly."
    )


def _build_cases(workspace_dir: Path, user_script: Path) -> tuple[list[dict], list[dict]]:
    patcher = ModelPatcher(workspace_dir)
    kernels = patcher.discover_kernels()
    globals_dict = _load_script(user_script)
    model, run_fn = _find_model_and_run_fn(globals_dict)
    if model is None or run_fn is None:
        raise RuntimeError("Could not load model or run_fn from user script.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    _move_globals_to_device(globals_dict, device)

    all_cases: list[dict] = []
    selected_cases: list[dict] = []

    for module_type, variants in kernels.items():
        sorted_variants = sorted(
            variants,
            key=lambda item: (item.group_total_pct or item.percentage) * item.speedup,
            reverse=True,
        )
        targets = [
            (name, module)
            for name, module in model.named_modules()
            if type(module).__name__ == module_type
        ]
        for name, original in targets:
            compatible: list[dict] = []
            for info in sorted_variants:
                try:
                    model_new_cls = patcher.load_model_new_cls(info.kernel_path)
                    new_mod = patcher.make_model_new(model_new_cls, original)
                except Exception:
                    continue
                compatible.append(
                    {
                        "module_name": name,
                        "module_type": module_type,
                        "variant_idx": info.variant_idx,
                        "kernel_path": str(info.kernel_path),
                        "run_name": info.run_name,
                        "source_module_path": info.module_path,
                        "percentage": info.percentage,
                    }
                )
                del new_mod
            all_cases.extend(compatible)
            if compatible:
                selected_cases.append(compatible[0])

    del model
    return all_cases, selected_cases


def _run_worker(payload_path: Path) -> int:
    payload = json.loads(payload_path.read_text())
    workspace_dir = Path(payload["workspace_dir"])
    user_script = Path(payload["user_script"])
    warmup = int(payload["warmup"])
    runs = int(payload["runs"])
    deepcopy_model = bool(payload.get("deepcopy_model", False))
    patches = payload["patches"]

    result = {
        "status": "ok",
        "patches": patches,
        "deepcopy_model": deepcopy_model,
        "error": None,
        "traceback": None,
        "latency_ms": None,
    }

    try:
        patcher = ModelPatcher(workspace_dir)
        globals_dict = _load_script(user_script)
        model, run_fn = _find_model_and_run_fn(globals_dict)
        if model is None or run_fn is None:
            raise RuntimeError("Could not load model or run_fn from user script.")
        device = torch.device("cuda:0")
        model = model.to(device)
        _move_globals_to_device(globals_dict, device)

        named_modules = dict(model.named_modules())
        for patch_spec in patches:
            original = named_modules.get(patch_spec["module_name"])
            if original is None:
                raise KeyError(f"Module not found: {patch_spec['module_name']}")
            model_new_cls = patcher.load_model_new_cls(Path(patch_spec["kernel_path"]))
            new_mod = patcher.make_model_new(model_new_cls, original)
            _set_submodule(model, patch_spec["module_name"], new_mod)
            named_modules = dict(model.named_modules())

        if deepcopy_model:
            model = copy.deepcopy(model)

        latency_ms = _benchmark_model(model, run_fn, warmup=warmup, runs=runs)
        result["latency_ms"] = latency_ms
    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()

    print(json.dumps(result, ensure_ascii=True))
    return 0 if result["status"] == "ok" else 1


def _launch_worker(script_path: Path, payload: dict, timeout: int) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(payload, handle)
        payload_path = Path(handle.name)

    env = dict(os.environ)
    env.setdefault("CUDA_LAUNCH_BLOCKING", "1")
    cmd = [sys.executable, str(script_path), "--worker-payload", str(payload_path)]
    try:
        completed = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=str(script_path.parent.parent),
        )
    except subprocess.TimeoutExpired as exc:
        payload_path.unlink(missing_ok=True)
        return {
            "status": "timeout",
            "error": f"Timed out after {timeout}s",
            "stdout": exc.stdout,
            "stderr": exc.stderr,
        }

    payload_path.unlink(missing_ok=True)

    stdout = (completed.stdout or "").strip().splitlines()
    stderr = completed.stderr or ""
    parsed = None
    for line in reversed(stdout):
        try:
            parsed = json.loads(line)
            break
        except json.JSONDecodeError:
            continue

    if parsed is None:
        return {
            "status": "error",
            "error": "Worker did not emit JSON result",
            "stdout": completed.stdout,
            "stderr": stderr,
            "returncode": completed.returncode,
        }

    parsed["stdout"] = completed.stdout
    parsed["stderr"] = stderr
    parsed["returncode"] = completed.returncode
    return parsed


def _first_failing_prefix(script_path: Path, base_payload: dict, selected_cases: list[dict], timeout: int) -> dict | None:
    for index in range(1, len(selected_cases) + 1):
        payload = dict(base_payload)
        payload["patches"] = selected_cases[:index]
        result = _launch_worker(script_path, payload, timeout)
        if result.get("status") != "ok":
            return {
                "prefix_len": index,
                "failing_patch": selected_cases[index - 1],
                "result": result,
            }
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect illegal-memory-access patch kernels")
    parser.add_argument("workspace", nargs="?", help="Workspace directory, e.g. workspace/resnet-50")
    parser.add_argument("--user-script", type=str, default=None, help="Benchmark user script path or name")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup runs per worker")
    parser.add_argument("--runs", type=int, default=2, help="Measured runs per worker")
    parser.add_argument("--timeout", type=int, default=180, help="Timeout per worker in seconds")
    parser.add_argument("--report", type=str, default=None, help="Optional JSON report path")
    parser.add_argument("--worker-payload", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_payload is not None:
        return _run_worker(Path(args.worker_payload))

    if args.workspace is None:
        parser.error("workspace is required unless --worker-payload is used")

    workspace_dir = Path(args.workspace)
    if not workspace_dir.is_absolute():
        workspace_dir = (Path.cwd() / workspace_dir).resolve()
    user_script = _resolve_user_script(workspace_dir, args.user_script)
    script_path = Path(__file__).resolve()

    all_cases, selected_cases = _build_cases(workspace_dir, user_script)
    print(f"Resolved user script: {user_script}")
    print(f"Compatible patch cases: {len(all_cases)}")
    print(f"Selected patch cases:   {len(selected_cases)}")

    base_payload = {
        "workspace_dir": str(workspace_dir),
        "user_script": str(user_script),
        "warmup": args.warmup,
        "runs": args.runs,
    }

    single_results = []
    for case in all_cases:
        payload = dict(base_payload)
        payload["patches"] = [case]
        payload["deepcopy_model"] = True
        result = _launch_worker(script_path, payload, args.timeout)
        entry = {
            "case": case,
            "result": result,
        }
        single_results.append(entry)
        status = result.get("status")
        detail = result.get("error") or f"latency={result.get('latency_ms'):.3f} ms"
        print(
            f"[{status}] {case['module_name']} :: v{case['variant_idx']}"
            f" ({case['run_name']}) -> {detail}"
        )

    payload = dict(base_payload)
    payload["patches"] = selected_cases
    payload["deepcopy_model"] = True
    selected_result = _launch_worker(script_path, payload, args.timeout)
    print(f"[selected/{selected_result.get('status')}] {selected_result.get('error') or selected_result.get('latency_ms')}")

    failing_prefix = None
    if selected_result.get("status") != "ok" and selected_cases:
        failing_prefix = _first_failing_prefix(script_path, base_payload | {"deepcopy_model": True}, selected_cases, args.timeout)
        if failing_prefix is not None:
            patch = failing_prefix["failing_patch"]
            print(
                "[prefix-fail] "
                f"prefix_len={failing_prefix['prefix_len']} first_suspect={patch['module_name']} "
                f"v{patch['variant_idx']} ({patch['run_name']})"
            )

    report = {
        "workspace_dir": str(workspace_dir),
        "user_script": str(user_script),
        "single_results": single_results,
        "selected_cases": selected_cases,
        "selected_result": selected_result,
        "failing_prefix": failing_prefix,
    }

    report_path = Path(args.report) if args.report else workspace_dir / "benchmark" / "illegal_kernel_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report saved to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())