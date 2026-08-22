#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoTokenizer, MambaForCausalLM
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm4llm.lm_prompts import make_truncated_inputs
from llm4llm.lm_registry import COMMON_DECODES, STATE_PREFILLS, get_env_value, get_model_path

MODEL_KEY = "mamba-130m-hf"
MODEL_PATH = get_model_path(MODEL_KEY)
DEFAULT_FASTPATH_PYTHON = get_env_value(
    "LLM4LLM_MAMBA_FASTPATH_PYTHON",
)
FULL_MODES = [
    "eager",
]
EXTRA_BASELINE_MODES: list[str] = []
BASE_VARIANTS = ["baseline", "patched"]
FASTPATH_VARIANT = "fastpath-baseline"
ALL_VARIANTS = BASE_VARIANTS + [FASTPATH_VARIANT]


def _probe_fast_path_status() -> dict[str, Any]:
    from transformers.models.mamba import modeling_mamba as mm

    status: dict[str, Any] = {
        'mamba_ssm_available': bool(getattr(mm, 'is_mamba_ssm_available', lambda: False)()),
        'causal_conv1d_available': bool(getattr(mm, 'is_causal_conv1d_available', lambda: False)()),
        'selective_scan_loaded': getattr(mm, 'selective_scan_fn', None) is not None,
        'mamba_inner_loaded': getattr(mm, 'mamba_inner_fn', None) is not None,
        'causal_conv1d_loaded': False,
        'causal_conv1d_update_loaded': False,
    }
    lazy_loader = getattr(mm, '_lazy_load_causal_conv1d', None)
    if lazy_loader is not None:
        try:
            conv_fn, conv_update = lazy_loader()
        except Exception as exc:
            status['causal_conv1d_load_error'] = str(exc)
        else:
            status['causal_conv1d_loaded'] = conv_fn is not None
            status['causal_conv1d_update_loaded'] = conv_update is not None

    missing: list[str] = []
    if not status['mamba_ssm_available']:
        missing.append('mamba_ssm')
    if not status['causal_conv1d_available']:
        missing.append('causal_conv1d')
    if not status['selective_scan_loaded']:
        missing.append('selective_scan_fn')
    if not status['mamba_inner_loaded']:
        missing.append('mamba_inner_fn')
    if not status['causal_conv1d_loaded']:
        missing.append('causal_conv1d_fn')
    if not status['causal_conv1d_update_loaded']:
        missing.append('causal_conv1d_update')
    status['missing'] = missing
    status['enabled'] = not missing
    return status


def _format_fast_path_status(label: str, result: dict[str, Any] | None) -> str | None:
    if result is None:
        return None
    status = result.get('fast_path_status')
    if not isinstance(status, dict):
        return f"- `{label}` Fast path enabled: `unknown`."
    enabled = 'yes' if status.get('enabled') else 'no'
    missing = status.get('missing') or []
    suffix = '' if not missing else f"; missing: `{', '.join(str(item) for item in missing)}`"
    return f"- `{label}` Fast path enabled: `{enabled}`{suffix}."


def _cleanup(*objs: Any) -> None:
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_token_id(tokenizer: AutoTokenizer) -> int:
    token_id = tokenizer.bos_token_id
    if token_id is None:
        token_id = tokenizer.eos_token_id
    if token_id is None:
        token_id = 1
    return int(token_id)


def _make_inputs(tokenizer: AutoTokenizer, device: torch.device, prefill_len: int) -> dict[str, torch.Tensor]:
    return make_truncated_inputs(tokenizer, prefill_len, add_special_tokens=True, device=device)


def _bench_generate(model: nn.Module, inputs: dict[str, torch.Tensor], decode_steps: int, warmup: int, runs: int) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            model.generate(**inputs, max_new_tokens=decode_steps, use_cache=True, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model.generate(**inputs, max_new_tokens=decode_steps, use_cache=True, do_sample=False)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / runs


def _prepare_model(
    variant: str,
    workspace: Path,
    model_path: str,
    dtype: torch.dtype,
    device: torch.device,
    patch_correctness_rel_err_threshold: float,
) -> tuple[nn.Module, dict[str, int] | None]:
    model = MambaForCausalLM.from_pretrained(model_path, dtype=dtype, local_files_only=True).eval().to(device)
    patch_counts = None
    if variant == "patched":
        from llm4llm.patcher import ModelPatcher

        patcher = ModelPatcher(workspace, retain_originals=False)
        patch_counts = patcher.patch(
            model,
            min_context_speedup=1.0,
            correctness_rel_err_threshold=patch_correctness_rel_err_threshold,
        )
    return model, patch_counts


def _run_worker(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    workspace = Path(args.workspace).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    device = torch.device("cuda:0")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)

    model, patch_counts = _prepare_model(
        args.variant,
        workspace,
        args.model_path,
        dtype,
        device,
        args.patch_correctness_rel_err_threshold,
    )
    fast_path_status = _probe_fast_path_status()
    prepared_model = model

    rows: list[dict[str, object]] = []
    print(f"variant={args.variant} mode={args.mode} dtype={args.dtype}")
    if patch_counts is not None:
        print(f"patch_counts={patch_counts}")
    print(f"fast_path_enabled={fast_path_status['enabled']} missing={fast_path_status['missing']}")
    print(f"{'prefill':>8} {'decode':>8} {'latency_ms':>12}")
    print("-" * 34)

    try:
        for prefill_len in args.prefill_lens:
            inputs = _make_inputs(tokenizer, device, prefill_len)
            for decode_steps in args.decode_steps:
                try:
                    ms = _bench_generate(prepared_model, inputs, decode_steps, args.warmup, args.runs)
                    rows.append({
                        "prefill_len": prefill_len,
                        "decode_steps": decode_steps,
                        "latency_ms": ms,
                    })
                    print(f"{prefill_len:>8} {decode_steps:>8} {ms:>12.3f}")
                except Exception as e:
                    rows.append({
                        "prefill_len": prefill_len,
                        "decode_steps": decode_steps,
                        "error": str(e),
                    })
                    print(f"{prefill_len:>8} {decode_steps:>8} {'ERR':>12}  {e}")
    finally:
        result = {
            "python": sys.executable,
            "variant": args.variant,
            "mode": args.mode,
            "workspace": str(workspace),
            "model_path": args.model_path,
            "dtype": args.dtype,
            "warmup": args.warmup,
            "runs": args.runs,
            "patch_counts": patch_counts,
            "fast_path_enabled": fast_path_status['enabled'],
            "fast_path_status": fast_path_status,
            "rows": rows,
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        output_path.write_text(json.dumps(result, indent=2))
        print(f"saved={output_path}")
        _cleanup(prepared_model, model)


def _label(variant: str, mode: str) -> str:
    return f"{variant}/{mode}"


def _sanitize(name: str) -> str:
    return name.replace("/", "__")


def _run_subprocess(script_path: Path, python_exec: str, variant: str, mode: str, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    out_path = out_dir / f"{_sanitize(_label(variant, mode))}.json"
    cmd = [
        python_exec,
        str(script_path),
        "--worker",
        "--variant",
        variant,
        "--mode",
        mode,
        "--workspace",
        args.workspace,
        "--model-path",
        args.model_path,
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "--dtype",
        args.dtype,
        "--patch-correctness-rel-err-threshold",
        str(args.patch_correctness_rel_err_threshold),
        "--output",
        str(out_path),
        "--prefill-lens",
        *[str(x) for x in args.prefill_lens],
        "--decode-steps",
        *[str(x) for x in args.decode_steps],
    ]
    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)
    return json.loads(out_path.read_text())


def _best_extra_baseline(results: dict[str, dict[str, Any]], prefill: int, decode: int, active_modes: list[str]) -> tuple[str | None, float | None]:
    best_label = None
    best_ms = None
    for mode in EXTRA_BASELINE_MODES:
        if mode not in active_modes:
            continue
        result = results.get(_label("baseline", mode))
        if result is None:
            continue
        row = _lookup_row(result, prefill, decode)
        if row is None or row.get("latency_ms") is None:
            continue
        ms = float(row["latency_ms"])
        if best_ms is None or ms < best_ms:
            best_ms = ms
            best_label = _label("baseline", mode)
    return best_label, best_ms


def _lookup_row(result: dict[str, Any] | None, prefill: int, decode: int) -> dict[str, Any] | None:
    if result is None:
        return None
    for row in result.get("rows", []):
        if int(row.get("prefill_len", -1)) == prefill and int(row.get("decode_steps", -1)) == decode:
            return row
    return None


def _format_cell(row: dict[str, Any] | None) -> str:
    if row is None:
        return "ERR"
    ms = row.get("latency_ms")
    if ms is not None:
        return f"{float(ms):.3f}"
    return "ERR"


def _collect_failures(results: dict[str, dict[str, Any]]) -> list[tuple[str, int, int, str]]:
    failures = []
    for label, result in results.items():
        err_rows = [r for r in result.get("rows", []) if "error" in r]
        if not err_rows:
            continue
        first = err_rows[0]
        failures.append((label, len(err_rows), len(result.get("rows", [])), str(first["error"])))
    return failures


def _write_results_csv(out_path: Path, results: dict[str, dict[str, Any]], labels: list[str]) -> None:
    fieldnames = [
        "prefill_len",
        "decode_steps",
        "variant",
        "mode",
        "latency_ms",
        "error",
        "fast_path_enabled",
        "fast_path_status",
        "python",
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for label in labels:
            result = results.get(label)
            if result is None:
                continue
            variant, mode = label.split("/", 1)
            fast_path_status = result.get("fast_path_status")
            for row in result.get("rows", []):
                writer.writerow(
                    {
                        "prefill_len": row.get("prefill_len", ""),
                        "decode_steps": row.get("decode_steps", ""),
                        "variant": variant,
                        "mode": mode,
                        "latency_ms": "" if row.get("latency_ms") is None else f"{float(row['latency_ms']):.6f}",
                        "error": row.get("error", ""),
                        "fast_path_enabled": result.get("fast_path_enabled", ""),
                        "fast_path_status": "" if fast_path_status is None else json.dumps(fast_path_status, sort_keys=True),
                        "python": result.get("python", ""),
                    }
                )


def _write_outputs(workspace: Path, results: dict[str, dict[str, Any]], args: argparse.Namespace) -> None:
    active_modes = list(args.modes)
    active_variants = list(args.variants)
    if args.include_fastpath:
        active_variants.append(FASTPATH_VARIANT)
    has_fastpath = results.get(_label(FASTPATH_VARIANT, "eager")) is not None

    out_dir = workspace / "benchmark" / "full_patch"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "worker_runs").mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "mamba_e2e_report.md"
    results_csv = out_dir / "mamba_e2e_results.csv"

    report_lines = [
        "# Mamba-130M benchmark report",
        "",
        f"Source: `{results_csv.name}`",
        "",
        "## Full latency table (ms)",
        "",
    ]
    mode_header = " | ".join(active_modes)
    mode_align = " | ".join(["---:"] * len(active_modes))
    for variant in active_variants:
        title = variant
        if variant == FASTPATH_VARIANT:
            title = f"{variant} (external env)"
        report_lines.append(f"### {title}")
        report_lines.append("")
        report_lines.append(f"| Prefill | Decode | {mode_header} |")
        report_lines.append(f"| --- | ---: | {mode_align} |")
        for prefill in args.prefill_lens:
            for decode in args.decode_steps:
                row_cells = []
                for mode in active_modes:
                    result = results.get(_label(variant, mode))
                    row = _lookup_row(result, prefill, decode)
                    row_cells.append(_format_cell(row))
                report_lines.append(f"| {prefill} | {decode} | " + " | ".join(row_cells) + " |")
        report_lines.append("")

    failures = _collect_failures(results)
    if failures:
        report_lines.extend(["## Failures", ""])
        for label, n_fail, total, err in failures:
            report_lines.append(f"- `{label}`: `{n_fail}/{total}` failed. First error: `{err}`")
        report_lines.append("")

    environment_lines = [
        line
        for line in (
            _format_fast_path_status(_label('baseline', 'eager'), results.get(_label('baseline', 'eager'))),
            _format_fast_path_status(_label('patched', 'eager'), results.get(_label('patched', 'eager'))),
            _format_fast_path_status(_label(FASTPATH_VARIANT, 'eager'), results.get(_label(FASTPATH_VARIANT, 'eager'))),
        )
        if line is not None
    ]
    if has_fastpath:
        fastpath_python = results[_label(FASTPATH_VARIANT, "eager")].get("python", args.fastpath_python)
        environment_lines.append(f"- `{FASTPATH_VARIANT}/eager` was measured with external Python: `{fastpath_python}`.")
        environment_lines.append("- Interpret it as a stronger vendor-style baseline, not the same-stack result as the main method.")
    if environment_lines:
        report_lines.extend(["## Environment note", "", *environment_lines, ""])

    summary_header = "| Prefill | Decode | Eager | Ours | FastPath | Best baseline | Best baseline latency | Best method | Best latency |"
    summary_align = "| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |"
    report_lines.extend(["## Method summary", "", summary_header, summary_align])
    speedup_lines = ["", "## Speedup vs Eager", "", "| Prefill | Decode | Ours | FastPath | Best baseline | Ours vs FastPath |", "| --- | ---: | ---: | ---: | ---: | ---: |"]

    for prefill in args.prefill_lens:
        for decode in args.decode_steps:
            eager_row = _lookup_row(results.get(_label('baseline', 'eager')), prefill, decode)
            ours_row = _lookup_row(results.get(_label('patched', 'eager')), prefill, decode)
            fastpath_row = _lookup_row(results.get(_label(FASTPATH_VARIANT, 'eager')), prefill, decode)

            eager_ms = float(eager_row["latency_ms"]) if eager_row and eager_row.get("latency_ms") is not None else None
            ours_ms = float(ours_row["latency_ms"]) if ours_row and ours_row.get("latency_ms") is not None else None
            fastpath_ms = float(fastpath_row["latency_ms"]) if fastpath_row and fastpath_row.get("latency_ms") is not None else None

            baseline_candidates = [(name, ms) for name, ms in (("Eager", eager_ms), ("FastPath", fastpath_ms)) if ms is not None]
            if baseline_candidates:
                best_baseline_method, best_baseline_ms = min(baseline_candidates, key=lambda item: item[1])
            else:
                best_baseline_method, best_baseline_ms = "", None

            candidates = []
            for name, ms in (("Eager", eager_ms), ("Ours", ours_ms), ("FastPath", fastpath_ms)):
                if ms is not None:
                    candidates.append((name, ms))
            best_method, best_latency = min(candidates, key=lambda item: item[1]) if candidates else ("", None)

            row_line = (
                f"| {prefill} | {decode} | "
                f"{'ERR' if eager_ms is None else f'{eager_ms:.3f}'} | "
                f"{'ERR' if ours_ms is None else f'{ours_ms:.3f}'} | "
                f"{'ERR' if fastpath_ms is None else f'{fastpath_ms:.3f}'} | "
                f"{best_baseline_method or 'ERR'} | "
                f"{'ERR' if best_baseline_ms is None else f'{best_baseline_ms:.3f}'} | "
                f"{best_method or 'ERR'} | "
                f"{'ERR' if best_latency is None else f'{best_latency:.3f}'} |"
            )
            report_lines.append(row_line)

            fastpath_speed = "" if eager_ms is None or fastpath_ms is None else f"{eager_ms / fastpath_ms:.3f}x"
            ours_speed = "" if eager_ms is None or ours_ms is None else f"{eager_ms / ours_ms:.3f}x"
            best_baseline_speed = "" if eager_ms is None or best_baseline_ms is None else f"{eager_ms / best_baseline_ms:.3f}x"
            ours_vs_fastpath = "" if fastpath_ms is None or ours_ms is None else f"{fastpath_ms / ours_ms:.3f}x"
            speedup_lines.append(
                f"| {prefill} | {decode} | {ours_speed or 'ERR'} | {fastpath_speed or 'ERR'} | {best_baseline_speed or 'ERR'} | {ours_vs_fastpath or 'ERR'} |"
            )

    report_lines.extend(speedup_lines)
    report_path.write_text("\n".join(report_lines) + "\n")

    csv_labels: list[str] = []
    for variant in active_variants:
        for mode in active_modes:
            label = _label(variant, mode)
            if label in results:
                csv_labels.append(label)
    _write_results_csv(results_csv, results, csv_labels)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Canonical Mamba-130M E2E benchmark")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--rebuild-from-workers", action="store_true", help="regenerate canonical outputs from worker_runs without rerunning benchmark workers")
    parser.add_argument("--variant", choices=ALL_VARIANTS)
    parser.add_argument("--mode", choices=FULL_MODES)
    parser.add_argument("--workspace", type=str, default="workspace/mamba-130m-hf")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--prefill-lens", type=int, nargs="+", default=list(STATE_PREFILLS))
    parser.add_argument("--decode-steps", type=int, nargs="+", default=list(COMMON_DECODES))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16"])
    parser.add_argument(
        "--patch-correctness-rel-err-threshold",
        type=float,
        default=0.05,
        help="Maximum per-layer relative error allowed when accepting a patched kernel.",
    )
    parser.add_argument("--output", type=str)
    parser.add_argument("--variants", type=str, nargs="+", choices=BASE_VARIANTS, default=BASE_VARIANTS)
    parser.add_argument("--modes", type=str, nargs="+", choices=FULL_MODES, default=FULL_MODES)
    fastpath_group = parser.add_mutually_exclusive_group()
    fastpath_group.add_argument("--include-fastpath", dest="include_fastpath", action="store_true", help="Include the external fast-path baseline")
    fastpath_group.add_argument("--no-fastpath", dest="include_fastpath", action="store_false", help="Disable the external fast-path baseline")
    parser.set_defaults(include_fastpath=None)
    parser.add_argument("--fastpath-python", type=str, default=DEFAULT_FASTPATH_PYTHON)
    return parser


def _load_worker_results(worker_dir: Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    if not worker_dir.exists():
        return results
    for path in sorted(worker_dir.glob("*.json")):
        payload = json.loads(path.read_text())
        label = f"{payload['variant']}/{payload['mode']}"
        results[label] = payload
    return results


def _load_worker_results_or_fail(worker_dir: Path) -> dict[str, dict[str, Any]]:
    results = _load_worker_results(worker_dir)
    if not results:
        raise SystemExit(f"no worker JSON files found in {worker_dir}")
    return results


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.include_fastpath is None:
        args.include_fastpath = bool(args.fastpath_python)
    if args.include_fastpath and not args.fastpath_python:
        parser.error(
            "--include-fastpath requires --fastpath-python or "
            "LLM4LLM_MAMBA_FASTPATH_PYTHON"
        )

    if args.worker:
        if args.variant is None or args.mode is None or args.output is None:
            raise SystemExit("--worker requires --variant --mode --output")
        _run_worker(args)
        return

    workspace = Path(args.workspace).resolve()
    out_dir = workspace / "benchmark" / "full_patch" / "worker_runs"

    if args.rebuild_from_workers:
        results = _load_worker_results_or_fail(out_dir)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        script_path = Path(__file__).resolve()
        results: dict[str, dict[str, Any]] = {}
        for variant in args.variants:
            for mode in args.modes:
                result = _run_subprocess(script_path, sys.executable, variant, mode, args, out_dir)
                results[_label(variant, mode)] = result
        if args.include_fastpath:
            result = _run_subprocess(script_path, args.fastpath_python, FASTPATH_VARIANT, "eager", args, out_dir)
            results[_label(FASTPATH_VARIANT, "eager")] = result

    _write_outputs(workspace, results, args)
    print(f"saved report to {workspace / 'benchmark' / 'full_patch'}")


if __name__ == "__main__":
    main()
