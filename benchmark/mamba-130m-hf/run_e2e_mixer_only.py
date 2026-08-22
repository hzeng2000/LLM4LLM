#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm4llm.lm_prompts import make_truncated_inputs

_BASE_SCRIPT = Path(__file__).with_name("run_e2e.py")
_BASE_SPEC = importlib.util.spec_from_file_location("_mamba_run_e2e_base", _BASE_SCRIPT)
if _BASE_SPEC is None or _BASE_SPEC.loader is None:
    raise RuntimeError(f"Failed to load base benchmark script: {_BASE_SCRIPT}")
_BASE = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_BASE)

MODEL_PATH = _BASE.MODEL_PATH
DEFAULT_FASTPATH_PYTHON = _BASE.DEFAULT_FASTPATH_PYTHON
FULL_MODES = _BASE.FULL_MODES
FASTPATH_VARIANT = _BASE.FASTPATH_VARIANT
BASE_VARIANTS = ["baseline", "patched_mixer_only"]
ALL_VARIANTS = BASE_VARIANTS + [FASTPATH_VARIANT]
MIXER_KERNEL_FAMILIES = frozenset({"MambaMixerPrefill", "MambaMixerDecode"})
MIXER_MODULE_TYPE = "MambaMixer"


def filter_mixer_kernels(kernels: dict[str, list[Any]]) -> dict[str, list[Any]]:
    return {name: variants for name, variants in kernels.items() if name in MIXER_KERNEL_FAMILIES}


def _filter_mixer_plan(plan: list[Any]) -> list[Any]:
    return [entry for entry in plan if getattr(entry, "module_type", None) == MIXER_MODULE_TYPE]


def _prepare_model(
    variant: str,
    workspace: Path,
    model_path: str,
    dtype_name: str,
    device: torch.device,
    patch_correctness_rel_err_threshold: float,
):
    dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16
    model = _BASE.MambaForCausalLM.from_pretrained(model_path, dtype=dtype, local_files_only=True).eval().to(device)
    patch_counts = None
    if variant == "patched_mixer_only":
        from llm4llm.patcher import ModelPatcher

        patcher = ModelPatcher(workspace, retain_originals=False)
        kernels = filter_mixer_kernels(patcher.discover_kernels())
        plan, _ = patcher.select_patch_plan(
            model,
            kernels=kernels,
            min_context_speedup=1.0,
            correctness_rel_err_threshold=patch_correctness_rel_err_threshold,
        )
        patch_counts = patcher.apply_patch_plan(model, _filter_mixer_plan(plan))
    return model, patch_counts


def _run_worker(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    workspace = Path(args.workspace).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    tokenizer = _BASE.AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model, patch_counts = _prepare_model(
        args.variant,
        workspace,
        args.model_path,
        args.dtype,
        device,
        args.patch_correctness_rel_err_threshold,
    )
    fast_path_status = _BASE._probe_fast_path_status()
    rows: list[dict[str, object]] = []

    print(f"variant={args.variant} mode={args.mode} dtype={args.dtype}")
    if patch_counts is not None:
        print(f"patch_counts={patch_counts}")
    print(f"fast_path_enabled={fast_path_status['enabled']} missing={fast_path_status['missing']}")
    print(f"{'prefill':>8} {'decode':>8} {'latency_ms':>12}")
    print("-" * 34)

    try:
        for prefill_len in args.prefill_lens:
            inputs = make_truncated_inputs(tokenizer, prefill_len, add_special_tokens=True, device=device)
            for decode_steps in args.decode_steps:
                try:
                    ms = _BASE._bench_generate(model, inputs, decode_steps, args.warmup, args.runs)
                    rows.append(
                        {
                            "prefill_len": prefill_len,
                            "decode_steps": decode_steps,
                            "latency_ms": ms,
                        }
                    )
                    print(f"{prefill_len:>8} {decode_steps:>8} {ms:>12.3f}")
                except Exception as exc:
                    rows.append(
                        {
                            "prefill_len": prefill_len,
                            "decode_steps": decode_steps,
                            "error": str(exc),
                        }
                    )
                    print(f"{prefill_len:>8} {decode_steps:>8} {'ERR':>12}  {exc}")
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
            "fast_path_enabled": fast_path_status["enabled"],
            "fast_path_status": fast_path_status,
            "rows": rows,
            "cuda_device": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }
        output_path.write_text(json.dumps(result, indent=2))
        print(f"saved={output_path}")
        _BASE._cleanup(model)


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


def _lookup_row(result: dict[str, Any] | None, prefill: int, decode: int) -> dict[str, Any] | None:
    return _BASE._lookup_row(result, prefill, decode)


def _result_ms(results: dict[str, dict[str, Any]], label: str, prefill: int, decode: int) -> float | None:
    row = _lookup_row(results.get(label), prefill, decode)
    if row is None:
        return None
    ms = row.get("latency_ms")
    return None if ms is None else float(ms)


def _speedup_string(base: float | None, candidate: float | None) -> str:
    if base is None or candidate is None or candidate <= 0:
        return ""
    return f"{base / candidate:.3f}x"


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
    out_dir = workspace / "benchmark" / "mixer_only"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "worker_runs").mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "mamba_mixer_only_report.md"
    results_csv = out_dir / "mamba_mixer_only_results.csv"

    variant_columns = ["baseline"]
    if args.include_fastpath:
        variant_columns.append(FASTPATH_VARIANT)
    variant_columns.append("patched_mixer_only")

    report_lines = [
        "# Mamba-130M mixer-only benchmark report",
        "",
        f"Source: `{results_csv.name}`",
        "",
        "## Full latency table (ms)",
        "",
    ]
    for prefill in args.prefill_lens:
        report_lines.append(f"### Prefill={prefill}")
        report_lines.append("")
        report_lines.append("| Decode | " + " | ".join(f"{variant}/eager" for variant in variant_columns) + " |")
        report_lines.append("| --- | " + " | ".join(["---:"] * len(variant_columns)) + " |")
        for decode in args.decode_steps:
            row_cells = [str(decode)]
            for variant in variant_columns:
                row = _lookup_row(results.get(_label(variant, "eager")), prefill, decode)
                if row is None or row.get("latency_ms") is None:
                    row_cells.append("ERR")
                else:
                    row_cells.append(f"{float(row['latency_ms']):.3f}")
            report_lines.append("| " + " | ".join(row_cells) + " |")
        report_lines.append("")

    summary_header = "| Prefill | Decode | Eager | FastPath | Ours-MixerOnly | Best baseline | Best baseline latency | Best method | Best latency |"
    summary_align = "| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |"
    report_lines.extend(["## Method summary", "", summary_header, summary_align])

    speedup_lines: list[str] = []
    for prefill in args.prefill_lens:
        for decode in args.decode_steps:
            eager_ms = _result_ms(results, "baseline/eager", prefill, decode)
            fastpath_ms = _result_ms(results, f"{FASTPATH_VARIANT}/eager", prefill, decode)
            mixer_only_ms = _result_ms(results, "patched_mixer_only/eager", prefill, decode)

            baseline_candidates = [(name, ms) for name, ms in (("Eager", eager_ms), ("FastPath", fastpath_ms)) if ms is not None]
            if baseline_candidates:
                best_baseline_method, best_baseline_ms = min(baseline_candidates, key=lambda item: item[1])
            else:
                best_baseline_method, best_baseline_ms = "", None
            candidates = [
                (name, ms)
                for name, ms in (("Eager", eager_ms), ("FastPath", fastpath_ms), ("Ours-MixerOnly", mixer_only_ms))
                if ms is not None
            ]
            best_method, best_latency_ms = min(candidates, key=lambda item: item[1]) if candidates else ("", None)

            row_line = (
                f"| {prefill} | {decode} | "
                f"{'ERR' if eager_ms is None else f'{eager_ms:.3f}'} | "
                f"{'ERR' if fastpath_ms is None else f'{fastpath_ms:.3f}'} | "
                f"{'ERR' if mixer_only_ms is None else f'{mixer_only_ms:.3f}'} | "
                f"{best_baseline_method or 'ERR'} | "
                f"{'ERR' if best_baseline_ms is None else f'{best_baseline_ms:.3f}'} | "
                f"{best_method or 'ERR'} | "
                f"{'ERR' if best_latency_ms is None else f'{best_latency_ms:.3f}'} |"
            )
            report_lines.append(row_line)
            speedup_lines.append(
                f"| {prefill} | {decode} | "
                f"{_speedup_string(eager_ms, fastpath_ms) or 'ERR'} | "
                f"{_speedup_string(eager_ms, mixer_only_ms) or 'ERR'} | "
                f"{_speedup_string(eager_ms, best_baseline_ms) or 'ERR'} | "
                f"{'' if fastpath_ms is None or mixer_only_ms is None else f'{fastpath_ms / mixer_only_ms:.3f}x'} |"
            )

    report_lines.extend(["", "## Speedup vs Eager", "", "| Prefill | Decode | FastPath | Ours-MixerOnly | Best baseline | Ours vs FastPath |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    report_lines.extend(speedup_lines)

    environment_lines = [
        line
        for line in (
            _BASE._format_fast_path_status(_label("baseline", "eager"), results.get(_label("baseline", "eager"))),
            _BASE._format_fast_path_status(_label("patched_mixer_only", "eager"), results.get(_label("patched_mixer_only", "eager"))),
            _BASE._format_fast_path_status(_label(FASTPATH_VARIANT, "eager"), results.get(_label(FASTPATH_VARIANT, "eager"))),
        )
        if line is not None
    ]
    if args.include_fastpath:
        fastpath_result = results.get(_label(FASTPATH_VARIANT, "eager"))
        default_fastpath_python = getattr(args, "fastpath_python", DEFAULT_FASTPATH_PYTHON)
        fastpath_python = default_fastpath_python if fastpath_result is None else fastpath_result.get("python", default_fastpath_python)
        environment_lines.append(f"- {FASTPATH_VARIANT}/eager was measured with external Python: {fastpath_python}.")
        environment_lines.append("- Interpret it as a stronger vendor-style baseline, not the same-stack result as the main method.")

    if environment_lines:
        report_lines.extend(["", "## Environment note", "", *environment_lines])

    report_path.write_text("\n".join(report_lines) + "\n")

    csv_labels: list[str] = []
    for variant in variant_columns:
        label = _label(variant, "eager")
        if label in results:
            csv_labels.append(label)
    _write_results_csv(results_csv, results, csv_labels)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mamba-130M mixer-only E2E benchmark")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--rebuild-from-workers", action="store_true", help="regenerate canonical outputs from worker_runs without rerunning benchmark workers")
    parser.add_argument("--variant", choices=ALL_VARIANTS)
    parser.add_argument("--mode", choices=FULL_MODES)
    parser.add_argument("--workspace", type=str, default="workspace/mamba-130m-hf")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--prefill-lens", type=int, nargs="+", default=list(_BASE.STATE_PREFILLS))
    parser.add_argument("--decode-steps", type=int, nargs="+", default=list(_BASE.COMMON_DECODES))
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
    out_dir = workspace / "benchmark" / "mixer_only" / "worker_runs"

    if args.rebuild_from_workers:
        results = _load_worker_results_or_fail(out_dir)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        script_path = Path(__file__).resolve()

        results: dict[str, dict[str, Any]] = {}
        for variant in BASE_VARIANTS:
            results[_label(variant, "eager")] = _run_subprocess(script_path, sys.executable, variant, "eager", args, out_dir)
        if args.include_fastpath:
            results[_label(FASTPATH_VARIANT, "eager")] = _run_subprocess(script_path, args.fastpath_python, FASTPATH_VARIANT, "eager", args, out_dir)

    _write_outputs(workspace, results, args)
    print(f"saved report to {workspace / 'benchmark' / 'mixer_only'}")


if __name__ == "__main__":
    main()
