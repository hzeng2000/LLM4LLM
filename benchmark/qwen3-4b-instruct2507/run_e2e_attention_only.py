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

_BASE_SCRIPT = Path(__file__).with_name("run_e2e.py")
_BASE_SPEC = importlib.util.spec_from_file_location("_qwen3_4b_run_e2e_base", _BASE_SCRIPT)
if _BASE_SPEC is None or _BASE_SPEC.loader is None:
    raise RuntimeError(f"Failed to load base benchmark script: {_BASE_SCRIPT}")
_BASE = importlib.util.module_from_spec(_BASE_SPEC)
_BASE_SPEC.loader.exec_module(_BASE)

MODEL_PATH = _BASE.MODEL_PATH
DEFAULT_TEXT = _BASE.DEFAULT_TEXT
FULL_MODES = ["eager"]
BASE_VARIANTS = ["baseline", "patched_attention_only"]
FASTPATH_VARIANTS = ["sdpa", "flash_attn_2"]
ALL_VARIANTS = BASE_VARIANTS + FASTPATH_VARIANTS
VARIANT_ATTN_IMPL = {
    "baseline": "eager",
    "patched_attention_only": "eager",
    "sdpa": "sdpa",
    "flash_attn_2": "flash_attention_2",
}
ATTENTION_KERNEL_FAMILIES = frozenset({"Qwen3AttentionPrefill", "Qwen3AttentionDecode"})
ATTENTION_MODULE_TYPE = "Qwen3Attention"


def filter_attention_kernels(kernels: dict[str, list[Any]]) -> dict[str, list[Any]]:
    return {name: variants for name, variants in kernels.items() if name in ATTENTION_KERNEL_FAMILIES}


def _filter_attention_plan(plan: list[Any]) -> list[Any]:
    return [entry for entry in plan if getattr(entry, "module_type", None) == ATTENTION_MODULE_TYPE]


def _prepare_model(variant: str, workspace: Path, model_path: str, dtype_name: str, device: torch.device):
    attn_impl = VARIANT_ATTN_IMPL[variant]
    model = _BASE._load_model(model_path, dtype_name, device, attn_impl=attn_impl)
    patch_counts = None
    if variant == "patched_attention_only":
        from llm4llm.patcher import ModelPatcher

        patcher = ModelPatcher(workspace, retain_originals=False)
        kernels = filter_attention_kernels(patcher.discover_kernels())
        plan, _ = patcher.select_patch_plan(model, kernels=kernels, min_context_speedup=1.0)
        patch_counts = patcher.apply_patch_plan(model, _filter_attention_plan(plan))
    return model, patch_counts


def _run_worker(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    workspace = Path(args.workspace).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    tokenizer = _BASE._load_tokenizer(args.model_path)
    model, patch_counts = _prepare_model(args.variant, workspace, args.model_path, args.dtype, device)
    rows: list[dict[str, object]] = []

    print(f"variant={args.variant} mode={args.mode} dtype={args.dtype}")
    if patch_counts is not None:
        print(f"patch_counts={patch_counts}")
    print(f"{'prefill':>8} {'decode':>8} {'latency_ms':>12}")
    print("-" * 34)

    try:
        for prefill_len in args.prefill_lens:
            inputs = _BASE._make_inputs(tokenizer, prefill_len, args.text, device)
            for decode_steps in args.decode_steps:
                try:
                    ms = _BASE._bench_generate(
                        model,
                        inputs,
                        decode_steps,
                        tokenizer.pad_token_id,
                        args.warmup,
                        args.runs,
                    )
                    row = {
                        "prefill_len": prefill_len,
                        "decode_steps": decode_steps,
                        "latency_ms": ms,
                    }
                    rows.append(row)
                    print(f"{prefill_len:>8} {decode_steps:>8} {ms:>12.3f}")
                except Exception as exc:
                    row = {
                        "prefill_len": prefill_len,
                        "decode_steps": decode_steps,
                        "error": str(exc),
                    }
                    rows.append(row)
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
        "--variant", variant,
        "--mode", mode,
        "--workspace", args.workspace,
        "--model-path", args.model_path,
        "--warmup", str(args.warmup),
        "--runs", str(args.runs),
        "--dtype", args.dtype,
        "--output", str(out_path),
        "--prefill-lens", *[str(x) for x in args.prefill_lens],
        "--decode-steps", *[str(x) for x in args.decode_steps],
        "--text", args.text,
    ]
    env = os.environ.copy()
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    preview = [*cmd[:18]]
    if "--text" in cmd:
        preview.extend(["--text", "<omitted>"])
    print("running:", " ".join(preview))
    subprocess.run(cmd, check=True, env=env)
    return json.loads(out_path.read_text())


def _lookup_row(result: dict[str, Any] | None, prefill: int, decode: int) -> dict[str, Any] | None:
    if result is None:
        return None
    for row in result.get("rows", []):
        if int(row.get("prefill_len", -1)) == prefill and int(row.get("decode_steps", -1)) == decode:
            return row
    return None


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


def _write_results_csv(results_csv: Path, results: dict[str, dict[str, Any]]) -> None:
    variant_order = {variant: idx for idx, variant in enumerate(ALL_VARIANTS)}
    rows: list[tuple[int, int, str, str, Any, str]] = []
    for label, result in results.items():
        variant, mode = label.split("/", 1)
        for row in result.get("rows", []):
            rows.append(
                (
                    int(row["prefill_len"]),
                    int(row["decode_steps"]),
                    variant,
                    mode,
                    row.get("latency_ms"),
                    "" if row.get("error") is None else str(row.get("error")),
                )
            )

    rows.sort(key=lambda item: (item[0], item[1], variant_order.get(item[2], 999), item[3]))
    with results_csv.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["prefill_len", "decode_steps", "variant", "mode", "latency_ms", "error"])
        for prefill, decode, variant, mode, latency_ms, error in rows:
            writer.writerow([
                prefill,
                decode,
                variant,
                mode,
                "" if latency_ms is None else float(latency_ms),
                error,
            ])


def _write_outputs(workspace: Path, results: dict[str, dict[str, Any]], args: argparse.Namespace) -> None:
    out_dir = workspace / "benchmark" / "attention_only"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "qwen3_attention_only_report.md"
    results_csv = out_dir / "qwen3_attention_only_results.csv"

    full_columns = ["baseline", "sdpa", "flash_attn_2", "patched_attention_only"]
    report_lines = [
        "# Qwen3-4B-Instruct-2507 attention-only benchmark report",
        "",
        f"Source: `{results_csv.name}`",
        "",
    ]
    summary_lines: list[str] = []
    speedup_lines: list[str] = []
    failures = _collect_failures(results)

    for prefill in args.prefill_lens:
        for decode in args.decode_steps:
            eager_ms = _result_ms(results, "baseline/eager", prefill, decode)
            sdpa_ms = _result_ms(results, "sdpa/eager", prefill, decode)
            flash_ms = _result_ms(results, "flash_attn_2/eager", prefill, decode)
            attn_only_ms = _result_ms(results, "patched_attention_only/eager", prefill, decode)

            baseline_candidates = [(name, ms) for name, ms in (("SDPA", sdpa_ms), ("FlashAttn2", flash_ms)) if ms is not None]
            if baseline_candidates:
                best_baseline_method, best_baseline_ms = min(baseline_candidates, key=lambda item: item[1])
            else:
                best_baseline_method, best_baseline_ms = "", None

            candidates = []
            for name, ms in (("Eager", eager_ms), ("SDPA", sdpa_ms), ("FlashAttn2", flash_ms), ("Ours-AttnOnly", attn_only_ms)):
                if ms is not None:
                    candidates.append((name, ms))
            best_method, best_latency = min(candidates, key=lambda item: item[1]) if candidates else ("", None)

            summary_lines.append(
                f"| {prefill} | {decode} | "
                f"{'ERR' if eager_ms is None else f'{eager_ms:.3f}'} | "
                f"{'ERR' if sdpa_ms is None else f'{sdpa_ms:.3f}'} | "
                f"{'ERR' if flash_ms is None else f'{flash_ms:.3f}'} | "
                f"{'ERR' if attn_only_ms is None else f'{attn_only_ms:.3f}'} | "
                f"{best_baseline_method or 'ERR'} | "
                f"{'ERR' if best_baseline_ms is None else f'{best_baseline_ms:.3f}'} | "
                f"{best_method or 'ERR'} | "
                f"{'ERR' if best_latency is None else f'{best_latency:.3f}'} |"
            )
            speedup_lines.append(
                f"| {prefill} | {decode} | "
                f"{_speedup_string(eager_ms, sdpa_ms)} | "
                f"{_speedup_string(eager_ms, flash_ms)} | "
                f"{_speedup_string(eager_ms, attn_only_ms)} | "
                f"{_speedup_string(eager_ms, best_baseline_ms)} |"
            )

    report_lines.extend([
        "## Method summary",
        "",
        "| Prefill | Decode | Eager | SDPA | FlashAttn2 | Ours-AttnOnly | Best baseline | Best baseline latency | Best method | Best latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |",
        *summary_lines,
        "",
        "## Full latency table",
        "",
    ])
    for prefill in args.prefill_lens:
        report_lines.append(f"### Prefill={prefill}")
        report_lines.append("")
        report_lines.append("| Decode | baseline/eager | sdpa/eager | flash_attn_2/eager | patched_attention_only/eager |")
        report_lines.append("| --- | ---: | ---: | ---: | ---: |")
        for decode in args.decode_steps:
            row_cells = [str(decode)]
            for variant in full_columns:
                row = _lookup_row(results.get(_label(variant, "eager")), prefill, decode)
                row_cells.append(_format_cell(row))
            report_lines.append("| " + " | ".join(row_cells) + " |")
        report_lines.append("")

    report_lines.extend([
        "## Speedup vs Eager",
        "",
        "| Prefill | Decode | SDPA | FlashAttn2 | Ours-AttnOnly | Best baseline |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *speedup_lines,
        "",
        "## Failures",
        "",
    ])
    if failures:
        for label, failed, total, msg in failures:
            report_lines.append(f"- `{label}` failed on `{failed}/{total}` points. First error: `{msg}`")
    else:
        report_lines.append("- None")

    report_path.write_text("\n".join(report_lines) + "\n")
    _write_results_csv(results_csv, results)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen3-4B attention-only E2E benchmark")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--workspace", type=str, default="workspace/Qwen3-4B-Instruct-2507")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--prefill-lens", type=int, nargs="+", default=list(_BASE.ATTENTION_PREFILLS))
    parser.add_argument("--decode-steps", type=int, nargs="+", default=list(_BASE.COMMON_DECODES))
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "bfloat16"])
    parser.add_argument("--text", type=str, default=DEFAULT_TEXT)
    parser.add_argument("--variant", type=str, choices=ALL_VARIANTS)
    parser.add_argument("--mode", type=str, choices=FULL_MODES)
    parser.add_argument("--output", type=str)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.worker:
        if not args.variant or not args.mode or not args.output:
            raise SystemExit("--worker requires --variant, --mode, and --output")
        _run_worker(args)
        return

    workspace = Path(args.workspace).resolve()
    out_dir = workspace / "benchmark" / "attention_only" / "worker_runs_qwen3_attention_only"
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    python_exec = sys.executable

    results: dict[str, dict[str, Any]] = {}
    for variant in ALL_VARIANTS:
        for mode in FULL_MODES:
            results[_label(variant, mode)] = _run_subprocess(script_path, python_exec, variant, mode, args, out_dir)

    _write_outputs(workspace, results, args)
    print(f"saved report to {workspace / 'benchmark' / 'attention_only'}")


if __name__ == "__main__":
    main()
