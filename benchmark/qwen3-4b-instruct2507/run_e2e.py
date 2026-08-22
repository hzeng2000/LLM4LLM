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
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm4llm.lm_prompts import load_canonical_prompt_text, make_truncated_inputs
from llm4llm.lm_registry import ATTENTION_PREFILLS, COMMON_DECODES, get_model_path

MODEL_KEY = "Qwen3-4B-Instruct-2507"
MODEL_PATH = get_model_path(MODEL_KEY)
DEFAULT_TEXT = load_canonical_prompt_text()
FULL_MODES = [
    "eager",
]
EXTRA_PATCHED_MODES: list[str] = []
ALL_MODES = FULL_MODES + EXTRA_PATCHED_MODES
BASE_VARIANTS = ["baseline", "patched"]
FASTPATH_VARIANTS = ["sdpa", "flash_attn_2"]
ALL_VARIANTS = BASE_VARIANTS + FASTPATH_VARIANTS
VARIANT_ATTN_IMPL = {
    "baseline": "eager",
    "patched": "eager",
    "sdpa": "sdpa",
    "flash_attn_2": "flash_attention_2",
}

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


def _torch_dtype(name: str):
    if name == "auto":
        return "auto"
    if name == "float32":
        return torch.float32
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"unsupported dtype: {name}")


def _load_tokenizer(model_path: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _make_inputs(tokenizer: AutoTokenizer, prefill_len: int, text: str, device: torch.device) -> dict[str, torch.Tensor]:
    _ = text
    return make_truncated_inputs(tokenizer, prefill_len, add_special_tokens=True, device=device)


def _load_model(model_path: str, dtype_name: str, device: torch.device, attn_impl: str = "eager"):
    kwargs: dict[str, Any] = {"local_files_only": True}
    requested_dtype = _torch_dtype(dtype_name)
    kwargs["dtype"] = requested_dtype
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, attn_implementation=attn_impl, **kwargs)
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = requested_dtype
        try:
            model = AutoModelForCausalLM.from_pretrained(model_path, attn_implementation=attn_impl, **kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    return model.eval().to(device)


def _prepare_model(variant: str, workspace: Path, model_path: str, dtype_name: str, device: torch.device):
    attn_impl = VARIANT_ATTN_IMPL[variant]
    model = _load_model(model_path, dtype_name, device, attn_impl=attn_impl)
    patch_counts = None
    if variant == "patched":
        from llm4llm.patcher import ModelPatcher

        patcher = ModelPatcher(workspace, retain_originals=False)
        patch_counts = patcher.patch(model, min_context_speedup=1.0)
    return model, patch_counts

def _bench_generate(model, inputs: dict[str, torch.Tensor], decode_steps: int, pad_token_id: int | None, warmup: int, runs: int) -> float:
    generate_kwargs = {
        "max_new_tokens": decode_steps,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": pad_token_id,
    }
    with torch.inference_mode():
        model.generate(**inputs, **generate_kwargs)
        torch.cuda.synchronize()
        for _ in range(warmup):
            model.generate(**inputs, **generate_kwargs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model.generate(**inputs, **generate_kwargs)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / runs


def _run_worker(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    workspace = Path(args.workspace).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    tokenizer = _load_tokenizer(args.model_path)
    rows: list[dict[str, object]] = []
    patch_counts = None
    model, patch_counts = _prepare_model(args.variant, workspace, args.model_path, args.dtype, device)
    prepared_model = model

    print(f"variant={args.variant} mode={args.mode} dtype={args.dtype}")
    print(f"{'prefill':>8} {'decode':>8} {'latency_ms':>12}")
    print("-" * 34)

    try:
        for prefill_len in args.prefill_lens:
            inputs = _make_inputs(tokenizer, prefill_len, args.text, device)
            for decode_steps in args.decode_steps:
                point_model = point_prepared = None
                try:
                    point_model = model
                    point_prepared = prepared_model
                    if patch_counts is None and args.variant == "patched":
                        patch_counts = {}
                    if patch_counts is not None and prefill_len == args.prefill_lens[0] and decode_steps == args.decode_steps[0]:
                        print(f"patch_counts={patch_counts}")

                    def _measure_once() -> dict[str, object]:
                        ms_local = _bench_generate(
                            point_prepared,
                            inputs,
                            decode_steps,
                            tokenizer.pad_token_id,
                            args.warmup,
                            args.runs,
                        )
                        return {
                            "prefill_len": prefill_len,
                            "decode_steps": decode_steps,
                            "latency_ms": ms_local,
                        }

                    row = _measure_once()
                    rows.append(row)
                    print(f"{prefill_len:>8} {decode_steps:>8} {float(row['latency_ms']):>12.3f}")
                except Exception as e:
                    row = {
                        "prefill_len": prefill_len,
                        "decode_steps": decode_steps,
                        "error": str(e),
                    }
                    rows.append(row)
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


def _format_cell(row: dict[str, Any] | None) -> str:
    if row is None:
        return "ERR"
    ms = row.get("latency_ms")
    if ms is not None:
        return f"{float(ms):.3f}"
    return "ERR"


def _speedup_string(base: float | None, candidate: float | None) -> str:
    if base is None or candidate is None or candidate <= 0:
        return "ERR"
    return f"{base / candidate:.3f}x"


def _result_ms(results: dict[str, dict[str, Any]], label: str, prefill: int, decode: int) -> float | None:
    row = _lookup_row(results.get(label), prefill, decode)
    if row is None:
        return None
    ms = row.get("latency_ms")
    return None if ms is None else float(ms)


def _collect_failures(results: dict[str, dict[str, Any]]) -> list[tuple[str, int, int, str]]:
    failures = []
    for label, result in results.items():
        err_rows = [r for r in result.get("rows", []) if "error" in r]
        if not err_rows:
            continue
        first = err_rows[0]
        failures.append((label, len(err_rows), len(result.get("rows", [])), str(first["error"])))
    return failures


def _summary_columns(results: dict[str, dict[str, Any]]) -> list[tuple[str, str, str]]:
    columns = [
        ("baseline", "eager", "Eager"),
        ("sdpa", "eager", "SDPA"),
        ("flash_attn_2", "eager", "FlashAttn2"),
        ("patched", "eager", "Ours"),
    ]
    for mode in EXTRA_PATCHED_MODES:
        label = _label("patched", mode)
        if label in results:
            columns.append(("patched", mode, f"Ours[{mode}]"))
    return columns


def _write_results_csv(results_csv: Path, results: dict[str, dict[str, Any]]) -> None:
    variant_order = {variant: idx for idx, variant in enumerate(ALL_VARIANTS)}
    mode_order = {mode: idx for idx, mode in enumerate(ALL_MODES)}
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

    rows.sort(key=lambda item: (item[0], item[1], variant_order.get(item[2], 999), mode_order.get(item[3], 999)))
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
    out_dir = workspace / "benchmark" / "full_patch"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "qwen3_e2e_report.md"
    results_csv = out_dir / "qwen3_e2e_results.csv"

    summary_columns = _summary_columns(results)
    full_columns = [(variant, mode) for variant, mode, _ in summary_columns]
    full_header = " | ".join(f"{variant}/{mode}" for variant, mode in full_columns)
    summary_header = " | ".join(title for _, _, title in summary_columns)
    report_lines = [
        "# Qwen3-4B-Instruct2507 benchmark report",
        "",
        f"Source: `{results_csv.name}`",
        "",
    ]
    summary_lines: list[str] = []
    speedup_lines: list[str] = []
    failures = _collect_failures(results)

    for prefill in args.prefill_lens:
        for decode in args.decode_steps:
            metric_values = {
                title: _result_ms(results, _label(variant, mode), prefill, decode)
                for variant, mode, title in summary_columns
            }
            eager_ms = metric_values["Eager"]
            sdpa_ms = metric_values.get("SDPA")
            flash_ms = metric_values.get("FlashAttn2")

            baseline_candidates = [(name, ms) for name, ms in (("SDPA", sdpa_ms), ("FlashAttn2", flash_ms)) if ms is not None]
            if baseline_candidates:
                best_baseline_method, best_baseline_ms = min(baseline_candidates, key=lambda item: item[1])
            else:
                best_baseline_method, best_baseline_ms = "", None

            candidates = [(name, ms) for name, ms in metric_values.items() if ms is not None]
            best_method, best_latency = min(candidates, key=lambda item: item[1]) if candidates else ("", None)
            metric_cells = [
                "ERR" if metric_values[title] is None else f"{metric_values[title]:.3f}"
                for _, _, title in summary_columns
            ]
            summary_lines.append(
                f"| {prefill} | {decode} | "
                + " | ".join(metric_cells)
                + " | "
                f"{best_baseline_method or 'ERR'} | "
                f"{'ERR' if best_baseline_ms is None else f'{best_baseline_ms:.3f}'} | "
                f"{best_method or 'ERR'} | "
                f"{'ERR' if best_latency is None else f'{best_latency:.3f}'} |"
            )
            speedup_cells = [
                _speedup_string(eager_ms, metric_values[title])
                for _, _, title in summary_columns[1:]
            ]
            speedup_lines.append(
                f"| {prefill} | {decode} | "
                + " | ".join(speedup_cells)
                + " | "
                f"{_speedup_string(eager_ms, best_baseline_ms)} |"
            )

    report_lines.extend([
        "## Method summary",
        "",
        f"| Prefill | Decode | {summary_header} | Best baseline | Best baseline latency | Best method | Best latency |",
        f"| --- | ---: | {' | '.join(['---:'] * len(summary_columns))} | --- | ---: | --- | ---: |",
        *summary_lines,
        "",
        "## Full latency table",
        "",
    ])
    for prefill in args.prefill_lens:
        report_lines.append(f"### Prefill={prefill}")
        report_lines.append("")
        report_lines.append(f"| Decode | {full_header} |")
        report_lines.append("| --- | " + " | ".join(["---:"] * len(full_columns)) + " |")
        for decode in args.decode_steps:
            row_cells = [str(decode)]
            for variant, mode in full_columns:
                row = _lookup_row(results.get(_label(variant, mode)), prefill, decode)
                row_cells.append(_format_cell(row))
            report_lines.append("| " + " | ".join(row_cells) + " |")
        report_lines.append("")

    report_lines.extend([
        "## Speedup vs Eager",
        "",
        f"| Prefill | Decode | {' | '.join(title for _, _, title in summary_columns[1:])} | Best baseline |",
        f"| --- | ---: | {' | '.join(['---:'] * len(summary_columns[1:]))} | ---: |",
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
    parser = argparse.ArgumentParser(description="Canonical Qwen3-4B-Instruct2507 E2E benchmark")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--workspace", type=str, default="workspace/Qwen3-4B-Instruct-2507")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--prefill-lens", type=int, nargs="+", default=list(ATTENTION_PREFILLS))
    parser.add_argument("--decode-steps", type=int, nargs="+", default=list(COMMON_DECODES))
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "bfloat16"])
    parser.add_argument("--text", type=str, default=DEFAULT_TEXT)
    parser.add_argument("--variant", type=str, choices=ALL_VARIANTS)
    parser.add_argument("--mode", type=str, choices=ALL_MODES)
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
    out_dir = workspace / "benchmark" / "full_patch" / "worker_runs_qwen3"
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    python_exec = sys.executable

    results: dict[str, dict[str, Any]] = {}
    for variant in ALL_VARIANTS:
        for mode in FULL_MODES:
            label = _label(variant, mode)
            results[label] = _run_subprocess(script_path, python_exec, variant, mode, args, out_dir)
    for mode in EXTRA_PATCHED_MODES:
        label = _label("patched", mode)
        results[label] = _run_subprocess(script_path, python_exec, "patched", mode, args, out_dir)

    _write_outputs(workspace, results, args)
    print(f"saved report to {workspace / 'benchmark' / 'full_patch'}")


if __name__ == "__main__":
    main()
