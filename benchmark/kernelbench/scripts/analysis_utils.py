#!/usr/bin/env python3
"""Shared helpers for KernelBench and LLM4LLM result analysis."""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


FAST_THRESHOLDS = (1.0, 1.01, 2.0)
BASELINE_SPECS = (
    ("eager", "torch"),
    ("torch_compile_default", "torch_compile_inductor_default"),
)
CSV_PAYLOAD_BEGIN = "<!-- benchmark_csv_rows"
CSV_PAYLOAD_END = "benchmark_csv_rows -->"


@dataclass
class ResultRecord:
    source: str
    path: Path
    run_name: str
    task_name: str
    success: bool
    compiled: bool | None = None
    speedup: float | None = None
    kernel_time_ms: float | None = None
    baseline_time_ms: float | None = None
    baseline_name: str | None = None
    iterations: int | None = None
    elapsed_s: float | None = None
    backend: str | None = None
    precision: str | None = None
    model_name: str | None = None
    level: int | None = None
    module_name: str | None = None
    inductor_speedup: float | None = None
    error: str | None = None
    history: dict[str, Any] = field(default_factory=dict)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def safe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return bool(value)


def pct(numerator: int | float | None, denominator: int | float | None) -> float | None:
    if denominator in (None, 0):
        return None
    if numerator is None:
        return None
    return float(numerator) / float(denominator)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return ordered[low]
    frac = pos - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def geomean(values: list[float]) -> float | None:
    positives = [v for v in values if v > 0.0]
    if not positives:
        return None
    return math.exp(sum(math.log(v) for v in positives) / len(positives))


def mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def history_metrics(record: ResultRecord) -> dict[str, Any]:
    per_iteration = record.history.get("per_iteration") if isinstance(record.history, dict) else None
    if not isinstance(per_iteration, list):
        per_iteration = []

    first_pass_iter: int | None = None
    best_iter: int | None = None
    best_speedup: float | None = None
    iter1_pass = False
    iter1_speedup: float | None = None

    for row in per_iteration:
        if not isinstance(row, dict):
            continue
        iteration = safe_int(row.get("iteration"))
        correct = bool(row.get("correct"))
        speedup = safe_float(row.get("speedup"))

        if iteration == 1:
            iter1_pass = correct
            iter1_speedup = speedup if correct else None

        if correct and first_pass_iter is None:
            first_pass_iter = iteration
        if correct and speedup is not None and speedup > 0.0:
            if best_speedup is None or speedup > best_speedup:
                best_speedup = speedup
                best_iter = iteration

    return {
        "first_pass_iter": first_pass_iter,
        "best_iter": best_iter,
        "best_history_speedup": best_speedup,
        "iter1_pass": iter1_pass,
        "iter1_speedup": iter1_speedup,
    }


def summarize_records(records: list[ResultRecord]) -> dict[str, Any]:
    count = len(records)
    passed = [r for r in records if r.success]
    speedup_records = [r for r in passed if r.speedup is not None and r.speedup > 0.0]
    speedups = [float(r.speedup) for r in speedup_records if r.speedup is not None]
    effective_speedups = [
        float(r.speedup) if r.success and r.speedup is not None and r.speedup > 0.0 else 1.0
        for r in records
    ]
    compiled_count = sum(1 for r in records if r.compiled is True)
    iteration_values = [float(r.iterations) for r in records if r.iterations is not None]
    elapsed_values = [float(r.elapsed_s) for r in records if r.elapsed_s is not None]

    per_record_history = [history_metrics(r) for r in records]
    first_pass_iters = [
        float(m["first_pass_iter"])
        for m in per_record_history
        if m.get("first_pass_iter") is not None
    ]
    best_iters = [
        float(m["best_iter"])
        for m in per_record_history
        if m.get("best_iter") is not None
    ]
    iter1_pass_count = sum(1 for m in per_record_history if m.get("iter1_pass"))
    iter1_fast1_count = sum(
        1
        for m in per_record_history
        if m.get("iter1_pass") and safe_float(m.get("iter1_speedup")) is not None and float(m["iter1_speedup"]) > 1.0
    )

    fast_counts = {
        f"fast{threshold:g}_count".replace(".", "_"): sum(
            1 for r in records if r.success and r.speedup is not None and r.speedup > threshold
        )
        for threshold in FAST_THRESHOLDS
    }
    fast_rates = {
        key.replace("_count", "_rate"): pct(value, count)
        for key, value in fast_counts.items()
    }

    out: dict[str, Any] = {
        "count": count,
        "pass": len(passed),
        "pass_rate": pct(len(passed), count),
        "compiled": compiled_count,
        "compile_rate": pct(compiled_count, count),
        "speedup_count": len(speedups),
        "avg": mean(speedups),
        "geomean": geomean(speedups),
        "effective_geomean": geomean(effective_speedups),
        "min": min(speedups) if speedups else None,
        "p25": percentile(speedups, 0.25),
        "p50": percentile(speedups, 0.50),
        "p75": percentile(speedups, 0.75),
        "max": max(speedups) if speedups else None,
        "avg_iter": mean(iteration_values),
        "p50_iter": percentile(iteration_values, 0.50),
        "first_pass_p50": percentile(first_pass_iters, 0.50),
        "best_iter_p50": percentile(best_iters, 0.50),
        "iter1_pass": iter1_pass_count,
        "iter1_pass_rate": pct(iter1_pass_count, count),
        "iter1_fast1": iter1_fast1_count,
        "iter1_fast1_rate": pct(iter1_fast1_count, count),
        "total_elapsed_s": sum(elapsed_values) if elapsed_values else None,
        "avg_elapsed_s": mean(elapsed_values),
    }
    out.update(fast_counts)
    out.update(fast_rates)
    return out


def group_records(records: Iterable[ResultRecord], keys: list[str]) -> dict[tuple[Any, ...], list[ResultRecord]]:
    groups: dict[tuple[Any, ...], list[ResultRecord]] = {}
    for record in records:
        group_key = tuple(getattr(record, key) for key in keys)
        groups.setdefault(group_key, []).append(record)
    return groups


def fmt_num(value: Any, digits: int = 3) -> str:
    number = safe_float(value)
    if number is None:
        return ""
    if abs(number) >= 1000:
        return f"{number:.1f}"
    if abs(number) >= 100:
        return f"{number:.2f}"
    return f"{number:.{digits}f}"


def fmt_pct(value: Any, digits: int = 1) -> str:
    number = safe_float(value)
    if number is None:
        return ""
    return f"{number * 100.0:.{digits}f}%"


def fmt_count_rate(count: Any, rate: Any) -> str:
    count_int = safe_int(count)
    if count_int is None:
        return ""
    rate_text = fmt_pct(rate)
    return f"{count_int} ({rate_text})" if rate_text else str(count_int)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        text = "" if value is None else str(value)
        return text.replace("\n", " ").replace("|", "\\|")

    lines = [
        "| " + " | ".join(cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def summary_speedup_row(label_values: list[Any], summary: dict[str, Any]) -> list[Any]:
    return [
        *label_values,
        summary["count"],
        fmt_count_rate(summary["pass"], summary["pass_rate"]),
        fmt_count_rate(summary["fast1_count"], summary["fast1_rate"]),
        fmt_count_rate(summary["fast2_count"], summary["fast2_rate"]),
        fmt_count_rate(summary["fast1_01_count"], summary["fast1_01_rate"]),
        fmt_num(summary["avg"]),
        fmt_num(summary["geomean"]),
        fmt_num(summary["effective_geomean"]),
        fmt_num(summary["p25"]),
        fmt_num(summary["p50"]),
        fmt_num(summary["p75"]),
        fmt_num(summary["min"]),
        fmt_num(summary["max"]),
    ]


def summary_iteration_row(label_values: list[Any], summary: dict[str, Any]) -> list[Any]:
    return [
        *label_values,
        summary["count"],
        fmt_num(summary["avg_iter"], 2),
        fmt_num(summary["p50_iter"], 2),
        fmt_count_rate(summary["iter1_pass"], summary["iter1_pass_rate"]),
        fmt_count_rate(summary["iter1_fast1"], summary["iter1_fast1_rate"]),
        fmt_num(summary["first_pass_p50"], 2),
        fmt_num(summary["best_iter_p50"], 2),
        fmt_num((summary["total_elapsed_s"] or 0.0) / 3600.0, 2) if summary["total_elapsed_s"] is not None else "",
    ]


def write_markdown(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip() + "\n")


def _group_label_for_csv(keys: list[str], key_values: tuple[Any, ...], records: list[ResultRecord], input_path: Path) -> str:
    visible_pairs = [(key, value) for key, value in zip(keys, key_values) if key != "baseline_name"]
    if not visible_pairs:
        run_names = sorted({record.run_name for record in records})
        return run_names[0] if len(run_names) == 1 else input_path.name
    return ",".join(f"{key}={value if value is not None else ''}" for key, value in visible_pairs)


def build_csv_rows(
    *,
    source: str,
    tag: str,
    group_by: str,
    group_keys: list[str],
    records: list[ResultRecord],
    input_path: Path,
    notes: str,
) -> list[dict[str, Any]]:
    keys = ["baseline_name", *group_keys]
    grouped = group_records(records, keys) if keys else {tuple(): records}

    rows = []
    for key_values, group in sorted(grouped.items(), key=lambda item: str(item[0])):
        rows.append(
            build_csv_row(
                source=source,
                tag=tag,
                group_by=group_by,
                group=_group_label_for_csv(keys, key_values, group, input_path),
                records=group,
                summary=summarize_records(group),
                input_path=input_path,
                notes=notes,
            )
        )
    return rows


def markdown_with_csv_payload(content: str, rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, indent=2, sort_keys=True)
    return f"{content.rstrip()}\n\n{CSV_PAYLOAD_BEGIN}\n{payload}\n{CSV_PAYLOAD_END}\n"


def read_csv_payload_from_markdown(path: Path) -> list[dict[str, Any]]:
    text = path.read_text()
    start = text.find(CSV_PAYLOAD_BEGIN)
    if start < 0:
        raise ValueError(f"No embedded CSV payload found in markdown: {path}")
    start += len(CSV_PAYLOAD_BEGIN)
    end = text.find(CSV_PAYLOAD_END, start)
    if end < 0:
        raise ValueError(f"Unclosed embedded CSV payload in markdown: {path}")
    payload = text[start:end].strip()
    data = json.loads(payload)
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise ValueError(f"Invalid embedded CSV payload in markdown: {path}")
    return data


def _parse_kernelbench_run_name(run_name: str) -> dict[str, Any]:
    level_match = re.search(r"(?:^|_)(?:l|level)_(\d+)(?:_|$)", run_name)
    backend_match = re.search(r"(?:^|_)backend_([^_]+)", run_name)
    precision_match = re.search(r"(?:^|_)precision_([^_]+)", run_name)
    model_match = re.search(r"(?:^|_)model_(.+?)(?:_sample_|_iter_|$)", run_name)

    parts = run_name.split("_")
    backend = backend_match.group(1) if backend_match else None
    precision = precision_match.group(1) if precision_match else None
    model_name = model_match.group(1) if model_match else None

    if backend is None:
        for part in parts:
            if part in {"triton", "cuda", "tilelang"}:
                backend = part
                break
    if precision is None:
        for part in parts:
            if part in {"fp32", "fp16", "bf16", "tf32"}:
                precision = part
                break
    if model_name is None and "one_shot" in run_name:
        model_match = re.search(r"one_shot_(.+?)(?:_sample_|_iter_|$)", run_name)
        if model_match:
            model_name = model_match.group(1)

    return {
        "level": safe_int(level_match.group(1) if level_match else None),
        "backend": backend,
        "precision": precision,
        "model_name": model_name,
    }


def resolve_kernelbench_eval_results(run_path: Path) -> Path:
    run_path = run_path.expanduser()
    if run_path.is_file():
        eval_path = run_path
    elif (run_path / "eval_results.json").exists():
        eval_path = run_path / "eval_results.json"
    elif run_path.exists():
        candidates = sorted(run_path.glob("eval_results*.json"))
        if not candidates:
            raise FileNotFoundError(f"Expected a KernelBench run directory with eval_results.json, got: {run_path}")
        eval_path = candidates[0]
    else:
        raise FileNotFoundError(f"Expected a KernelBench run directory or eval_results.json file, got: {run_path}")

    if not eval_path.name.startswith("eval_results") or eval_path.suffix != ".json" or not eval_path.exists():
        raise FileNotFoundError(f"Expected a KernelBench eval_results*.json file, got: {run_path}")
    return eval_path


def _infer_kernelbench_root(eval_path: Path) -> Path | None:
    for parent in [eval_path.parent, *eval_path.parents]:
        if (parent / "results" / "timing").exists():
            return parent
    return None


def _normalize_hardware_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower().replace("nvidia", ""))


def _infer_kernelbench_baseline_dir(eval_path: Path, eval_results: dict[str, Any]) -> Path | None:
    root = _infer_kernelbench_root(eval_path)
    if root is None:
        return None
    timing_root = root / "results" / "timing"
    if not timing_root.exists():
        return None

    hardware = ""
    for samples in eval_results.values():
        if not isinstance(samples, list):
            continue
        for sample in samples:
            if isinstance(sample, dict):
                metadata = sample.get("metadata")
                if isinstance(metadata, dict) and metadata.get("hardware"):
                    hardware = str(metadata["hardware"])
                    break
        if hardware:
            break

    if hardware:
        direct = timing_root / hardware.replace("NVIDIA ", "")
        if direct.exists():
            return direct
        normalized_hardware = _normalize_hardware_name(hardware)
        for candidate in sorted(path for path in timing_root.iterdir() if path.is_dir()):
            normalized_candidate = _normalize_hardware_name(candidate.name)
            if normalized_candidate in normalized_hardware or normalized_hardware in normalized_candidate:
                return candidate

    return None


def resolve_kernelbench_baseline_files(
    eval_path: Path,
    eval_results: dict[str, Any],
    baseline_path: Path | None,
) -> dict[str, Path | None]:
    if baseline_path is None:
        baseline_path = _infer_kernelbench_baseline_dir(eval_path, eval_results)
    elif baseline_path.expanduser().is_file():
        baseline_path = baseline_path.expanduser().parent

    files: dict[str, Path | None] = {}
    for label, filename_key in BASELINE_SPECS:
        if baseline_path is None:
            files[label] = None
            continue
        candidate = baseline_path.expanduser() / f"baseline_time_{filename_key}.json"
        files[label] = candidate if candidate.exists() else None
    return files


def _load_kernelbench_baseline_times(baseline_file: Path | None, level: int | None) -> tuple[dict[str, float], dict[str, str]]:
    if baseline_file is None or not baseline_file.exists():
        return {}, {}
    data = read_json(baseline_file)
    level_key = f"level{level}" if level is not None else None
    level_data = data.get(level_key) if level_key else data
    if not isinstance(level_data, dict):
        level_data = data

    times: dict[str, float] = {}
    filenames: dict[str, str] = {}
    for filename, stats in level_data.items():
        if not isinstance(filename, str) or not isinstance(stats, dict):
            continue
        problem_id = filename.split("_", 1)[0]
        mean_time = safe_float(stats.get("mean"))
        if problem_id and mean_time is not None:
            times[problem_id] = mean_time
            filenames[problem_id] = filename
    return times, filenames


def _baseline_times_from_dir(baseline_dir: Path | None, level: int | None) -> dict[str, tuple[dict[str, float], dict[str, str], Path | None]]:
    if baseline_dir is None:
        return {label: ({}, {}, None) for label, _filename_key in BASELINE_SPECS}
    baseline_dir = baseline_dir.expanduser()
    if baseline_dir.is_file():
        baseline_dir = baseline_dir.parent

    out: dict[str, tuple[dict[str, float], dict[str, str], Path | None]] = {}
    for label, filename_key in BASELINE_SPECS:
        baseline_file = baseline_dir / f"baseline_time_{filename_key}.json"
        if not baseline_file.exists():
            out[label] = ({}, {}, None)
            continue
        times, filenames = _load_kernelbench_baseline_times(baseline_file, level)
        out[label] = (times, filenames, baseline_file)
    return out


def _kernelbench_sample_error(sample: dict[str, Any], any_compiled: bool, any_correct: bool) -> str | None:
    metadata = sample.get("metadata") if isinstance(sample.get("metadata"), dict) else {}
    if metadata.get("runtime_error_name"):
        return str(metadata["runtime_error_name"])
    if metadata.get("other_error_name"):
        return str(metadata["other_error_name"])
    if metadata.get("runtime_error"):
        return str(metadata["runtime_error"])
    if not any_compiled:
        return "CompileError"
    if not any_correct:
        return "IncorrectResult"
    return None


def load_kernelbench_eval_records(
    run_path: Path,
    *,
    baseline_path: Path | None = None,
) -> tuple[list[ResultRecord], Path, dict[str, Path | None]]:
    eval_path = resolve_kernelbench_eval_results(run_path)
    eval_results = read_json(eval_path)
    run_name = eval_path.parent.name
    labels = _parse_kernelbench_run_name(run_name)
    baseline_files = resolve_kernelbench_baseline_files(eval_path, eval_results, baseline_path)
    baseline_data = {
        label: (*_load_kernelbench_baseline_times(path, labels["level"]), path)
        for label, path in baseline_files.items()
    }

    records: list[ResultRecord] = []
    for problem_id, samples in eval_results.items():
        if not isinstance(samples, list):
            continue
        any_compiled = any(bool(sample.get("compiled")) for sample in samples if isinstance(sample, dict))
        any_correct = any(bool(sample.get("compiled")) and bool(sample.get("correctness")) for sample in samples if isinstance(sample, dict))
        passed_samples = [
            sample
            for sample in samples
            if isinstance(sample, dict)
            and sample.get("compiled")
            and sample.get("correctness")
            and safe_float(sample.get("runtime")) is not None
            and safe_float(sample.get("runtime")) > 0.0
        ]
        if passed_samples:
            sample = min(passed_samples, key=lambda row: float(safe_float(row.get("runtime")) or float("inf")))
        elif samples and isinstance(samples[0], dict):
            sample = samples[0]
        else:
            sample = {}

        runtime = safe_float(sample.get("runtime"))
        baseline_file_name = ""
        for _label, (_times, filenames, _path) in baseline_data.items():
            baseline_file_name = filenames.get(str(problem_id), "")
            if baseline_file_name:
                break
        task_name = baseline_file_name[:-3] if baseline_file_name.endswith(".py") else str(problem_id)
        for label, (baseline_times, _baseline_filenames, _baseline_file) in baseline_data.items():
            baseline_time = baseline_times.get(str(problem_id))
            speedup = baseline_time / runtime if any_correct and runtime and baseline_time else None
            records.append(
                ResultRecord(
                    source="kernelbench",
                    path=eval_path,
                    run_name=run_name,
                    task_name=task_name,
                    success=any_correct,
                    compiled=any_compiled,
                    speedup=speedup,
                    kernel_time_ms=runtime if any_correct else None,
                    baseline_time_ms=baseline_time,
                    baseline_name=label,
                    iterations=None,
                    elapsed_s=None,
                    backend=labels["backend"],
                    precision=labels["precision"],
                    model_name=labels["model_name"],
                    level=labels["level"],
                    module_name=None,
                    error=_kernelbench_sample_error(sample, any_compiled, any_correct),
                    history={},
                )
            )

    records.sort(key=lambda record: (record.baseline_name or "", safe_int(record.task_name.split("_", 1)[0]) or 0))
    return records, eval_path, baseline_files


def resolve_kernelbench_summary(run_path: Path) -> Path:
    run_path = run_path.expanduser()
    if run_path.is_file():
        summary_path = run_path
    else:
        summary_path = run_path / "summary.json"

    if summary_path.name != "summary.json" or not summary_path.exists():
        raise FileNotFoundError(f"Expected a KernelBench run directory or summary.json file, got: {run_path}")
    return summary_path


def load_kernelbench_run_records(run_path: Path) -> tuple[list[ResultRecord], Path]:
    summary_path = resolve_kernelbench_summary(run_path)
    return load_llm4llm_summary_records(summary_path), summary_path


def load_kernelbench_records(summary_path: Path) -> list[ResultRecord]:
    return load_llm4llm_summary_records(summary_path)


def _record_for_baseline(
    record: ResultRecord,
    *,
    baseline_name: str,
    baseline_time_ms: float | None,
    speedup: float | None,
    keep_history: bool = False,
) -> ResultRecord:
    return replace(
        record,
        baseline_name=baseline_name,
        baseline_time_ms=baseline_time_ms,
        speedup=speedup,
        history=record.history if keep_history else {},
    )


def _llm4llm_task_key(record: ResultRecord) -> tuple[str, str, str, str, str]:
    return (
        str(record.path),
        record.run_name,
        record.task_name,
        record.model_name or "",
        record.module_name or "",
    )


def _iteration_row_number(row: dict[str, Any], fallback: int) -> int | None:
    return safe_int(row.get("iteration")) or fallback


def _history_rows_up_to(history: dict[str, Any], max_iter: int) -> list[dict[str, Any]]:
    rows = history.get("per_iteration") if isinstance(history, dict) else None
    if not isinstance(rows, list):
        return []

    out: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        iteration = _iteration_row_number(row, index)
        if iteration is not None and iteration <= max_iter:
            out.append(row)
    return out


def _select_best_iteration_row(
    rows: list[dict[str, Any]],
    baseline_time_ms: float | None,
) -> dict[str, Any] | None:
    correct_rows = [row for row in rows if bool(row.get("correct"))]
    if not correct_rows:
        return None

    def score(row: dict[str, Any]) -> tuple[int, float]:
        speedup = safe_float(row.get("speedup"))
        if speedup is not None and speedup > 0.0:
            return (1, speedup)
        kernel_time_ms = safe_float(row.get("kernel_time_ms"))
        if baseline_time_ms and kernel_time_ms and kernel_time_ms > 0.0:
            return (1, baseline_time_ms / kernel_time_ms)
        if kernel_time_ms and kernel_time_ms > 0.0:
            return (0, -kernel_time_ms)
        return (0, 0.0)

    return max(correct_rows, key=score)


def _last_history_error(rows: list[dict[str, Any]], fallback: str | None) -> str | None:
    for row in reversed(rows):
        error = row.get("error_short")
        if error:
            return str(error)
    return fallback


def filter_llm4llm_records_by_iteration(
    records: list[ResultRecord],
    max_iter: int | None,
) -> list[ResultRecord]:
    """Recompute LLM4LLM result rows as if the run stopped at max_iter."""
    if max_iter is None:
        return records
    if max_iter <= 0:
        raise ValueError(f"max_iter must be positive, got {max_iter}")

    history_by_task = {
        _llm4llm_task_key(record): record.history
        for record in records
        if record.baseline_name == "eager"
        and isinstance(record.history, dict)
        and isinstance(record.history.get("per_iteration"), list)
    }

    filtered: list[ResultRecord] = []
    for record in records:
        history = record.history
        if not (isinstance(history, dict) and isinstance(history.get("per_iteration"), list)):
            history = history_by_task.get(_llm4llm_task_key(record), {})

        rows = _history_rows_up_to(history, max_iter)
        if not rows and (record.iterations is None or record.iterations <= max_iter):
            filtered.append(replace(record, elapsed_s=None))
            continue

        selected = _select_best_iteration_row(rows, record.baseline_time_ms)
        success = selected is not None
        kernel_time_ms = safe_float(selected.get("kernel_time_ms")) if selected else None
        baseline_time_ms = record.baseline_time_ms

        speedup: float | None = None
        if success:
            if record.baseline_name == "eager":
                speedup = safe_float(selected.get("speedup"))
            if speedup is None and baseline_time_ms and kernel_time_ms and kernel_time_ms > 0.0:
                speedup = baseline_time_ms / kernel_time_ms

        observed_iterations = [
            iteration
            for index, row in enumerate(rows, start=1)
            if (iteration := _iteration_row_number(row, index)) is not None
        ]
        actual_iterations = max(observed_iterations) if observed_iterations else 0
        if not rows and record.iterations is not None and record.iterations <= max_iter:
            actual_iterations = record.iterations

        truncated_history = {}
        if isinstance(history, dict):
            truncated_history = {
                **history,
                "per_iteration": rows,
            }

        filtered.append(
            replace(
                record,
                success=success,
                compiled=any(bool(row.get("compiled")) for row in rows) if rows else record.compiled,
                speedup=speedup,
                kernel_time_ms=kernel_time_ms if success else None,
                iterations=actual_iterations,
                elapsed_s=None,
                error=None if success else _last_history_error(rows, record.error),
                history=truncated_history if record.baseline_name == "eager" else {},
            )
        )

    return filtered


def load_llm4llm_summary_records(summary_path: Path) -> list[ResultRecord]:
    summary = read_json(summary_path)
    run_dir = summary_path.parent
    run_name = run_dir.name
    config = read_json(run_dir / "generation_config.json") if (run_dir / "generation_config.json").exists() else {}
    level = safe_int(summary.get("level") or config.get("level"))
    backend = summary.get("backend") or config.get("backend")
    precision = summary.get("precision") or config.get("precision")
    model_name = config.get("model_name") or config.get("model")
    baseline_dir = Path(config["baseline_dir"]) if config.get("baseline_dir") else None
    external_baselines = _baseline_times_from_dir(baseline_dir, level)
    rows = summary.get("results")
    if not isinstance(rows, list):
        rows = []

    records: list[ResultRecord] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        task_name = str(row.get("problem_name") or row.get("problem_file") or row.get("problem_id") or "unknown")
        success = bool(row.get("success"))
        kernel_time_ms = safe_float(row.get("kernel_time_ms"))
        problem_id = str(row.get("problem_id") or task_name.split("_", 1)[0])
        base_record = ResultRecord(
            source="llm4llm",
            path=summary_path,
            run_name=run_name,
            task_name=task_name,
            success=success,
            compiled=safe_bool(row.get("compiled")),
            speedup=None,
            kernel_time_ms=kernel_time_ms,
            baseline_time_ms=None,
            iterations=safe_int(row.get("iterations")),
            elapsed_s=safe_float(row.get("elapsed_s")),
            backend=str(backend) if backend is not None else None,
            precision=str(precision) if precision is not None else None,
            model_name=str(model_name) if model_name is not None else None,
            level=level,
            module_name=None,
            error=str(row.get("error")) if row.get("error") else None,
            history=row.get("history") if isinstance(row.get("history"), dict) else {},
        )
        eager_baseline = safe_float(row.get("baseline_time_ms"))
        if eager_baseline is None:
            eager_baseline = external_baselines.get("eager", ({}, {}, None))[0].get(problem_id)
        eager_speedup = safe_float(row.get("speedup"))
        if eager_speedup is None and success and kernel_time_ms and eager_baseline:
            eager_speedup = eager_baseline / kernel_time_ms
        records.append(
            _record_for_baseline(
                base_record,
                baseline_name="eager",
                baseline_time_ms=eager_baseline,
                speedup=eager_speedup,
                keep_history=True,
            )
        )

        compile_baseline = safe_float(row.get("inductor_baseline_ms"))
        if compile_baseline is None:
            compile_baseline = external_baselines.get("torch_compile_default", ({}, {}, None))[0].get(problem_id)
        compile_speedup = safe_float(row.get("inductor_speedup"))
        if compile_speedup is None and success and kernel_time_ms and compile_baseline:
            compile_speedup = compile_baseline / kernel_time_ms
        records.append(
            _record_for_baseline(
                base_record,
                baseline_name="torch_compile_default",
                baseline_time_ms=compile_baseline,
                speedup=compile_speedup,
                keep_history=False,
            )
        )
    return records


def load_llm4llm_project_records(
    run_path: Path,
    workspace_root: Path,
    *,
    include_archived: bool = False,
    run_name: str | None = None,
    require_single_run: bool = True,
) -> tuple[list[ResultRecord], Path, str]:
    run_path = run_path.expanduser()
    if run_path.is_file() and run_path.name == "summary.json":
        records = load_llm4llm_summary_records(run_path)
        if run_name and records and records[0].run_name != run_name:
            raise FileNotFoundError(f"No LLM4LLM summary rows with run_name={run_name!r} under: {run_path}")
        return records, run_path, "summary"
    if run_path.is_dir() and (run_path / "summary.json").exists():
        summary_path = run_path / "summary.json"
        records = load_llm4llm_summary_records(summary_path)
        if run_name and records and records[0].run_name != run_name:
            raise FileNotFoundError(f"No LLM4LLM summary rows with run_name={run_name!r} under: {run_path}")
        return records, summary_path, "summary"

    records = load_llm4llm_run_records(
        run_path,
        workspace_root,
        include_archived=include_archived,
        run_name=run_name,
        require_single_run=require_single_run,
    )
    return records, run_path, "optimizer"


def discover_llm4llm_results(workspace_root: Path, include_archived: bool = False) -> list[Path]:
    if not workspace_root.exists():
        return []
    paths = sorted(workspace_root.rglob("optimizer_output/*/result.json"))
    if include_archived:
        return paths
    return [
        path
        for path in paths
        if not any(part in {"archived", "archived1"} for part in path.relative_to(workspace_root).parts)
    ]


def resolve_llm4llm_result_paths(run_path: Path, include_archived: bool = False) -> list[Path]:
    run_path = run_path.expanduser()
    if run_path.is_file():
        if run_path.name != "result.json":
            raise FileNotFoundError(f"Expected a LLM4LLM result.json file, got: {run_path}")
        paths = [run_path]
    elif (run_path / "result.json").exists():
        paths = [run_path / "result.json"]
    elif run_path.exists():
        paths = sorted(run_path.rglob("result.json"))
    else:
        raise FileNotFoundError(f"Expected a LLM4LLM run directory or result.json file, got: {run_path}")

    if not include_archived:
        paths = [path for path in paths if not any(part in {"archived", "archived1"} for part in path.parts)]
    if not paths:
        raise FileNotFoundError(f"No result.json files found under: {run_path}")
    return paths


def _derive_llm4llm_path_labels(path: Path, workspace_root: Path) -> tuple[str, str, str]:
    try:
        rel = path.relative_to(workspace_root)
    except ValueError:
        rel = path
    parts = list(rel.parts)
    try:
        idx = parts.index("optimizer_output")
    except ValueError:
        return "unknown", path.parent.name, "unknown"

    prefix = parts[:idx]
    run_name = parts[idx + 1] if idx + 1 < len(parts) else path.parent.name
    module_name = prefix[-2] if len(prefix) >= 2 else "unknown"
    model_name = prefix[-3] if len(prefix) >= 3 else (prefix[0] if prefix else "unknown")
    task_name = "/".join(prefix[-2:]) if len(prefix) >= 2 else module_name
    return model_name, run_name, task_name


def load_llm4llm_record(path: Path, workspace_root: Path) -> ResultRecord | None:
    data = read_json(path)
    model_name, run_name, task_name_from_path = _derive_llm4llm_path_labels(path, workspace_root)
    run_config_path = path.parent / "generation_config.json"
    run_config = read_json(run_config_path) if run_config_path.exists() else {}
    task_name = str(data.get("task_name") or task_name_from_path)
    module_name = str(data.get("module_name") or task_name.split("/", 1)[0])
    return ResultRecord(
        source="llm4llm",
        path=path,
        run_name=run_name,
        task_name=task_name,
        success=bool(data.get("success")),
        compiled=safe_bool(data.get("compiled")),
        speedup=safe_float(data.get("speedup")),
        kernel_time_ms=safe_float(data.get("kernel_time_ms")),
        baseline_time_ms=safe_float(data.get("baseline_time_ms")),
        baseline_name="eager",
        iterations=safe_int(data.get("iterations")),
        elapsed_s=safe_float(data.get("elapsed_s")),
        backend=str(data.get("backend") or run_config.get("backend")) if (data.get("backend") or run_config.get("backend")) else None,
        precision=str(run_config.get("precision")) if run_config.get("precision") else None,
        model_name=model_name,
        level=None,
        module_name=module_name,
        inductor_speedup=safe_float(data.get("inductor_speedup")),
        error=str(data.get("error")) if data.get("error") else None,
        history=data.get("history") if isinstance(data.get("history"), dict) else {},
    )


def load_llm4llm_result_records(path: Path, workspace_root: Path) -> list[ResultRecord]:
    data = read_json(path)
    eager = load_llm4llm_record(path, workspace_root)
    if eager is None:
        return []

    kernel_time_ms = safe_float(data.get("kernel_time_ms"))
    compile_baseline = safe_float(data.get("inductor_baseline_ms"))
    compile_speedup = safe_float(data.get("inductor_speedup"))
    if compile_speedup is None and eager.success and kernel_time_ms and compile_baseline:
        compile_speedup = compile_baseline / kernel_time_ms

    return [
        eager,
        _record_for_baseline(
            eager,
            baseline_name="torch_compile_default",
            baseline_time_ms=compile_baseline,
            speedup=compile_speedup,
            keep_history=False,
        ),
    ]


def load_llm4llm_run_records(
    run_path: Path,
    workspace_root: Path,
    *,
    include_archived: bool = False,
    run_name: str | None = None,
    require_single_run: bool = True,
) -> list[ResultRecord]:
    records: list[ResultRecord] = []
    for path in resolve_llm4llm_result_paths(run_path, include_archived=include_archived):
        records.extend(load_llm4llm_result_records(path, workspace_root))

    if run_name:
        records = [record for record in records if record.run_name == run_name]
        if not records:
            raise FileNotFoundError(f"No LLM4LLM result rows with run_name={run_name!r} under: {run_path}")

    run_names = sorted({record.run_name for record in records})
    if require_single_run and len(run_names) > 1:
        joined = ", ".join(run_names[:10])
        suffix = " ..." if len(run_names) > 10 else ""
        raise ValueError(
            f"Input path contains multiple optimizer runs ({joined}{suffix}); "
            "pass a narrower run path or use --run-name."
        )
    return records


def load_llm4llm_records(workspace_root: Path, include_archived: bool = False) -> list[ResultRecord]:
    records: list[ResultRecord] = []
    for path in discover_llm4llm_results(workspace_root, include_archived=include_archived):
        records.extend(load_llm4llm_result_records(path, workspace_root))
    return records


def git_commit(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return ""
    return out.strip()


CSV_FIELDS = [
    "timestamp",
    "source",
    "tag",
    "group_by",
    "group",
    "run_name",
    "model_name",
    "level",
    "backend",
    "precision",
    "baseline_name",
    "count",
    "pass",
    "pass_rate",
    "compiled",
    "compile_rate",
    "fast1_count",
    "fast1_rate",
    "fast1_01_count",
    "fast1_01_rate",
    "fast2_count",
    "fast2_rate",
    "avg",
    "geomean",
    "effective_geomean",
    "min",
    "p25",
    "p50",
    "p75",
    "max",
    "avg_iter",
    "p50_iter",
    "first_pass_p50",
    "best_iter_p50",
    "iter1_pass",
    "iter1_pass_rate",
    "iter1_fast1",
    "iter1_fast1_rate",
    "total_elapsed_s",
    "avg_elapsed_s",
    "git_commit",
    "input_path",
    "notes",
]

CSV_UPSERT_KEY_FIELDS = ["source", "tag", "group_by", "group", "baseline_name"]


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.10g}"
    return value


def append_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    upsert_csv_rows(path, rows)


def _csv_key(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(row.get(field, "")) for field in CSV_UPSERT_KEY_FIELDS)


def upsert_csv_rows(path: Path, rows: list[dict[str, Any]]) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized_rows = [{field: csv_value(row.get(field)) for field in CSV_FIELDS} for row in rows]

    existing_rows: list[dict[str, Any]] = []
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            existing_rows = [{field: row.get(field, "") for field in CSV_FIELDS} for row in reader]

    row_by_key = {_csv_key(row): row for row in normalized_rows}
    replaced = 0
    merged_rows: list[dict[str, Any]] = []
    seen_new_keys: set[tuple[str, ...]] = set()
    for old_row in existing_rows:
        key = _csv_key(old_row)
        if key in row_by_key:
            merged_rows.append(row_by_key[key])
            seen_new_keys.add(key)
            replaced += 1
        else:
            merged_rows.append(old_row)

    appended_rows = [row for row in normalized_rows if _csv_key(row) not in seen_new_keys]
    merged_rows.extend(appended_rows)

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(merged_rows)
    return replaced, len(appended_rows)


def build_csv_row(
    *,
    source: str,
    tag: str,
    group_by: str,
    group: str,
    records: list[ResultRecord],
    summary: dict[str, Any],
    input_path: Path,
    notes: str,
) -> dict[str, Any]:
    first = records[0] if records else None
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "tag": tag,
        "group_by": group_by,
        "group": group,
        "run_name": first.run_name if first else "",
        "model_name": first.model_name if first else "",
        "level": first.level if first else "",
        "backend": first.backend if first else "",
        "precision": first.precision if first else "",
        "baseline_name": first.baseline_name if first else "",
        "git_commit": git_commit(repo_root()),
        "input_path": str(input_path),
        "notes": notes,
        **summary,
    }
