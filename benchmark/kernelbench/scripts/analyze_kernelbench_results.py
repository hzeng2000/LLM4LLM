#!/usr/bin/env python3
"""Generate a markdown summary for KernelBench run results."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

from analysis_utils import (
    build_csv_rows,
    fmt_num,
    fmt_pct,
    group_records,
    load_kernelbench_eval_records,
    markdown_with_csv_payload,
    markdown_table,
    repo_root,
    resolve_kernelbench_eval_results,
    summarize_records,
    summary_speedup_row,
    write_markdown,
)


def _error_bucket(message: str | None) -> str:
    if not message:
        return "unknown"
    lowered = message.lower()
    if "correctness failed" in lowered or "output mismatch" in lowered:
        return "correctness"
    if "compilation failed" in lowered or "compilationerror" in lowered or "syntaxerror" in lowered:
        return "compile"
    if "runtime error" in lowered:
        return "runtime"
    if "output format" in lowered:
        return "format"
    if "timeout" in lowered or "timed out" in lowered:
        return "timeout"
    if "401" in lowered or "403" in lowered or "permission" in lowered or "authentication" in lowered:
        return "provider-auth"
    if "connection" in lowered or "chunked" in lowered or "peer closed" in lowered:
        return "provider-connection"
    return "other"


def _short_error(message: str | None, limit: int = 90) -> str:
    if not message:
        return ""
    text = " ".join(str(message).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _dedupe_by_task(records):
    deduped = {}
    for record in records:
        deduped.setdefault(record.task_name, record)
    return list(deduped.values())


def build_markdown(args: argparse.Namespace, eval_path: Path | None = None) -> str:
    records, eval_path, baseline_files = load_kernelbench_eval_records(
        Path(args.run_path) if eval_path is None else eval_path,
        baseline_path=Path(args.baseline_dir) if args.baseline_dir else None,
    )
    run_name = eval_path.parent.name

    lines: list[str] = [
        "# KernelBench Run Summary",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Run path: `{Path(args.run_path)}`",
        f"- Eval file: `{eval_path}`",
        f"- Eager baseline file: `{baseline_files.get('eager') or ''}`",
        f"- torch.compile default baseline file: `{baseline_files.get('torch_compile_default') or ''}`",
        f"- Run: `{run_name}`",
        f"- Result rows: `{len(records)}`",
        "",
        "## Metric Notes",
        "",
        "- `Pass` means at least one sample for the problem compiled and passed correctness.",
        "- Runtime uses the fastest correct sample for each problem.",
        "- Speedup is `baseline runtime / generated kernel runtime`.",
        "- Baselines are always reported for both `eager` and `torch_compile_default`.",
        "- `Fast1`, `Fast1.01`, and `Fast2` are `fast_p`: rows that pass and have speedup above the threshold, divided by all rows.",
        "- `Avg`, `GeoMean`, `P25`, `P50`, `P75`, `Min`, and `Max` use passed rows with positive final speedup.",
        "- `EffGeo` is an effective geomean that assigns failed or missing-speedup rows a neutral `1.0x`, so it reflects coverage and speed together.",
        "",
    ]
    missing_baselines = [name for name, path in baseline_files.items() if path is None]
    if missing_baselines:
        lines.extend(
            [
                f"> Warning: missing baseline timing file(s): {', '.join(missing_baselines)}.",
                "",
            ]
        )

    if not records:
        lines.append("No KernelBench result rows found.")
        return "\n".join(lines)

    first = records[0]
    level = first.level if first.level is not None else ""
    baseline_rows = []
    for (baseline_name,), group in sorted(group_records(records, ["baseline_name"]).items(), key=lambda item: str(item[0][0])):
        baseline_rows.append(
            summary_speedup_row(
                [
                    baseline_name or "",
                    run_name,
                    level,
                    first.model_name or "",
                    first.backend or "",
                    first.precision or "",
                ],
                summarize_records(group),
            )
        )

    lines.extend(
        [
            "## Speedup Summary",
            "",
            markdown_table(
                [
                    "Baseline",
                    "Run",
                    "Level",
                    "Model",
                    "Backend",
                    "Precision",
                    "Count",
                    "Pass",
                    "Fast1",
                    "Fast2",
                    "Fast1.01",
                    "Avg",
                    "GeoMean",
                    "EffGeo",
                    "P25",
                    "P50",
                    "P75",
                    "Min",
                    "Max",
                ],
                baseline_rows,
            ),
            "",
        ]
    )

    aggregate_rows = []
    for (baseline_name,), group in sorted(group_records(records, ["baseline_name"]).items(), key=lambda item: str(item[0][0])):
        summary = summarize_records(group)
        aggregate_rows.append(
            [
                baseline_name or "",
                summary["count"],
                summary["pass"],
                fmt_pct(summary["pass_rate"]),
                fmt_pct(summary["fast1_rate"]),
                fmt_pct(summary["fast1_01_rate"]),
                fmt_pct(summary["fast2_rate"]),
                fmt_num(summary["avg"]),
                fmt_num(summary["geomean"]),
                fmt_num(summary["effective_geomean"]),
                fmt_num(summary["p50"]),
                fmt_num(summary["p75"]),
            ]
        )
    lines.extend(
        [
            "## Aggregate",
            "",
            markdown_table(
                [
                    "Baseline",
                    "Count",
                    "Pass",
                    "Pass%",
                    "Fast1%",
                    "Fast1.01%",
                    "Fast2%",
                    "Avg",
                    "GeoMean",
                    "EffGeo",
                    "P50",
                    "P75",
                ],
                aggregate_rows,
            ),
            "",
        ]
    )

    failed = _dedupe_by_task([record for record in records if not record.success])
    if failed:
        bucket_counts = Counter(_error_bucket(record.error) for record in failed)
        lines.extend(
            [
                "## Failure Breakdown",
                "",
                markdown_table(
                    ["Bucket", "Count"],
                    [[bucket, count] for bucket, count in bucket_counts.most_common()],
                ),
                "",
                "## Failed Tasks",
                "",
                markdown_table(
                    ["Task", "Bucket", "Error"],
                    [
                        [
                            record.task_name,
                            _error_bucket(record.error),
                            _short_error(record.error),
                        ]
                        for record in failed[: args.max_failed_rows]
                    ],
                ),
                "",
            ]
        )

    speedup_records = [record for record in records if record.success and record.speedup is not None]
    top = sorted(speedup_records, key=lambda record: record.speedup or 0.0, reverse=True)[: args.max_task_rows]
    bottom = sorted(speedup_records, key=lambda record: record.speedup or 0.0)[: args.max_task_rows]
    if top:
        lines.extend(
            [
                "## Best Passed Tasks",
                "",
                markdown_table(
                    ["Baseline", "Task", "Speedup", "Kernel ms", "Baseline ms"],
                    [
                        [
                            record.baseline_name or "",
                            record.task_name,
                            fmt_num(record.speedup),
                            fmt_num(record.kernel_time_ms),
                            fmt_num(record.baseline_time_ms),
                        ]
                        for record in top
                    ],
                ),
                "",
                "## Slowest Passed Tasks",
                "",
                markdown_table(
                    ["Baseline", "Task", "Speedup", "Kernel ms", "Baseline ms"],
                    [
                        [
                            record.baseline_name or "",
                            record.task_name,
                            fmt_num(record.speedup),
                            fmt_num(record.kernel_time_ms),
                            fmt_num(record.baseline_time_ms),
                        ]
                        for record in bottom
                    ],
                ),
                "",
            ]
        )

    csv_rows = build_csv_rows(
        source="kernelbench",
        tag="",
        group_by="all",
        group_keys=[],
        records=records,
        input_path=eval_path.parent,
        notes="",
    )
    return markdown_with_csv_payload("\n".join(lines), csv_rows)


def _default_output_path(eval_path: Path) -> Path:
    return repo_root() / "benchmark" / "kernelbench" / "analysis" / f"kernelbench_{eval_path.parent.name}.md"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze external KernelBench eval_results.json into markdown.")
    parser.add_argument(
        "run_path",
        help="KernelBench run directory containing eval_results.json, or an eval_results*.json file.",
    )
    parser.add_argument(
        "--output-md",
        default=None,
        help="Markdown output path. Defaults to benchmark/kernelbench/analysis/kernelbench_<run>.md.",
    )
    parser.add_argument(
        "--baseline-dir",
        default=None,
        help="KernelBench timing directory. If omitted, inferred from eval metadata. Both eager and torch.compile default are read.",
    )
    parser.add_argument("--max-task-rows", type=int, default=20, help="Rows for best/slowest task tables.")
    parser.add_argument("--max-failed-rows", type=int, default=80, help="Rows for failed task table.")
    args = parser.parse_args()

    eval_path = resolve_kernelbench_eval_results(Path(args.run_path))
    output = Path(args.output_md) if args.output_md else _default_output_path(eval_path)
    write_markdown(output, build_markdown(args, eval_path=eval_path))
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
