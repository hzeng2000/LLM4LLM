#!/usr/bin/env python3
"""Generate a markdown summary for LLM4LLM optimizer results."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

from analysis_utils import (
    build_csv_rows,
    fmt_num,
    fmt_pct,
    filter_llm4llm_records_by_iteration,
    group_records,
    load_llm4llm_project_records,
    markdown_with_csv_payload,
    markdown_table,
    repo_root,
    summarize_records,
    summary_iteration_row,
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
    if "adapter failed" in lowered:
        return "adapter"
    if "real input" in lowered or "captured input" in lowered:
        return "real-input"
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
        deduped.setdefault((record.model_name, record.task_name), record)
    return list(deduped.values())


def _filter_records(records, args: argparse.Namespace):
    out = records
    if args.model:
        wanted = set(args.model)
        out = [record for record in out if record.model_name in wanted]
    if args.module:
        wanted = set(args.module)
        out = [record for record in out if record.module_name in wanted]
    return out


def load_records(args: argparse.Namespace):
    records, result_path, result_kind = load_llm4llm_project_records(
        Path(args.run_path),
        Path(args.workspace_root),
        include_archived=args.include_archived,
        run_name=args.run_name,
    )
    records = _filter_records(records, args)
    records = filter_llm4llm_records_by_iteration(records, args.iter)
    return records, result_path, result_kind


def build_markdown(args: argparse.Namespace, records, result_path: Path, result_kind: str) -> str:
    workspace_root = Path(args.workspace_root)
    run_names = sorted({record.run_name for record in records})
    run_label = run_names[0] if len(run_names) == 1 else ""

    lines: list[str] = [
        "# LLM4LLM Optimizer Run Summary",
        "",
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- Run path: `{Path(args.run_path)}`",
        f"- Result path: `{result_path}`",
        f"- Result kind: `{result_kind}`",
        f"- Workspace root: `{workspace_root}`",
        f"- Include archived: `{args.include_archived}`",
        f"- Run: `{run_label}`",
        f"- Iteration cutoff: `{args.iter if args.iter is not None else 'none'}`",
        f"- Result rows: `{len(records)}`",
        "",
        "## Metric Notes",
        "",
        "- `Pass` is `success == true` over all optimizer result rows.",
        "- Baselines are always reported for both `eager` and `torch_compile_default` when data is available.",
        "- `Fast1`, `Fast1.01`, and `Fast2` are `fast_p`: rows that pass and have final speedup above the threshold, divided by all rows.",
        "- `Avg`, `GeoMean`, `P25`, `P50`, `P75`, `Min`, and `Max` use passed rows with positive final speedup.",
        "- `EffGeo` assigns failed or missing-speedup rows a neutral `1.0x` before taking the geomean.",
        "- Current LLM4LLM final speedup is the validated replay speedup when available, not necessarily the fastest isolated iteration in history.",
        "- With `--iter N`, pass and speedup metrics are recomputed from saved per-iteration history using iterations `<= N`.",
        "- With `--iter N`, elapsed-time metrics are omitted because per-iteration wall time is not stored.",
        "",
    ]

    if not records:
        lines.append("No LLM4LLM optimizer result rows found.")
        return "\n".join(lines)

    first = records[0]
    baseline_groups = group_records(records, ["baseline_name"])
    baseline_rows = []
    for (baseline_name,), group in sorted(baseline_groups.items(), key=lambda item: str(item[0][0])):
        baseline_rows.append(
            summary_speedup_row(
                [
                    baseline_name or "",
                    run_label,
                    first.backend or "",
                    first.precision or "",
                ],
                summarize_records(group),
            )
        )
    iteration_records = [record for record in records if record.baseline_name == "eager"] or _dedupe_by_task(records)
    iteration_summary = summarize_records(iteration_records)
    lines.extend(
        [
            "## Speedup Summary",
            "",
            markdown_table(
                [
                    "Baseline",
                    "Run",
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
            "## Iteration Summary",
            "",
            markdown_table(
                [
                    "Run",
                    "Count",
                    "AvgIter",
                    "P50Iter",
                    "Iter1Pass",
                    "Iter1Fast1",
                    "FirstPassP50",
                    "BestIterP50",
                    "TotalTime(h)",
                ],
                [summary_iteration_row([run_label], iteration_summary)],
            ),
            "",
        ]
    )

    if any(record.model_name for record in records):
        model_groups = group_records(records, ["baseline_name", "model_name"])
        model_rows = []
        for (baseline_name, model_name), group in sorted(model_groups.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
            summary = summarize_records(group)
            model_rows.append(
                summary_speedup_row(
                    [
                        baseline_name or "",
                        model_name or "",
                    ],
                    summary,
                )
            )

        lines.extend(
            [
                "## Model Summary",
                "",
                markdown_table(
                    [
                        "Baseline",
                        "Model",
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
                    model_rows,
                ),
                "",
            ]
        )

    if any(record.module_name for record in records):
        module_groups = group_records(records, ["baseline_name", "module_name"])
        module_rows = []
        for (baseline_name, module_name), group in sorted(
            module_groups.items(),
            key=lambda item: (str(item[0][0]), str(item[0][1])),
        ):
            summary = summarize_records(group)
            module_rows.append(summary_speedup_row([baseline_name or "", module_name or ""], summary))
        lines.extend(
            [
                "## Module Summary",
                "",
                markdown_table(
                    [
                        "Baseline",
                        "Module",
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
                    module_rows[: args.max_module_rows],
                ),
                "",
            ]
        )

    aggregate_rows = []
    for (baseline_name,), group in sorted(baseline_groups.items(), key=lambda item: str(item[0][0])):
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
                    ["Model", "Task", "Bucket", "Error"],
                    [
                        [
                            record.model_name or "",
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
                    ["Baseline", "Model", "Task", "Speedup", "Kernel ms", "Baseline ms"],
                    [
                        [
                            record.baseline_name or "",
                            record.model_name or "",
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
                    ["Baseline", "Model", "Task", "Speedup", "Kernel ms", "Baseline ms"],
                    [
                        [
                            record.baseline_name or "",
                            record.model_name or "",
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
        source="llm4llm",
        tag="",
        group_by="all",
        group_keys=[],
        records=records,
        input_path=result_path.parent if result_path.is_file() else result_path,
        notes="",
    )
    return markdown_with_csv_payload("\n".join(lines), csv_rows)


def _default_output_path(records, run_path: Path, max_iter: int | None) -> Path:
    run_names = sorted({record.run_name for record in records})
    run_label = run_names[0] if len(run_names) == 1 else run_path.name
    iter_suffix = f"_iter_{max_iter}" if max_iter is not None else ""
    return repo_root() / "benchmark" / "kernelbench" / "analysis" / f"llm4llm_{run_label}{iter_suffix}.md"


def main() -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Analyze LLM4LLM summary.json or optimizer result.json files into markdown.")
    parser.add_argument(
        "run_path",
        help="LLM4LLM run directory with summary.json, summary.json file, result.json file, or a tree containing one optimizer run name.",
    )
    parser.add_argument(
        "--workspace-root",
        default=str(root / "workspace"),
        help="Workspace root used to derive model/module labels.",
    )
    parser.add_argument(
        "--output-md",
        default=None,
        help="Markdown output path. Defaults to benchmark/kernelbench/analysis/llm4llm_<run>.md.",
    )
    parser.add_argument("--include-archived", action="store_true", help="Include workspace archived folders.")
    parser.add_argument("--run-name", default=None, help="Required only when run_path contains multiple optimizer run names.")
    parser.add_argument("--model", action="append", default=[], help="Restrict to model name. Repeatable.")
    parser.add_argument("--module", action="append", default=[], help="Restrict to module name. Repeatable.")
    parser.add_argument("--iter", type=int, default=None, help="Recompute metrics using only iterations <= N.")
    parser.add_argument("--max-task-rows", type=int, default=20, help="Rows for best/slowest task tables.")
    parser.add_argument("--max-module-rows", type=int, default=120, help="Rows for module summary table.")
    parser.add_argument("--max-failed-rows", type=int, default=80, help="Rows for failed task table.")
    args = parser.parse_args()
    if args.iter is not None and args.iter <= 0:
        parser.error("--iter must be a positive integer")

    records, result_path, result_kind = load_records(args)
    output = Path(args.output_md) if args.output_md else _default_output_path(records, Path(args.run_path), args.iter)
    write_markdown(output, build_markdown(args, records, result_path, result_kind))
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
