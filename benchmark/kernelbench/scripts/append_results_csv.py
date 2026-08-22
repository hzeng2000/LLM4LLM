#!/usr/bin/env python3
"""Append KernelBench or LLM4LLM aggregate metrics to a CSV ledger."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from analysis_utils import (
    build_csv_rows,
    load_kernelbench_eval_records,
    load_llm4llm_project_records,
    markdown_table,
    read_csv_payload_from_markdown,
    repo_root,
    upsert_csv_rows,
)


KERNELBENCH_GROUPS = {
    "all": [],
    "run": ["run_name"],
    "level": ["level"],
    "run_level": ["run_name", "level"],
    "model_run": ["model_name", "run_name"],
}

LLM4LLM_GROUPS = {
    "all": [],
    "run": ["run_name"],
    "model": ["model_name"],
    "module": ["module_name"],
    "model_run": ["model_name", "run_name"],
    "module_run": ["module_name", "run_name"],
}


def _load_kernelbench_from_input(input_path: Path, args: argparse.Namespace):
    if args.include_archived:
        # Kept for CLI symmetry; a concrete archived run path works without scanning.
        pass
    records, eval_path, _baseline_file = load_kernelbench_eval_records(
        input_path,
        baseline_path=Path(args.baseline_dir) if args.baseline_dir else None,
    )
    return records, eval_path.parent


def _load_llm4llm_from_input(input_path: Path, workspace_root: Path, include_archived: bool, run_name: str | None):
    records, result_path, _result_kind = load_llm4llm_project_records(
        input_path,
        workspace_root,
        include_archived=include_archived,
        run_name=run_name,
    )
    return records, result_path.parent if result_path.is_file() else result_path


def _apply_row_overrides(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        updated = dict(row)
        if args.tag:
            updated["tag"] = args.tag
        if args.notes:
            updated["notes"] = args.notes
        out.append(updated)
    return out


def _build_rows(args: argparse.Namespace):
    input_path = Path(args.run_path or args.input)
    if input_path.suffix.lower() == ".md":
        rows = read_csv_payload_from_markdown(input_path)
        if args.source:
            mismatches = sorted({str(row.get("source", "")) for row in rows if row.get("source") != args.source})
            if mismatches:
                raise SystemExit(f"Markdown payload source mismatch: expected {args.source}, found {', '.join(mismatches)}")
        return _apply_row_overrides(rows, args)

    if not args.source:
        raise SystemExit("--source is required when input is a raw run path. It can be omitted for generated .md files.")

    if args.source == "kernelbench":
        records, resolved_input = _load_kernelbench_from_input(input_path, args)
        group_map = KERNELBENCH_GROUPS
    else:
        records, resolved_input = _load_llm4llm_from_input(
            input_path,
            Path(args.workspace_root),
            include_archived=args.include_archived,
            run_name=args.run_name,
        )
        group_map = LLM4LLM_GROUPS

    return build_csv_rows(
        source=args.source,
        tag=args.tag,
        group_by=args.group_by,
        group_keys=group_map[args.group_by],
        records=records,
        input_path=resolved_input,
        notes=args.notes,
    )


def _print_preview(rows: list[dict[str, Any]]) -> None:
    print(
        markdown_table(
            ["Source", "Tag", "Baseline", "Group", "Count", "Pass", "Fast1", "Fast2", "GeoMean", "P50", "P75"],
            [
                [
                    row.get("source", ""),
                    row.get("tag", ""),
                    row.get("baseline_name", ""),
                    row.get("group", ""),
                    row.get("count", ""),
                    row.get("pass", ""),
                    row.get("fast1_count", ""),
                    row.get("fast2_count", ""),
                    row.get("geomean", ""),
                    row.get("p50", ""),
                    row.get("p75", ""),
                ]
                for row in rows
            ],
        )
    )


def main() -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Append aggregate benchmark metrics to a CSV ledger.")
    parser.add_argument("--source", choices=["kernelbench", "llm4llm"], default=None, help="Result source type. Required for raw run paths; optional for generated markdown.")
    parser.add_argument(
        "run_path",
        nargs="?",
        help="Concrete run path. KernelBench: external run dir or eval_results*.json. LLM4LLM: summary run dir, summary.json, result.json, or one-run tree.",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Deprecated alias for run_path.",
    )
    parser.add_argument(
        "--workspace-root",
        default=str(root / "workspace"),
        help="Workspace root used to derive LLM4LLM model/module labels.",
    )
    parser.add_argument(
        "--baseline-dir",
        default=None,
        help="KernelBench timing directory. If omitted, inferred from eval metadata. Both eager and torch.compile default are read.",
    )
    parser.add_argument(
        "--output-csv",
        default=str(root / "benchmark" / "kernelbench" / "analysis" / "results_summary.csv"),
        help="CSV output path. Existing rows with the same source/tag/group_by/group/baseline_name are replaced.",
    )
    parser.add_argument("--group-by", default="all", help="Grouping key. Defaults to one aggregate row per baseline for the run.")
    parser.add_argument("--include-archived", action="store_true", help="Allow archived result folders under the given path.")
    parser.add_argument("--run-name", default=None, help="For LLM4LLM only: select one run when run_path contains multiple run names.")
    parser.add_argument("--tag", default="", help="Optional experiment tag stored in CSV.")
    parser.add_argument("--notes", default="", help="Optional notes stored in CSV.")
    parser.add_argument("--dry-run", action="store_true", help="Print rows without appending to CSV.")
    args = parser.parse_args()

    if args.run_path is None and args.input is None:
        parser.error("run_path is required; pass a concrete run directory or result file.")

    input_path = Path(args.run_path or args.input)
    if input_path.suffix.lower() != ".md":
        if args.source is None:
            parser.error("--source is required when input is a raw run path. It can be omitted for generated .md files.")
        valid_groups = KERNELBENCH_GROUPS if args.source == "kernelbench" else LLM4LLM_GROUPS
        if args.group_by not in valid_groups:
            valid = ", ".join(sorted(valid_groups))
            raise SystemExit(f"Invalid --group-by {args.group_by!r} for {args.source}; choose one of: {valid}")

    rows = _build_rows(args)
    if not rows:
        print("No rows to append.")
        return 1

    if args.dry_run:
        _print_preview(rows)
        print(f"Dry run: {len(rows)} rows not appended.")
        return 0

    output_csv = Path(args.output_csv)
    replaced, appended = upsert_csv_rows(output_csv, rows)
    print(f"Upserted {len(rows)} rows to {output_csv} ({replaced} replaced, {appended} appended)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
