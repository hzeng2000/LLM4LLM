#!/usr/bin/env python3
"""Find all GPT-5.4 / GLM-5 markdown analysis files and append them to results_summary.csv.

Usage:
    python benchmark/kernelbench/scripts/append_md_to_csv.py gpt-5.4
    python benchmark/kernelbench/scripts/append_md_to_csv.py glm-5
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path


def find_md_files(analysis_dir: Path, model: str, source: str | None) -> list[Path]:
    """Find matching markdown files for the given model."""
    model_escaped = re.escape(model)
    files = sorted(analysis_dir.glob("*.md"))

    matched = []
    for f in files:
        stem = f.stem
        # Match both kernelbench_*_{model}_* and llm4llm_{model}_*
        if re.search(rf'(?:^|_)(?:{model_escaped})(?:$|_)', stem, re.IGNORECASE):
            if source:
                if source == "kernelbench" and not stem.startswith("kernelbench_"):
                    continue
                if source == "llm4llm" and not stem.startswith("llm4llm_"):
                    continue
            matched.append(f)
    return matched


def append_to_csv(md_path: Path, analysis_dir: Path, script_dir: Path, dry_run: bool) -> bool:
    """Run append_results_csv.py for a single markdown file."""
    tag = md_path.stem  # filename without .md
    script = script_dir / "append_results_csv.py"

    cmd = [
        sys.executable,
        str(script),
        str(md_path),
        "--tag", tag,
    ]

    if dry_run:
        print(f"[DRY RUN] Would run: {' '.join(cmd)}")
        return True

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    print(result.stdout.strip())
    if result.returncode != 0:
        print(f"  ERROR: {result.stderr.strip()}", file=sys.stderr)
        return False
    if result.stderr.strip():
        print(f"  stderr: {result.stderr.strip()}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Append all model-related markdown analysis files to results_summary.csv.",
    )
    parser.add_argument("model", help="Model name, e.g. 'gpt-5.4' or 'glm-5'")
    parser.add_argument(
        "--source",
        choices=["kernelbench", "llm4llm"],
        default=None,
        help="Filter by source type. If omitted, both sources are processed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List matching files without appending.",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    analysis_dir = script_dir.parent / "analysis"

    if not analysis_dir.exists():
        print(f"Analysis directory not found: {analysis_dir}", file=sys.stderr)
        return 1

    files = find_md_files(analysis_dir, args.model, args.source)

    if not files:
        print(f"No markdown files found for model '{args.model}' in {analysis_dir}")
        print(f"  (source filter: {args.source or 'all'})")
        return 1

    print(f"Found {len(files)} markdown file(s) for model '{args.model}':")
    for f in files:
        print(f"  {f.name}")

    if args.dry_run:
        print("\nDry run complete. Use --dry-run to preview, omit to execute.")
        return 0

    success = True
    for f in files:
        if not append_to_csv(f, analysis_dir, script_dir, dry_run=False):
            success = False

    if success:
        print(f"\nAll {len(files)} file(s) appended successfully.")
    else:
        print(f"\nSome files failed. Check errors above.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
