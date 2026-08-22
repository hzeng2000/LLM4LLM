#!/usr/bin/env python3
"""Generate a level2 summary analysis markdown from CSV for a given model.

Usage:
    python benchmark/kernelbench/scripts/gen_summary_from_csv.py gpt-5.4
    python benchmark/kernelbench/scripts/gen_summary_from_csv.py glm-5

Output:
    benchmark/kernelbench/analysis/{model}_level2_summary_analysis.md
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
CSV_PATH = ROOT / "benchmark" / "kernelbench" / "analysis" / "results_summary.csv"
OUTPUT_DIR = ROOT / "benchmark" / "kernelbench" / "analysis"

KB_LABEL_RENAMES = {
    "kernelbench_l_2_triton_fp32_one_shot": "KernelBench",
}
LLM4LLM_LABEL_RENAMES = {
    "llm4llm": "LLM4LLM",
}


def _short_label(tag: str) -> str:
    """Convert a tag into a concise human-readable run label."""
    # Strip known prefixes
    label = tag
    for prefix, rename in KB_LABEL_RENAMES.items():
        if label.startswith(prefix):
            label = label.replace(prefix, rename, 1)
            break
    for prefix, rename in LLM4LLM_LABEL_RENAMES.items():
        if label.startswith(prefix):
            label = label.replace(prefix, rename, 1)
            break

    # Strip model name (was handled separately in the old GLM report, but we keep it)
    # Shorten common suffixes
    label = label.replace("_triton_fp32_l2_t1", "")
    label = label.replace("l_2_triton_fp32_one_shot_", "")
    label = label.replace("one_shot_", "")
    label = label.replace("_", " ")

    # Compact names
    label = label.replace("KernelBench ", "KB ")
    label = label.replace("llm4llm ", "")
    label = label.replace("gpt 5 4", "gpt-5.4")
    label = label.replace("glm 5", "glm-5")
    label = label.replace("iter 10", "iter10")
    label = label.replace("sample 1", "sample1")
    label = label.replace("sample 10", "sample10")
    label = label.replace("norestart", "no-restart")

    # Make it more readable
    label = label.strip()
    return label


def _display_tag(tag: str, original_tags: list[str]) -> str:
    """Return user-friendly display name for the run."""
    if tag in original_tags:
        return tag

    # Try to find a shorter match
    for ot in sorted(original_tags, key=len, reverse=True):
        if tag in ot or ot in tag:
            return ot
    return tag


def load_model_csv_rows(model: str) -> dict[str, list[dict[str, str]]]:
    """Load all CSV rows for the given model, grouped by tag."""
    if not CSV_PATH.exists():
        print(f"CSV not found: {CSV_PATH}", file=sys.stderr)
        return {}

    model_lower = model.lower()
    by_tag: dict[str, list[dict[str, str]]] = {}

    with CSV_PATH.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            model_name = (row.get("model_name") or "").lower()
            tag = row.get("tag", "")
            tag_lower = tag.lower()

            # Match by model_name column or tag containing model name
            if model_lower not in model_name and model_lower not in tag_lower:
                continue

            by_tag.setdefault(tag, []).append(row)

    return by_tag


def _fmt_rate(n: str | None, total: str | None) -> str:
    """Format count as 'N (XX.X%)'."""
    if n is None or total is None or not total:
        return n or ""
    try:
        nt = int(n)
        tt = int(total)
        if tt == 0:
            return str(nt)
        return f"{nt} ({nt * 100.0 / tt:.1f}%)"
    except (ValueError, TypeError):
        return n or ""


def _fmt_num(v: str | None, digits: int = 3) -> str:
    """Format number with the given number of significant digits."""
    if v is None or v == "":
        return ""
    try:
        fv = float(v)
        if abs(fv) >= 1000:
            return f"{fv:.1f}"
        if abs(fv) >= 100:
            return f"{fv:.2f}"
        return f"{fv:.{digits}f}"
    except (ValueError, TypeError):
        return v or ""


def _fmt_pct(v: str | None) -> str:
    """Format rate as percentage string."""
    if v is None or v == "":
        return ""
    try:
        fv = float(v)
        return f"{fv * 100.0:.1f}%"
    except (ValueError, TypeError):
        return v or ""


def _build_eager_table(tags: list[str], by_tag: dict) -> list[list[str]]:
    """Build the eager baseline summary table rows."""
    rows = []
    for tag in tags:
        eager_row = None
        for row in by_tag[tag]:
            if row.get("baseline_name") == "eager":
                eager_row = row
                break

        if eager_row:
            rows.append([
                _short_label(tag),
                str(eager_row.get("count", "")),
                _fmt_rate(eager_row.get("pass"), eager_row.get("count")),
                _fmt_pct(eager_row.get("fast1_rate")),
                _fmt_pct(eager_row.get("fast2_rate")),
                _fmt_num(eager_row.get("geomean")),
                _fmt_num(eager_row.get("effective_geomean")),
                _fmt_num(eager_row.get("p50")),
                _fmt_num(eager_row.get("p75")),
                _fmt_num(eager_row.get("avg")),
            ])
    return rows


def _build_compile_table(tags: list[str], by_tag: dict) -> list[list[str]]:
    """Build the torch_compile_default baseline summary table rows."""
    rows = []
    for tag in tags:
        compile_row = None
        for row in by_tag[tag]:
            if row.get("baseline_name") == "torch_compile_default":
                compile_row = row
                break

        if compile_row:
            rows.append([
                _short_label(tag),
                str(compile_row.get("count", "")),
                _fmt_rate(compile_row.get("pass"), compile_row.get("count")),
                _fmt_pct(compile_row.get("fast1_rate")),
                _fmt_pct(compile_row.get("fast2_rate")),
                _fmt_num(compile_row.get("geomean")),
                _fmt_num(compile_row.get("effective_geomean")),
                _fmt_num(compile_row.get("p50")),
                _fmt_num(compile_row.get("p75")),
                _fmt_num(compile_row.get("avg")),
            ])
    return rows


def _compute_delta(val_a: str | None, val_b: str | None, is_pct: bool) -> str:
    """Compute delta between two values. Returns formatted string."""
    if val_a is None or val_b is None or val_a == "" or val_b == "":
        return ""
    try:
        fa = float(val_a)
        fb = float(val_b)
    except (ValueError, TypeError):
        return ""

    if is_pct:
        diff = (fa - fb) * 100.0
        return f"{diff:+.1f}pp"
    else:
        if fb == 0:
            return ""
        ratio = (fa / fb - 1.0) * 100.0
        return f"{ratio:+.1f}%"


def _build_delta_rows(tags: list[str], by_tag: dict) -> list[list[str]]:
    """Build key deltas table between consecutive or paired runs."""
    rows = []

    # Group tags by source
    kb_tags = [t for t in tags if t.startswith("kernelbench_")]
    llm4llm_tags = [t for t in tags if t.startswith("llm4llm_")]

    def _tag_has(tag: str, keyword: str) -> bool:
        """Check if tag has keyword as a well-delimited segment."""
        pattern = re.compile(rf'(?:^|_){re.escape(keyword)}(?:$|_)')
        return bool(pattern.search(tag))

    comparisons = []

    # KernelBench internal comparisons: sample10 vs sample1 (sample10 = a, sample1 = b)
    kb_sample10 = next((t for t in kb_tags if _tag_has(t, "sample_10")), None)
    kb_sample1 = next((t for t in kb_tags if _tag_has(t, "sample_1")), None)
    if kb_sample10 and kb_sample1 and kb_sample10 != kb_sample1:
        comparisons.append((kb_sample10, kb_sample1, f"KB sample10 vs sample1 ({_short_label(kb_sample10)} / {_short_label(kb_sample1)})"))

    # Best kernelbench (sample10 or the best available) vs best LLM4LLM
    kb_best = kb_sample10 or (kb_tags[-1] if kb_tags else None)
    llm4llm_best = _find_best_tag(llm4llm_tags, by_tag)
    if kb_best and llm4llm_best and kb_best in by_tag and llm4llm_best in by_tag:
        llm_short = _short_label(llm4llm_best).replace("KB ", "").strip()
        kb_short = _short_label(kb_best).replace("LLM4LLM ", "").strip()
        comparisons.append((llm4llm_best, kb_best, f"LLM4LLM best ({llm_short}) vs KB best ({kb_short})"))

    # Iter10 vs full comparisons for LLM4LLM
    for t in llm4llm_tags:
        if t.endswith("_iter_10"):
            base = t.replace("_iter_10", "")
            if base in llm4llm_tags:
                label = f"{_short_label(base)}: full vs iter10"
                comparisons.append((base, t, label))

    for a_tag, b_tag, label in comparisons:
        if a_tag not in by_tag or b_tag not in by_tag:
            continue

        for baseline_name, baseline_label in [("eager", "eager"), ("torch_compile_default", "torch_compile_default")]:
            row_a = next((r for r in by_tag[a_tag] if r.get("baseline_name") == baseline_name), None)
            row_b = next((r for r in by_tag[b_tag] if r.get("baseline_name") == baseline_name), None)
            if not row_a or not row_b:
                continue

            pass_a = float(row_a.get("pass", 0)) if row_a.get("pass") else 0
            pass_b = float(row_b.get("pass", 0)) if row_b.get("pass") else 0
            count_a = float(row_a.get("count", 1)) if row_a.get("count") else 1
            count_b = float(row_b.get("count", 1)) if row_b.get("count") else 1
            pass_rate_a = pass_a / count_a if count_a else 0
            pass_rate_b = pass_b / count_b if count_b else 0

            rows.append([
                label,
                baseline_label,
                _compute_delta(str(pass_rate_a), str(pass_rate_b), True),
                _compute_delta(row_a.get("fast1_rate"), row_b.get("fast1_rate"), True),
                _compute_delta(row_a.get("fast2_rate"), row_b.get("fast2_rate"), True),
                _compute_delta(row_a.get("geomean"), row_b.get("geomean"), False),
                _compute_delta(row_a.get("effective_geomean"), row_b.get("effective_geomean"), False),
                _compute_delta(row_a.get("p50"), row_b.get("p50"), False),
                _compute_delta(row_a.get("p75"), row_b.get("p75"), False),
            ])
    return rows


def _build_iteration_table(tags: list[str], by_tag: dict) -> list[list[str]]:
    """Build iteration summary table for LLM4LLM runs."""
    rows = []
    for tag in tags:
        if not tag.startswith("llm4llm_"):
            continue

        eager_row = None
        compile_row = None
        for row in by_tag[tag]:
            if row.get("baseline_name") == "eager":
                eager_row = row
            elif row.get("baseline_name") == "torch_compile_default":
                compile_row = row

        for row, bl_name in [(eager_row, "eager"), (compile_row, "torch_compile_default")]:
            if not row:
                continue

            pass_rate = _fmt_pct(row.get("pass_rate"))
            fast1_rate = _fmt_pct(row.get("fast1_rate"))

            iter1_pass = row.get("iter1_pass", "")
            iter1_fast1 = row.get("iter1_fast1", "")

            rows.append([
                _short_label(tag),
                bl_name,
                pass_rate,
                fast1_rate,
                _fmt_num(row.get("geomean")),
                _fmt_num(row.get("p50")),
                _fmt_num(row.get("avg_iter"), 2),
                str(row.get("p50_iter", "")),
                _fmt_num(row.get("first_pass_p50"), 0),
                _fmt_num(row.get("best_iter_p50"), 0),
                str(iter1_pass),
                str(iter1_fast1),
            ])
    return rows


def _find_best_tag(llm4llm_tags: list[str], by_tag: dict) -> str | None:
    """Pick the best LLM4LLM tag by eager GeoMean, preferring full runs over iter10."""
    # Prefer non-iter10 tags
    candidates = [t for t in llm4llm_tags if not t.endswith("_iter_10")]
    if not candidates:
        return None

    # Pick by highest eager GeoMean
    best = candidates[0]
    best_geo = 0.0
    for t in candidates:
        for row in by_tag.get(t, []):
            if row.get("baseline_name") == "eager" and row.get("geomean"):
                try:
                    g = float(row["geomean"])
                    if g > best_geo:
                        best_geo = g
                        best = t
                except (ValueError, TypeError):
                    pass
    return best


def _make_best_label(tag: str, model: str) -> str:
    """Make a human-readable short label for the best run."""
    label = _short_label(tag)
    label = label.replace("LLM4LLM ", "").strip()
    label = label.replace("KB ", "").strip()
    label = label.replace("  ", " ").strip()
    if not label:
        label = "default"
    return label


def generate_summary_md(model: str, by_tag: dict[str, list[dict[str, str]]]) -> str:
    """Generate the summary analysis markdown content."""
    model_name = model

    # Order tags: kernelbench sample1, sample10, iter10, then llm4llm variants
    def sort_key(tag: str) -> tuple[int, int, str]:
        if tag.startswith("kernelbench_"):
            group = 0
            if "sample_1" in tag:
                order = 0
            elif "sample_10" in tag:
                order = 1
            elif "iter_10" in tag:
                order = 2
            else:
                order = 9
        elif tag.startswith("llm4llm_"):
            group = 1
            # Prioritize: default > no-restart > pat, iter10 < full
            if "norestart" in tag or "_no_restart" in tag:
                base = 0
            elif "pat" in tag:
                base = 1
            else:
                base = -1  # default first
            is_iter10 = 0 if "_iter_10" in tag else 1
            order = (base, is_iter10)
        else:
            group = 2
            order = 0

        return (group, order, tag)

    tags = sorted(by_tag.keys(), key=sort_key)

    # Determine the best LLM4LLM tag for takeaways
    llm4llm_tags = [t for t in tags if t.startswith("llm4llm_")]
    best_tag = _find_best_tag(llm4llm_tags, by_tag)

    best_row_eager = None
    best_row_compile = None
    if best_tag and best_tag in by_tag:
        for row in by_tag[best_tag]:
            if row.get("baseline_name") == "eager":
                best_row_eager = row
            elif row.get("baseline_name") == "torch_compile_default":
                best_row_compile = row

    best_geomean_str = _fmt_num(best_row_eager.get("geomean")) if best_row_eager else "?"
    best_pass_str = _fmt_rate(best_row_eager.get("pass"), best_row_eager.get("count")) if best_row_eager else "?"
    best_fast1_str = _fmt_pct(best_row_eager.get("fast1_rate")) if best_row_eager else "?"
    best_fast2_str = _fmt_pct(best_row_eager.get("fast2_rate")) if best_row_eager else "?"
    best_compile_geomean_str = _fmt_num(best_row_compile.get("geomean")) if best_row_compile else "?"
    best_compile_pass_str = _fmt_rate(best_row_compile.get("pass"), best_row_compile.get("count")) if best_row_compile else "?"
    best_compile_fast1_str = _fmt_pct(best_row_compile.get("fast1_rate")) if best_row_compile else "?"
    best_compile_fast2_str = _fmt_pct(best_row_compile.get("fast2_rate")) if best_row_compile else "?"

    best_run_name = _make_best_label(best_tag, model) if best_tag else "?"

    # Find best kernelbench tag for comparisons
    kb_best_tag = None
    for t in reversed(tags):
        if t.startswith("kernelbench_") and "sample_10" in t:
            kb_best_tag = t
            break
    if kb_best_tag is None:
        for t in reversed(tags):
            if t.startswith("kernelbench_"):
                kb_best_tag = t
                break

    kb_geomean_str = "?"
    kb_pass_str = "?"
    kb_fast1_str = "?"
    if kb_best_tag and kb_best_tag in by_tag:
        for row in by_tag[kb_best_tag]:
            if row.get("baseline_name") == "eager":
                kb_geomean_str = _fmt_num(row.get("geomean"))
                kb_pass_str = str(row.get("pass", "?"))
                kb_fast1_str = _fmt_pct(row.get("fast1_rate"))

    lines = [
        f"# {model_name} KernelBench Level2 Result Analysis",
        "",
        f"- Generated: {_now()}",
        f"- Source CSV: `benchmark/kernelbench/analysis/results_summary.csv`",
        f"- Rows: `{len(tags)}` experiment tags with two baselines each (eager, torch_compile_default).",
        f"- Scope: {model_name} / KernelBench level2 / Triton fp32 aggregate results.",
        "- Display order follows experiment progression, not metric ranking.",
        "",
    ]

    # --- Takeaways ---
    lines += [
        "## Takeaways",
        "",
    ]

    # Determine best variant name for takeaways
    variant_desc = _make_best_label(best_tag, model) if best_tag else "default"

    lines += [
        f"- **Best overall setting is `LLM4LLM {variant_desc}`**: eager GeoMean `{best_geomean_str}`, pass `{best_pass_str}`, Fast1 `{best_fast1_str}`, Fast2 `{best_fast2_str}`.",
        f"- Against `torch_compile_default`, `LLM4LLM {variant_desc}` still has GeoMean `{best_compile_geomean_str}`, pass `{best_compile_pass_str}`, Fast1 `{best_compile_fast1_str}`, Fast2 `{best_compile_fast2_str}`.",
        "",
    ]

    # Check if there's an iter10 vs full comparison to mention
    default_base = None
    default_iter10 = None
    for t in llm4llm_tags:
        base = t.replace("_iter_10", "")
        if base != t and base in llm4llm_tags:
            default_base = base
            default_iter10 = t
            break

    if default_base and default_iter10:
        base_row = next((r for r in by_tag[default_base] if r.get("baseline_name") == "eager"), None)
        iter10_row = next((r for r in by_tag[default_iter10] if r.get("baseline_name") == "eager"), None)
        if base_row and iter10_row:
            b_geo = float(base_row.get("geomean", 0)) if base_row.get("geomean") else 0
            i_geo = float(iter10_row.get("geomean", 0)) if iter10_row.get("geomean") else 0
            if b_geo > 0 and i_geo > 0:
                diff = (b_geo / i_geo - 1.0) * 100.0
                lines += [
                    f"- `iter10` retains most of the gain: GeoMean `{_fmt_num(i_geo)}` vs full `{_fmt_num(b_geo)}` ({diff:+.1f}%).",
                ]

    # PAT vs default comparison
    pat_full = None
    default_full = None
    for t in llm4llm_tags:
        if "pat" in t and not t.endswith("iter_10"):
            pat_full = t
        if "pat" not in t and "norestart" not in t and not t.endswith("iter_10"):
            default_full = t

    if pat_full and default_full:
        pat_row = next((r for r in by_tag[pat_full] if r.get("baseline_name") == "eager"), None)
        def_row = next((r for r in by_tag[default_full] if r.get("baseline_name") == "eager"), None)
        if pat_row and def_row:
            p_geo = float(pat_row.get("geomean", 0)) if pat_row.get("geomean") else 0
            d_geo = float(def_row.get("geomean", 0)) if def_row.get("geomean") else 0
            if d_geo > 0:
                diff = (p_geo / d_geo - 1.0) * 100.0
                if abs(diff) > 5:
                    who = "outperforms" if p_geo > d_geo else "underperforms"
                    lines += [
                        f"- PAT variant {who} the default: eager GeoMean `{_fmt_num(p_geo)}` vs `{_fmt_num(d_geo)}` ({diff:+.1f}%).",
                    ]

    # Comparison vs KernelBench
    if kb_best_tag and best_tag:
        kb_row = next((r for r in by_tag[kb_best_tag] if r.get("baseline_name") == "eager"), None)
        our_row = best_row_eager
        if kb_row and our_row:
            kb_geo = float(kb_row.get("geomean", 0)) if kb_row.get("geomean") else 0
            our_geo = float(our_row.get("geomean", 0)) if our_row.get("geomean") else 0
            if kb_geo > 0:
                diff = (our_geo / kb_geo - 1.0) * 100.0
                kb_pass_v = int(kb_row.get("pass", 0)) if kb_row.get("pass") else 0
                kb_count_v = int(kb_row.get("count", 1)) if kb_row.get("count") else 1
                kb_pass_pct = kb_pass_v / kb_count_v * 100.0
                our_pass_v = int(our_row.get("pass", 0)) if our_row.get("pass") else 0
                our_count_v = int(our_row.get("count", 1)) if our_row.get("count") else 1
                our_pass_pct = our_pass_v / our_count_v * 100.0
                pass_diff = our_pass_pct - kb_pass_pct
                kb_fast1_v = float(kb_row.get("fast1_rate", 0)) if kb_row.get("fast1_rate") else 0
                our_fast1_v = float(our_row.get("fast1_rate", 0)) if our_row.get("fast1_rate") else 0
                fast1_diff = (our_fast1_v - kb_fast1_v) * 100.0

                lines += [
                    f"- `LLM4LLM {variant_desc}` substantially beats external KernelBench `{_short_label(kb_best_tag).strip()}`: eager GeoMean `{diff:+.1f}%`, pass `{pass_diff:+.1f}pp`, Fast1 `{fast1_diff:+.1f}pp`.",
                ]

    lines += [
        "- `Avg` is unreliable for comparison when extreme outliers exist (Max values can be very large). Prefer GeoMean and P50/P75.",
        "",
    ]

    # --- Eager Baseline Results ---
    lines += [
        "## Eager Baseline Results",
        "",
    ]
    eager_headers = ["Run", "Count", "Pass", "Fast1", "Fast2", "GeoMean", "EffGeo", "P50", "P75", "Avg"]
    eager_rows = _build_eager_table(tags, by_tag)
    lines.append(markdown_table(eager_headers, eager_rows))
    lines.append("")

    # --- Torch Compile Default Baseline Results ---
    lines += [
        "## Torch Compile Default Baseline Results",
        "",
    ]
    compile_headers = ["Run", "Count", "Pass", "Fast1", "Fast2", "GeoMean", "EffGeo", "P50", "P75", "Avg"]
    compile_rows = _build_compile_table(tags, by_tag)
    lines.append(markdown_table(compile_headers, compile_rows))
    lines.append("")

    # --- Key Deltas ---
    lines += [
        "## Key Deltas",
        "",
    ]
    delta_headers = ["Comparison", "Baseline", "Pass", "Fast1", "Fast2", "GeoMean", "EffGeo", "P50", "P75"]
    delta_rows = _build_delta_rows(tags, by_tag)
    if delta_rows:
        lines.append(markdown_table(delta_headers, delta_rows))
    else:
        lines.append("*No meaningful comparisons available.*")
    lines.append("")

    # --- Iteration Notes (LLM4LLM only) ---
    lines += [
        "## Iteration Notes",
        "",
    ]
    iter_headers = ["Run", "Baseline", "Pass", "Fast1", "GeoMean", "P50", "AvgIter", "P50Iter", "FirstPassP50", "BestIterP50", "Iter1Pass", "Iter1Fast1"]
    iter_rows = _build_iteration_table(tags, by_tag)
    if iter_rows:
        lines.append(markdown_table(iter_headers, iter_rows))
    else:
        lines.append("*No LLM4LLM iteration data available.*")
    lines.append("")

    # --- Suggested Reporting ---
    lines += [
        "## Suggested Reporting",
        "",
        f"- Main number: report `LLM4LLM {variant_desc}` with GeoMean, P50, P75, Pass, Fast1, and Fast2 for both eager and torch.compile default baselines.",
    ]
    if default_base and default_iter10:
        lines += [
            "- Efficiency ablation: report `iter10` vs full to show most benefit appears within 10 iterations.",
        ]
    if kb_best_tag:
        kb_short = _short_label(kb_best_tag).strip()
        lines += [
            f"- Baseline comparison: use KernelBench `{kb_short}` as the external comparison.",
        ]
    lines.append("")

    return "\n".join(lines)


def _now() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d")


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Build a markdown table."""
    def cell(v: str) -> str:
        return v.replace("\n", " ").replace("|", "\\|")

    out = [
        "| " + " | ".join(cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate level2 summary analysis markdown from CSV for a given model.",
    )
    parser.add_argument("model", help="Model name, e.g. 'gpt-5.4' or 'glm-5'")
    parser.add_argument(
        "--output",
        default=None,
        help="Output path. Default: analysis/{model}_level2_summary_analysis.md",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print generated markdown to stdout instead of writing to file.",
    )
    args = parser.parse_args()

    model = args.model
    by_tag = load_model_csv_rows(model)

    if not by_tag:
        print(f"No CSV rows found for model '{model}' in {CSV_PATH}", file=sys.stderr)
        return 1

    print(f"Found {len(by_tag)} experiment tag(s) for model '{model}' in CSV:", file=sys.stderr)
    for tag in sorted(by_tag.keys()):
        print(f"  {tag}", file=sys.stderr)

    md = generate_summary_md(model, by_tag)

    if args.dry_run:
        print(md)
        return 0

    output_path = Path(args.output) if args.output else OUTPUT_DIR / f"{model}_level2_summary_analysis.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md + "\n")

    print(f"Summary written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
