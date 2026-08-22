from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_kernelbench_importable(kernelbench_root: Path) -> None:
    """Ensure `import src` works (KernelBench installs as module name `src`)."""
    if importlib.util.find_spec("src") is not None:
        return
    sys.path.insert(0, str(kernelbench_root))


def list_level_problems(kernelbench_root: Path, level: int) -> list[tuple[int, Path]]:
    problem_dir = kernelbench_root / "KernelBench" / f"level{level}"
    if not problem_dir.is_dir():
        raise FileNotFoundError(f"KernelBench problem dir not found: {problem_dir}")

    problems: list[tuple[int, Path]] = []
    for path in problem_dir.glob("*.py"):
        try:
            problem_id = int(path.name.split("_", 1)[0])
        except ValueError:
            continue
        problems.append((problem_id, path))
    problems.sort(key=lambda x: x[0])
    return problems


def infer_level_from_problem_path(problem_path: Path) -> int | None:
    for part in problem_path.parts:
        if part.startswith("level") and part[5:].isdigit():
            level = int(part[5:])
            if level in (1, 2, 3):
                return level
    return None


def load_baseline_json(baseline_dir: Path | None, baseline_file: str) -> dict[str, Any] | None:
    if baseline_dir is None:
        return None
    baseline_path = baseline_dir / baseline_file
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline json not found: {baseline_path}")
    return json.loads(baseline_path.read_text())


def get_baseline_time_ms(
    baseline_data: dict[str, Any] | None, *, level: int, problem_filename: str
) -> float | None:
    if not baseline_data:
        return None
    entry = baseline_data.get(f"level{level}", {}).get(problem_filename, {})
    mean = entry.get("mean")
    try:
        return float(mean) if mean is not None else None
    except (TypeError, ValueError):
        return None


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with open(tmp_path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def make_json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(v) for v in value]
    return str(value)


def sanitize_run_name_component(value: str) -> str:
    s = str(value).strip()
    s = s.replace("/", "_").replace("\\", "_")
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("._-")
    return s or "unnamed"


def validate_run_name(name: str) -> str:
    if not name:
        raise ValueError("run-name must be non-empty")
    if name in {".", ".."}:
        raise ValueError("run-name cannot be '.' or '..'")
    if "/" in name or "\\" in name:
        raise ValueError("run-name must not contain path separators ('/' or '\\\\')")
    return name


def default_run_name(
    *,
    model_name: str,
    backend: str,
    precision: str,
    level: int,
    problem_name: str | None = None,
    temperature: float | None = None,
    autotune_mode: str | None = None,  # None, "iat" (inject), or "pat" (prompt)
    no_rag: bool = False,
    no_restart: bool = False,
) -> str:
    def _format_temp(value: float) -> str:
        return f"{value:.3g}"

    if "/" in model_name:
        model_name = model_name.split("/")[-1]
    model_name = model_name.lower()

    parts = [
        sanitize_run_name_component(model_name),
        sanitize_run_name_component(backend),
        sanitize_run_name_component(precision),
        f"l{level}",
    ]
    if temperature is not None:
        parts.append(sanitize_run_name_component(f"t{_format_temp(temperature)}"))
    if autotune_mode:
        parts.append(autotune_mode)  # "iat" or "pat"
    if no_rag:
        parts.append("norag")
    if no_restart:
        parts.append("norestart")
    if problem_name:
        parts.append(sanitize_run_name_component(problem_name))
    run_name = "_".join(parts)
    return run_name[:160]


def save_candidates(
    candidates: list[dict[str, Any]],
    out_dir: Path,
    run_dir: Path,
    problem_id: int | None,
    problem_name: str,
    problem_filename: str,
) -> None:
    """Save candidate kernels to success/failed directories with metadata JSON."""
    candidates_root = out_dir / "candidates"
    success_dir = candidates_root / "success"
    failed_dir = candidates_root / "failed"
    success_dir.mkdir(parents=True, exist_ok=True)
    failed_dir.mkdir(parents=True, exist_ok=True)

    for c_idx, cand in enumerate(candidates, 1):
        cand_ok = bool(cand.get("compiled")) and bool(cand.get("correctness"))
        target_dir = success_dir if cand_ok else failed_dir
        iteration = cand.get("iteration")
        is_autotuned = cand.get("is_autotuned", False)

        iter_part = iteration if isinstance(iteration, int) else c_idx
        stem = f"iter_{iter_part:03d}"
        if is_autotuned:
            stem += "_autotune"
        code_path = target_dir / f"{stem}.py"
        code_path.write_text(cand.get("kernel_code") or "")

        meta = {k: v for k, v in cand.items() if k != "kernel_code"}
        meta.update(
            {
                "problem_id": problem_id,
                "problem_name": problem_name,
                "problem_file": problem_filename,
                "saved_kernel_path": str(code_path.relative_to(run_dir)),
            }
        )
        write_json(target_dir / f"{stem}.json", meta)


def build_history(
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build history dictionary with per-iteration details."""
    per_iteration: list[dict[str, Any]] = []

    for cand in candidates:
        iteration = cand.get("iteration")

        # Add to per_iteration list
        per_iteration.append({
            "iteration": iteration,
            "compiled": bool(cand.get("compiled")),
            "correct": bool(cand.get("correctness")),
            "kernel_time_ms": cand.get("kernel_time_ms"),
            "speedup": cand.get("speedup"),
            "error_short": (cand.get("error_details") or "")[:100] if not cand.get("correctness") else None,
        })

    return {
        "per_iteration": per_iteration,
    }
