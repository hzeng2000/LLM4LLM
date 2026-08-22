"""Family-scoped optimization skill support.

Every extracted module gets a family-scoped skill record. Families are kept
narrow by deriving a stable identifier from the module type plus a lightweight
structural fingerprint. This keeps experience local to the same operator family
instead of becoming a global prompt memory.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from torch import nn


def _current_skill_hardware() -> tuple[str, str]:
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu", "CPU"
        try:
            from llm4llm.optimizer.hardware_specs import get_gpu_spec, get_current_gpu_name, normalize_gpu_name
            spec = get_gpu_spec()
            if spec is not None and getattr(spec, "name", None):
                name = str(spec.name)
                return _slugify(name, max_len=64), name
            raw_name = get_current_gpu_name()
            normalized = normalize_gpu_name(raw_name)
            name = str(normalized or raw_name)
            return _slugify(name, max_len=64), name
        except Exception:
            name = str(torch.cuda.get_device_name(0))
            return _slugify(name, max_len=64), name
    except Exception:
        return "unknown_gpu", "Unknown GPU"


_SE_MODULE_TYPES = {"SqueezeExcitation"}
_SE_FAMILY_ID = "squeeze_excitation__pool_fc_relu_fc_gate_mul"
_SE_FAMILY_FINGERPRINT = "adaptiveavgpool2d->fc1->relu->fc2->gate->mul"


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalize_text(value: Any, max_len: int = 180) -> str:
    text = " ".join(str(value or "").split()).strip()
    return text[:max_len] if len(text) > max_len else text


def _slugify(value: Any, max_len: int = 160) -> str:
    text = _normalize_text(value, max_len=max_len * 2).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    text = re.sub(r"_+", "_", text)
    if not text:
        return "unknown"
    return text[:max_len].strip("_") or "unknown"


def _dedupe_texts(items: list[Any], max_items: int | None = None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        text = _normalize_text(item)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if max_items is not None and len(out) >= max_items:
            break
    return out


def _as_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _skill_root() -> Path:
    return Path(__file__).parent / "knowledge_base" / "family_skills"


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_reference_path(path_like: str | None) -> Path | None:
    if not path_like:
        return None
    candidate = Path(path_like)
    if candidate.is_absolute():
        return candidate if candidate.exists() else None
    rooted = _repo_root() / candidate
    if rooted.exists():
        return rooted
    relative = Path(__file__).parent / candidate
    return relative if relative.exists() else None


def _load_reference_snippet(snippet: dict[str, Any], max_chars: int = 5000) -> tuple[str, str, str] | None:
    path = _resolve_reference_path(str(snippet.get('path') or ''))
    if path is None or not path.exists():
        return None
    title = _normalize_text(snippet.get('title') or path.name, max_len=120)
    notes = _normalize_text(snippet.get('notes') or '', max_len=240)
    try:
        line_start = max(1, int(snippet.get('line_start') or 1))
    except Exception:
        line_start = 1
    try:
        line_end = int(snippet.get('line_end') or 0)
    except Exception:
        line_end = 0
    lines = path.read_text(encoding='utf-8').splitlines()
    if line_end <= 0 or line_end > len(lines):
        line_end = len(lines)
    if line_start > line_end:
        line_start = max(1, min(line_start, len(lines)))
        line_end = max(line_start, line_end)
    body = "\n".join(lines[line_start - 1:line_end])
    if len(body) > max_chars:
        body = body[:max_chars].rstrip() + "\n# ... truncated ..."
    header = f"{path.relative_to(_repo_root())}:{line_start}-{line_end}"
    return title, header, notes + ("\n" if notes else "") + body


def _reference_snippet_max_chars(skill: dict[str, Any], bucket: dict[str, Any]) -> int:
    for raw in (bucket.get("reference_snippet_max_chars"), skill.get("reference_snippet_max_chars")):
        try:
            value = int(raw)
        except Exception:
            continue
        if value > 0:
            return value
    return 5000


def _collect_reference_snippets(skill: dict[str, Any], bucket: dict[str, Any], max_items: int = 2) -> list[tuple[str, str, str]]:
    raw_items = []
    raw_items.extend(skill.get('reference_snippets') or [])
    raw_items.extend(bucket.get('reference_snippets') or [])
    out: list[tuple[str, str, str]] = []
    seen: set[tuple[str, int, int]] = set()
    max_chars = _reference_snippet_max_chars(skill, bucket)
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        key = (str(item.get('path') or ''), int(item.get('line_start') or 0), int(item.get('line_end') or 0))
        if key in seen:
            continue
        seen.add(key)
        loaded = _load_reference_snippet(item, max_chars=max_chars)
        if loaded is None:
            continue
        out.append(loaded)
        if len(out) >= max_items:
            break
    return out



def _extract_nchw_shape(input_shapes: list[Any]) -> tuple[int | None, int | None, int | None]:
    for shape in input_shapes or []:
        if not isinstance(shape, (list, tuple)) or len(shape) < 4:
            continue
        try:
            return int(shape[1]), int(shape[-2]), int(shape[-1])
        except Exception:
            continue
    return None, None, None


def _generic_shape_bucket(input_shapes: list[Any]) -> str:
    parts: list[str] = []
    for idx, shape in enumerate(input_shapes or []):
        if idx >= 2 or not isinstance(shape, (list, tuple)) or not shape:
            continue
        dim_text = "x".join(str(v) for v in shape[:6])
        if len(shape) > 6:
            dim_text += "xetc"
        parts.append(f"in{idx}_{dim_text}")
    return "__".join(parts) if parts else "unknown"


def _child_type_signature(module: nn.Module | None) -> str | None:
    if module is None:
        return None
    child_types = [_slugify(child.__class__.__name__, max_len=32) for child in module.children()]
    if not child_types:
        return None
    folded: list[str] = []
    prev: str | None = None
    count = 0
    for item in child_types:
        if item == prev:
            count += 1
            continue
        if prev is not None:
            folded.append(prev if count == 1 else f"{prev}x{count}")
        prev = item
        count = 1
    if prev is not None:
        folded.append(prev if count == 1 else f"{prev}x{count}")
    return "__".join(folded[:8])


def _leaf_signature(module: nn.Module | None, meta: dict[str, Any]) -> str:
    if module is None:
        dtypes = meta.get("input_dtypes") or []
        suffix = _slugify("__".join(str(x) for x in dtypes[:2]), max_len=48) if dtypes else "leaf"
        return f"{_generic_shape_bucket(meta.get('input_shapes') or [])}__{suffix}"

    parts: list[str] = []
    for name, param in module.named_parameters(recurse=False):
        shape = "x".join(str(int(v)) for v in param.shape)
        parts.append(f"{_slugify(name, 20)}_{shape}")
        if len(parts) >= 4:
            break
    for name, buf in module.named_buffers(recurse=False):
        if len(parts) >= 4:
            break
        shape = "x".join(str(int(v)) for v in buf.shape)
        parts.append(f"{_slugify(name, 20)}_{shape}")
    return "__".join(parts) if parts else "leaf"


def _generic_family_signature(module: nn.Module | None, meta: dict[str, Any]) -> str:
    return _child_type_signature(module) or _leaf_signature(module, meta)


def infer_family_metadata(
    module: nn.Module | None = None,
    metadata: dict[str, Any] | None = None,
    module_name: str | None = None,
) -> dict[str, Any]:
    """Infer family-scoped skill metadata for an extracted task."""
    meta = metadata or {}
    inferred_module_type = (
        meta.get("module_type")
        or meta.get("module_name")
        or module_name
        or (module.__class__.__name__ if module is not None else "")
        or "UnknownModule"
    )
    stage_role = _normalize_text(meta.get("stage_role") or "", max_len=24)
    stage_suffix = f"__{_slugify(stage_role, max_len=24)}" if stage_role else ""
    stage_fp_suffix = f"::{stage_role}" if stage_role else ""
    base = {
        "module_type": inferred_module_type,
        "skill_enabled": True,
        "skill_scope": "family_scoped",
    }
    if stage_role:
        base["stage_role"] = stage_role

    if inferred_module_type in _SE_MODULE_TYPES:
        channels, height, width = _extract_nchw_shape(meta.get("input_shapes") or [])
        if channels is None:
            shape_bucket = "unknown"
        elif width is None or width == height:
            shape_bucket = f"C{channels}_HW{height}"
        else:
            shape_bucket = f"C{channels}_H{height}_W{width}"
        return {
            **base,
            "family_id": _SE_FAMILY_ID + stage_suffix,
            "family_fingerprint": _SE_FAMILY_FINGERPRINT + stage_fp_suffix,
            "shape_bucket": shape_bucket,
        }

    structure_sig = _generic_family_signature(module, meta)
    family_fp = f"{inferred_module_type}:{structure_sig}{stage_fp_suffix}"
    family_id = _slugify(f"{inferred_module_type}__{structure_sig}{stage_suffix}", max_len=180)
    return {
        **base,
        "family_id": family_id,
        "family_fingerprint": family_fp,
        "shape_bucket": _generic_shape_bucket(meta.get("input_shapes") or []),
    }


def annotate_task_metadata(
    task_dir: str | Path,
    module: nn.Module | None = None,
    module_name: str | None = None,
    *,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Patch task metadata with family-scoped fields without clobbering stable family ids."""
    task_path = Path(task_dir)
    meta_path = task_path / "meta_data.json"
    if not meta_path.exists():
        return {}

    metadata = _load_json(meta_path)
    has_family = bool(metadata.get("family_id"))
    if has_family and module is None and module_name is None and not force_refresh:
        return metadata

    inferred = infer_family_metadata(module=module, metadata=metadata, module_name=module_name)
    if force_refresh or not has_family:
        metadata.update(inferred)
    else:
        for key, value in inferred.items():
            metadata.setdefault(key, value)
    _save_json(meta_path, metadata)
    return metadata


def _legacy_skill_path(family_id: str, backend: str) -> Path:
    return _skill_root() / backend / f"{family_id}.json"


def _skill_path(family_id: str, backend: str, hardware_slug: str | None = None) -> Path:
    if not hardware_slug:
        return _legacy_skill_path(family_id, backend)
    return _skill_root() / backend / f"{family_id}__hw_{hardware_slug}.json"


def _empty_bucket_record() -> dict[str, Any]:
    return {
        "preferred_patterns": [],
        "anti_patterns": [],
        "template_hints": [],
        "reference_snippets": [],
        "evidence": {
            "opt_runs": 0,
            "validated_runs": 0,
            "best_speedup": None,
        },
    }


def _empty_skill(meta: dict[str, Any], backend: str, hardware_slug: str, hardware_name: str) -> dict[str, Any]:
    return {
        "skill_id": f"{backend}__{meta['family_id']}__hw_{hardware_slug}",
        "family_id": meta["family_id"],
        "module_type": meta.get("module_type", ""),
        "backend": backend,
        "hardware_slug": hardware_slug,
        "hardware_name": hardware_name,
        "status": "draft",
        "allow_llm_updates": True,
        "global_rules": [],
        "template_hints": [],
        "reference_snippets": [],
        "bucket_rules": {},
        "evidence": {
            "opt_runs": 0,
            "validated_runs": 0,
            "best_speedup": None,
            "best_bucket": None,
            "last_task_dir": None,
            "last_updated": _now_iso(),
        },
    }


def ensure_skill_exists(
    task_dir: str | Path,
    backend: str,
) -> tuple[dict[str, Any] | None, dict[str, Any], Path | None]:
    """Ensure the family skill file exists for the given task."""
    meta = annotate_task_metadata(task_dir)
    if not meta.get("skill_enabled") or not meta.get("family_id"):
        return None, meta, None

    hardware_slug, hardware_name = _current_skill_hardware()
    skill_path = _skill_path(str(meta["family_id"]), backend, hardware_slug)
    if skill_path.exists():
        skill = _load_json(skill_path)
        if skill.get("hardware_slug") != hardware_slug or skill.get("hardware_name") != hardware_name:
            skill["hardware_slug"] = hardware_slug
            skill["hardware_name"] = hardware_name
            _save_json(skill_path, skill)
        return skill, meta, skill_path

    legacy_path = _legacy_skill_path(str(meta["family_id"]), backend)
    if legacy_path.exists():
        skill = _load_json(legacy_path)
        skill["hardware_slug"] = hardware_slug
        skill["hardware_name"] = hardware_name
        skill["skill_id"] = f"{backend}__{meta['family_id']}__hw_{hardware_slug}"
        _save_json(skill_path, skill)
        return skill, meta, skill_path

    skill = _empty_skill(meta, backend, hardware_slug=hardware_slug, hardware_name=hardware_name)
    _save_json(skill_path, skill)
    return skill, meta, skill_path


def render_skill_context(skill: dict[str, Any], meta: dict[str, Any]) -> str:
    """Render prompt context for a family-scoped skill."""
    if not skill or not meta.get("skill_enabled"):
        return ""

    bucket_name = str(meta.get("shape_bucket") or "unknown")
    bucket = (skill.get("bucket_rules") or {}).get(bucket_name) or {}
    global_rules = _dedupe_texts(skill.get("global_rules") or [], max_items=4)
    template_hints = _dedupe_texts(skill.get("template_hints") or [], max_items=3)
    preferred = _dedupe_texts(bucket.get("preferred_patterns") or [], max_items=4)
    anti = _dedupe_texts(bucket.get("anti_patterns") or [], max_items=4)
    bucket_templates = _dedupe_texts(bucket.get("template_hints") or [], max_items=3)
    reference_snippets = _collect_reference_snippets(skill, bucket, max_items=2)

    if not any((global_rules, template_hints, preferred, anti, bucket_templates, reference_snippets)):
        return ""

    lines = [
        "## Family-Scoped Skill Memory",
        "Apply these notes only to the exact operator family below; ignore them for any other kernel.",
        f"Family: {skill.get('family_id', '')}",
        f"Target hardware: {skill.get('hardware_name', skill.get('hardware_slug', 'unknown'))}",
        f"Current shape bucket: {bucket_name}",
    ]
    if skill.get("seed_origin") == "handwritten_reference" and not _skill_allows_llm_updates(skill):
        lines.append("Frozen handwritten reference policy:")
        lines.append("- Preserve the reference arithmetic and control flow exactly unless a change is strictly required for API compatibility.")
        lines.append("- Do not rewrite the referenced kernel into a different algorithmic path; port it faithfully first.")
        lines.append("- Any divergence from the frozen reference needs explicit evidence that numerics remain stable across representative layers.")
    if global_rules:
        lines.append("Global rules:")
        lines.extend(f"- {rule}" for rule in global_rules)
    if preferred:
        lines.append(f"Preferred patterns for {bucket_name}:")
        lines.extend(f"- {rule}" for rule in preferred)
    if anti:
        lines.append(f"Avoid for {bucket_name}:")
        lines.extend(f"- {rule}" for rule in anti)
    merged_templates = _dedupe_texts(template_hints + bucket_templates, max_items=5)
    if merged_templates:
        lines.append("Template hints:")
        lines.extend(f"- {rule}" for rule in merged_templates)
    if reference_snippets:
        lines.append("Reference implementation snippets (same family only; adapt, do not copy blindly):")
        for title, header, body in reference_snippets:
            lines.append(f"### {title}")
            lines.append(f"Source: {header}")
            lines.append("```python")
            lines.append(body)
            lines.append("```")
    return "\n".join(lines)


def get_skill_prompt_context(task_dir: str | Path, backend: str) -> str:
    """Load and render family-scoped skill context for the current task."""
    skill, meta, _ = ensure_skill_exists(task_dir, backend)
    if skill is None:
        return ""
    return render_skill_context(skill, meta)



def _skill_allows_llm_updates(skill: dict[str, Any]) -> bool:
    return bool(skill.get("allow_llm_updates", True))


def _extract_json_payload(raw: str) -> dict[str, Any] | None:
    candidates = [raw.strip()]
    fence_blocks = []
    start = 0
    while True:
        begin = raw.find("```", start)
        if begin < 0:
            break
        end = raw.find("```", begin + 3)
        if end < 0:
            break
        block = raw[begin + 3:end].strip()
        if block.lower().startswith("json"):
            block = block[4:].strip()
        if block:
            fence_blocks.append(block)
        start = end + 3
    candidates.extend(fence_blocks)
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _generate_skill_delta(
    llm: Any,
    skill: dict[str, Any],
    meta: dict[str, Any],
    result: dict[str, Any],
    reflection_evidence: dict[str, Any],
) -> dict[str, Any]:
    if llm is None:
        return {}

    payload = {
        "purpose": "Update a family-scoped optimization skill for one operator family only.",
        "family_id": meta.get("family_id"),
        "module_type": meta.get("module_type"),
        "shape_bucket": meta.get("shape_bucket"),
        "current_skill": skill,
        "run_result": {
            "success": result.get("success"),
            "speedup": result.get("speedup"),
            "kernel_time_ms": result.get("kernel_time_ms"),
            "baseline_time_ms": result.get("baseline_time_ms"),
            "inductor_speedup": result.get("inductor_speedup"),
        },
        "reflection_evidence": reflection_evidence,
    }
    prompt = (
        "You maintain a family-scoped kernel optimization skill.\n"
        "Strict rules:\n"
        "1. Only infer rules that apply to the exact family in the payload.\n"
        "2. If evidence is weak, keep arrays empty.\n"
        "3. Prefer concise transform constraints and anti-patterns over generic advice.\n"
        "4. Do not mention other operator families.\n"
        "5. Output JSON only with this schema:\n"
        "{\n"
        '  "summary_delta": "short summary",\n'
        '  "add_global_rules": ["..."],\n'
        '  "add_template_hints": ["..."],\n'
        '  "add_bucket_rules": {\n'
        '    "<shape_bucket>": {\n'
        '      "preferred_patterns": ["..."],\n'
        '      "anti_patterns": ["..."],\n'
        '      "template_hints": ["..."]\n'
        "    }\n"
        "  }\n"
        "}\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )
    response = llm.invoke(prompt)
    raw = getattr(response, "content", response)
    parsed = _extract_json_payload(str(raw))
    return parsed if isinstance(parsed, dict) else {}


def _merge_skill_delta(
    skill: dict[str, Any],
    delta: dict[str, Any],
    bucket_name: str,
) -> tuple[dict[str, Any], str]:
    summary_delta = _normalize_text(delta.get("summary_delta") or "", max_len=240)
    skill["global_rules"] = _dedupe_texts(
        list(skill.get("global_rules") or []) + list(delta.get("add_global_rules") or []),
        max_items=12,
    )
    skill["template_hints"] = _dedupe_texts(
        list(skill.get("template_hints") or []) + list(delta.get("add_template_hints") or []),
        max_items=12,
    )

    bucket_rules = skill.setdefault("bucket_rules", {})
    for target_bucket, bucket_delta in (delta.get("add_bucket_rules") or {}).items():
        if not isinstance(bucket_delta, dict):
            continue
        bucket = bucket_rules.setdefault(target_bucket, _empty_bucket_record())
        bucket["preferred_patterns"] = _dedupe_texts(
            list(bucket.get("preferred_patterns") or []) + list(bucket_delta.get("preferred_patterns") or []),
            max_items=12,
        )
        bucket["anti_patterns"] = _dedupe_texts(
            list(bucket.get("anti_patterns") or []) + list(bucket_delta.get("anti_patterns") or []),
            max_items=12,
        )
        bucket["template_hints"] = _dedupe_texts(
            list(bucket.get("template_hints") or []) + list(bucket_delta.get("template_hints") or []),
            max_items=12,
        )

    bucket_rules.setdefault(bucket_name, _empty_bucket_record())
    return skill, summary_delta


def update_skill_from_run(
    task_dir: str | Path,
    backend: str,
    result: dict[str, Any],
    reflection_evidence: dict[str, Any],
    llm: Any | None = None,
) -> dict[str, Any] | None:
    """Persist same-family reflection into the task's skill file."""
    skill, meta, skill_path = ensure_skill_exists(task_dir, backend)
    if skill is None or skill_path is None:
        return None

    allow_llm_updates = _skill_allows_llm_updates(skill)
    if not allow_llm_updates:
        return {
            "skill_path": str(skill_path),
            "family_id": skill.get("family_id"),
            "shape_bucket": str(meta.get("shape_bucket") or "unknown"),
            "status": skill.get("status"),
            "validated": bool(reflection_evidence.get("best_candidate", {}).get("validated")),
            "summary_delta": "seed_locked: no file mutation",
        }

    bucket_name = str(meta.get("shape_bucket") or "unknown")
    skill.setdefault("bucket_rules", {})
    bucket = skill["bucket_rules"].setdefault(bucket_name, _empty_bucket_record())

    validated = bool(reflection_evidence.get("best_candidate", {}).get("validated"))
    speedup = _as_float(result.get("speedup"))

    skill_evidence = skill.setdefault("evidence", {})
    skill_evidence["opt_runs"] = int(skill_evidence.get("opt_runs") or 0) + 1
    skill_evidence["last_task_dir"] = str(task_dir)
    skill_evidence["last_updated"] = _now_iso()
    if validated:
        skill_evidence["validated_runs"] = int(skill_evidence.get("validated_runs") or 0) + 1
        if skill.get("status") == "draft":
            skill["status"] = "validated"
    if speedup is not None:
        best_speedup = _as_float(skill_evidence.get("best_speedup"))
        if best_speedup is None or speedup > best_speedup:
            skill_evidence["best_speedup"] = speedup
            skill_evidence["best_bucket"] = bucket_name

    bucket_evidence = bucket.setdefault("evidence", {})
    bucket_evidence["opt_runs"] = int(bucket_evidence.get("opt_runs") or 0) + 1
    if validated:
        bucket_evidence["validated_runs"] = int(bucket_evidence.get("validated_runs") or 0) + 1
    if speedup is not None:
        bucket_best = _as_float(bucket_evidence.get("best_speedup"))
        if bucket_best is None or speedup > bucket_best:
            bucket_evidence["best_speedup"] = speedup

    delta = (
        _generate_skill_delta(llm, skill, meta, result, reflection_evidence)
        if llm is not None and allow_llm_updates
        else {}
    )
    skill, summary_delta = _merge_skill_delta(skill, delta, bucket_name=bucket_name)

    _save_json(skill_path, skill)
    return {
        "skill_path": str(skill_path),
        "family_id": skill.get("family_id"),
        "shape_bucket": bucket_name,
        "status": skill.get("status"),
        "validated": validated,
        "summary_delta": summary_delta,
    }
