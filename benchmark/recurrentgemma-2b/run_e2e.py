#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm4llm.lm_prompts import load_canonical_prompt_text, make_truncated_inputs
from llm4llm.lm_registry import COMMON_DECODES, STATE_PREFILLS, get_model_path

MODEL_KEY = "recurrentgemma-2b"
MODEL_PATH = get_model_path(MODEL_KEY)
DEFAULT_TEXT = load_canonical_prompt_text()
FULL_MODES = [
    "eager",
]
EXTRA_BASELINE_MODES: list[str] = []
BASE_VARIANTS = ["baseline", "patched"]

LEGACY_OUTPUT_FILES = (
    "recurrentgemma_e2e_results.json",
    "recurrentgemma_e2e_full_table.md",
    "recurrentgemma_e2e_full_table.csv",
    "recurrentgemma_method_summary.md",
    "recurrentgemma_method_summary.csv",
    "recurrentgemma_e2e_modes.json",
    "recurrentgemma_e2e_modes_table.md",
    "recurrentgemma_e2e_modes_table.csv",
    "recurrentgemma_four_method_summary.md",
    "recurrentgemma_four_method_summary.csv",
)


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


def _make_inputs(tokenizer: AutoTokenizer, text: str, prefill_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    _ = text
    return make_truncated_inputs(tokenizer, prefill_len, add_special_tokens=True, device=device)


def _bench_generate(model: nn.Module, inputs: dict[str, torch.Tensor], decode_steps: int, warmup: int, runs: int) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            model.generate(**inputs, max_new_tokens=decode_steps, use_cache=True, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model.generate(**inputs, max_new_tokens=decode_steps, use_cache=True, do_sample=False)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / runs


def _torch_dtype(name: str):
    if name == 'auto':
        return 'auto'
    if name == 'float32':
        return torch.float32
    if name == 'bfloat16':
        return torch.bfloat16
    raise ValueError(f'unsupported dtype: {name}')


def _prepare_model(variant: str, workspace: Path, model_path: str, dtype_name: str, device: torch.device) -> tuple[nn.Module, dict[str, int] | None]:
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=_torch_dtype(dtype_name),
        local_files_only=True,
    ).eval().to(device)
    patch_counts = None
    if variant == 'patched':
        from llm4llm.patcher import ModelPatcher

        patcher = ModelPatcher(workspace, retain_originals=False)
        patch_counts = patcher.patch(model, min_context_speedup=1.0)
    return model, patch_counts


def _run_worker(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required')

    workspace = Path(args.workspace).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model, patch_counts = _prepare_model(args.variant, workspace, args.model_path, args.dtype, device)
    prepared_model = model

    rows: list[dict[str, object]] = []
    print(f'variant={args.variant} mode={args.mode} dtype={args.dtype}')
    if patch_counts is not None:
        print(f'patch_counts={patch_counts}')
    print(f"{'prefill':>8} {'decode':>8} {'latency_ms':>12}")
    print('-' * 34)

    try:
        for prefill_len in args.prefill_lens:
            inputs = _make_inputs(tokenizer, args.text, prefill_len, device)
            for decode_steps in args.decode_steps:
                try:
                    ms = _bench_generate(prepared_model, inputs, decode_steps, args.warmup, args.runs)
                    rows.append({
                        'prefill_len': prefill_len,
                        'decode_steps': decode_steps,
                        'latency_ms': ms,
                    })
                    print(f'{prefill_len:>8} {decode_steps:>8} {ms:>12.3f}')
                except Exception as e:
                    rows.append({
                        'prefill_len': prefill_len,
                        'decode_steps': decode_steps,
                        'error': str(e),
                    })
                    print(f'{prefill_len:>8} {decode_steps:>8} {"ERR":>12}  {e}')
    finally:
        result = {
            'python': sys.executable,
            'variant': args.variant,
            'mode': args.mode,
            'workspace': str(workspace),
            'model_path': args.model_path,
            'dtype': args.dtype,
            'warmup': args.warmup,
            'runs': args.runs,
            'patch_counts': patch_counts,
            'rows': rows,
            'cuda_device': torch.cuda.get_device_name(0),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        }
        output_path.write_text(json.dumps(result, indent=2))
        print(f'saved={output_path}')
        _cleanup(prepared_model, model)


def _label(variant: str, mode: str) -> str:
    return f'{variant}/{mode}'


def _sanitize(name: str) -> str:
    return name.replace('/', '__')


def _run_subprocess(script_path: Path, python_exec: str, variant: str, mode: str, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    out_path = out_dir / f'{_sanitize(_label(variant, mode))}.json'
    cmd = [
        python_exec,
        str(script_path),
        '--worker',
        '--variant', variant,
        '--mode', mode,
        '--workspace', args.workspace,
        '--model-path', args.model_path,
        '--warmup', str(args.warmup),
        '--runs', str(args.runs),
        '--dtype', args.dtype,
        '--output', str(out_path),
        '--prefill-lens', *[str(x) for x in args.prefill_lens],
        '--decode-steps', *[str(x) for x in args.decode_steps],
        '--text', args.text,
    ]
    env = os.environ.copy()
    env.setdefault('HF_HUB_OFFLINE', '1')
    env.setdefault('TRANSFORMERS_OFFLINE', '1')
    preview = cmd.copy()
    for i, arg in enumerate(preview):
        if arg == '--text' and i + 1 < len(preview):
            preview[i + 1] = '<omitted>'
            break
    print('running:', ' '.join(preview))
    subprocess.run(cmd, check=True, env=env)
    return json.loads(out_path.read_text())


def _lookup_row(result: dict[str, Any] | None, prefill: int, decode: int) -> dict[str, Any] | None:
    if result is None:
        return None
    for row in result.get('rows', []):
        if int(row.get('prefill_len', -1)) == prefill and int(row.get('decode_steps', -1)) == decode:
            return row
    return None


def _best_extra_baseline(results: dict[str, dict[str, Any]], prefill: int, decode: int, active_modes: list[str]) -> tuple[str | None, float | None]:
    best_label = None
    best_ms = None
    for mode in EXTRA_BASELINE_MODES:
        if mode not in active_modes:
            continue
        result = results.get(_label('baseline', mode))
        if result is None:
            continue
        row = _lookup_row(result, prefill, decode)
        if row is None or row.get('latency_ms') is None:
            continue
        ms = float(row['latency_ms'])
        if best_ms is None or ms < best_ms:
            best_ms = ms
            best_label = _label('baseline', mode)
    return best_label, best_ms


def _format_cell(row: dict[str, Any] | None) -> str:
    if row is None:
        return 'ERR'
    ms = row.get('latency_ms')
    if ms is not None:
        return f'{float(ms):.3f}'
    return 'ERR'


def _speedup_string(base: float | None, candidate: float | None) -> str:
    if base is None or candidate is None or candidate <= 0:
        return 'ERR'
    return f'{base / candidate:.3f}x'





def _collect_failures(results: dict[str, dict[str, Any]]) -> list[tuple[str, int, int, str]]:
    failures = []
    for label, result in results.items():
        err_rows = [r for r in result.get('rows', []) if 'error' in r]
        if not err_rows:
            continue
        first = err_rows[0]
        failures.append((label, len(err_rows), len(result.get('rows', [])), str(first['error'])))
    return failures


def _remove_legacy_outputs(out_dir: Path) -> None:
    for name in LEGACY_OUTPUT_FILES:
        path = out_dir / name
        if path.exists():
            path.unlink()


def _load_worker_results(worker_dir: Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    if not worker_dir.exists():
        return results
    for path in sorted(worker_dir.glob('*.json')):
        payload = json.loads(path.read_text())
        label = f"{payload['variant']}/{payload['mode']}"
        results[label] = payload
    return results


def _load_worker_results_or_fail(worker_dir: Path) -> dict[str, dict[str, Any]]:
    results = _load_worker_results(worker_dir)
    if not results:
        raise SystemExit(f'no worker JSON files found in {worker_dir}')
    return results


def _write_outputs(workspace: Path, results: dict[str, dict[str, Any]], args: argparse.Namespace) -> None:
    out_dir = workspace / 'benchmark' / 'full_patch'
    out_dir.mkdir(parents=True, exist_ok=True)
    _remove_legacy_outputs(out_dir)
    report_path = out_dir / 'recurrentgemma_e2e_report.md'
    results_csv_path = out_dir / 'recurrentgemma_e2e_results.csv'

    csv_lines = ['prefill_len,decode_steps,variant,mode,latency_ms,error']
    md_lines = [
        '# RecurrentGemma-2B benchmark report',
        '',
        'Source: `worker_runs_recurrentgemma/`',
        '',
        '## Full latency table (ms)',
        '',
    ]
    for prefill in args.prefill_lens:
        md_lines.append(f'### Prefill={prefill}')
        md_lines.append('')
        header = '| Decode | baseline/eager | patched/eager |'
        sep = '| --- | ---: | ---: |'
        md_lines.extend([header, sep])
        for decode in args.decode_steps:
            row_cells = [str(decode)]
            for variant in BASE_VARIANTS:
                row = _lookup_row(results.get(_label(variant, 'eager')), prefill, decode)
                row_cells.append(_format_cell(row))
                err = '' if row is None else str(row.get('error', ''))
                latency = '' if row is None or row.get('latency_ms') is None else float(row['latency_ms'])
                csv_lines.append(f'{prefill},{decode},{variant},eager,{latency},{json.dumps(err)}')
            md_lines.append('| ' + ' | '.join(row_cells) + ' |')
        md_lines.append('')

    failures = _collect_failures(results)
    if failures:
        md_lines.extend(['## Failures', ''])
        for label, failed, total, msg in failures:
            md_lines.append(f'- `{label}` failed on `{failed}/{total}` points. First error: `{msg}`')
        md_lines.append('')

    summary_lines = [
        '# RecurrentGemma-2B method summary',
        '',
        '| Prefill | Decode | Eager | Ours | Best method | Best latency |',
        '| --- | ---: | ---: | ---: | --- | ---: |',
    ]
    speedup_lines = [
        '# RecurrentGemma-2B speedup vs Eager',
        '',
        '| Prefill | Decode | Ours |',
        '| --- | ---: | ---: |',
    ]

    for prefill in args.prefill_lens:
        for decode in args.decode_steps:
            eager_row = _lookup_row(results.get(_label('baseline', 'eager')), prefill, decode)
            eager_ms = None if eager_row is None or eager_row.get('latency_ms') is None else float(eager_row['latency_ms'])
            patched_row = _lookup_row(results.get(_label('patched', 'eager')), prefill, decode)
            patched_ms = None if patched_row is None or patched_row.get('latency_ms') is None else float(patched_row['latency_ms'])

            candidates = []
            if eager_ms is not None:
                candidates.append(('Eager', eager_ms))
            if patched_ms is not None:
                candidates.append(('Ours', patched_ms))
            best_method, best_latency = min(candidates, key=lambda x: x[1]) if candidates else ('ERR', float('nan'))

            summary_lines.append(
                f'| {prefill} | {decode} | '
                f'{"ERR" if eager_ms is None else f"{eager_ms:.3f}"} | '
                f'{"ERR" if patched_ms is None else f"{patched_ms:.3f}"} | '
                f'{best_method} | '
                f'{best_latency:.3f} |'
            )
            speedup_lines.append(
                f'| {prefill} | {decode} | '
                f'{_speedup_string(eager_ms, patched_ms)} |'
            )

    full_md_text = '\n'.join(md_lines + [''] + summary_lines + [''] + ['## Speedup vs Eager', ''] + speedup_lines[2:] + ['']) + '\n'
    full_csv_text = '\n'.join(csv_lines) + '\n'

    report_path.write_text(full_md_text)
    results_csv_path.write_text(full_csv_text)




def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Canonical RecurrentGemma-2B E2E benchmark')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--rebuild-from-workers', action='store_true', help='regenerate canonical outputs from worker_runs_recurrentgemma without rerunning benchmark workers')
    parser.add_argument('--workspace', type=str, default='workspace/recurrentgemma-2b')
    parser.add_argument('--model-path', type=str, default=MODEL_PATH)
    parser.add_argument('--prefill-lens', type=int, nargs='+', default=list(STATE_PREFILLS))
    parser.add_argument('--decode-steps', type=int, nargs='+', default=list(COMMON_DECODES))
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--dtype', type=str, default='float32', choices=['auto', 'float32', 'bfloat16'])
    parser.add_argument('--text', type=str, default=DEFAULT_TEXT)
    parser.add_argument('--variant', type=str, choices=BASE_VARIANTS)
    parser.add_argument('--mode', type=str, choices=FULL_MODES)
    parser.add_argument('--output', type=str)
    parser.add_argument('--variants', nargs='+', default=BASE_VARIANTS, choices=BASE_VARIANTS)
    parser.add_argument('--modes', nargs='+', default=FULL_MODES, choices=FULL_MODES)
    return parser



def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.worker:
        if not args.variant or not args.mode or not args.output:
            raise SystemExit('--worker requires --variant, --mode, and --output')
        _run_worker(args)
        return

    workspace = Path(args.workspace).resolve()
    if args.rebuild_from_workers:
        worker_dir = workspace / 'benchmark' / 'full_patch' / 'worker_runs_recurrentgemma'
        results = _load_worker_results_or_fail(worker_dir)
    else:
        worker_dir = workspace / 'benchmark' / 'full_patch' / 'worker_runs_recurrentgemma'
        worker_dir.mkdir(parents=True, exist_ok=True)
        script_path = Path(__file__).resolve()
        python_exec = sys.executable

        results: dict[str, dict[str, Any]] = {}
        for variant in args.variants:
            for mode in args.modes:
                label = _label(variant, mode)
                results[label] = _run_subprocess(script_path, python_exec, variant, mode, args, worker_dir)

    _write_outputs(workspace, results, args)
    print(f'saved canonical outputs to {workspace / "benchmark" / "full_patch"}')
if __name__ == '__main__':
    main()
