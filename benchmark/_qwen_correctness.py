#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm4llm.patcher import ModelPatcher
from llm4llm.lm_prompts import load_canonical_prompt_text, make_truncated_inputs
from llm4llm.lm_registry import CORRECTNESS_DECODE, CORRECTNESS_PREFILL
METHOD_SPECS: dict[str, tuple[bool, str]] = {
    'baseline_eager': (False, 'eager'),
    'sdpa_eager': (False, 'sdpa'),
    'flash_attn2_eager': (False, 'flash_attention_2'),
    'patched_eager': (True, 'eager'),
}
METHOD_ORDER = list(METHOD_SPECS.keys())
PRINT_ORDER = list(METHOD_ORDER)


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


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is required')
    return torch.device('cuda:0')


def _torch_dtype(name: str):
    if name == 'auto':
        return 'auto'
    if name == 'float32':
        return torch.float32
    if name == 'bfloat16':
        return torch.bfloat16
    raise ValueError(f'unsupported dtype: {name}')


def _load_tokenizer(model_path: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _prepare_inputs(tokenizer: AutoTokenizer, prefill_len: int, text: str, device: torch.device) -> dict[str, torch.Tensor]:
    del text
    return make_truncated_inputs(tokenizer, prefill_len, device=device)


def _load_model(model_path: str, dtype_name: str, device: torch.device, attn_impl: str = 'eager'):
    requested_dtype = _torch_dtype(dtype_name)
    kwargs: dict[str, Any] = {
        'dtype': requested_dtype,
        'local_files_only': True,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, attn_implementation=attn_impl, **kwargs)
    except TypeError:
        kwargs.pop('dtype', None)
        kwargs['torch_dtype'] = requested_dtype
        try:
            model = AutoModelForCausalLM.from_pretrained(model_path, attn_implementation=attn_impl, **kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    return model.eval().to(device)


@torch.inference_mode()
def _prefill_logits(model, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    return model(**inputs, use_cache=True).logits.detach().float().cpu()


@torch.inference_mode()
def _generate(model, inputs: dict[str, torch.Tensor], max_new_tokens: int, pad_token_id: int | None) -> torch.Tensor:
    return model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        do_sample=False,
        pad_token_id=pad_token_id,
    ).detach().cpu()


@torch.inference_mode()
def _bench_generate(model, inputs: dict[str, torch.Tensor], max_new_tokens: int, pad_token_id: int | None, warmup: int, runs: int) -> float:
    model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True, do_sample=False, pad_token_id=pad_token_id)
    torch.cuda.synchronize()
    for _ in range(warmup):
        model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True, do_sample=False, pad_token_id=pad_token_id)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True, do_sample=False, pad_token_id=pad_token_id)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / runs


def _tail_text(tokenizer: AutoTokenizer, ids: torch.Tensor, max_chars: int = 80) -> str:
    text = tokenizer.decode(ids[0], skip_special_tokens=True)
    return text[-max_chars:]


def _run_method(name: str, *, workspace: Path, model_path: str, dtype_name: str, device: torch.device, inputs: dict[str, torch.Tensor], tokenizer: AutoTokenizer, max_new_tokens: int, warmup: int, runs: int, patch: bool, attn_impl: str) -> dict[str, Any]:
    result: dict[str, Any] = {'name': name, 'patch': patch, 'attn_impl': attn_impl}
    model = None
    try:
        model = _load_model(model_path, dtype_name, device, attn_impl=attn_impl)
        if patch:
            patcher = ModelPatcher(workspace, retain_originals=False)
            result['patch_counts'] = patcher.patch(model, min_context_speedup=1.0)
        logits = _prefill_logits(model, inputs)
        ids = _generate(model, inputs, max_new_tokens, tokenizer.pad_token_id)
        ms = _bench_generate(model, inputs, max_new_tokens, tokenizer.pad_token_id, warmup, runs)
        result.update({
            'ok': True,
            'prefill_logits': logits,
            'generated_ids': ids,
            'ms': float(ms),
            'text_tail': _tail_text(tokenizer, ids),
        })
        return result
    except Exception as e:
        result.update({'ok': False, 'error': f'{type(e).__name__}: {e}'})
        return result
    finally:
        _cleanup(model)


def build_parser(*, description: str, workspace_default: str, model_path_default: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--workspace', type=str, default=workspace_default)
    parser.add_argument('--model-path', type=str, default=model_path_default)
    parser.add_argument('--prefill-len', type=int, default=CORRECTNESS_PREFILL)
    parser.add_argument('--text', type=str, default=load_canonical_prompt_text())
    parser.add_argument('--max-new-tokens', type=int, default=CORRECTNESS_DECODE)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--dtype', choices=['auto', 'float32', 'bfloat16'], default='auto')
    parser.add_argument('--output', type=str)
    return parser


def run(args: argparse.Namespace) -> Path:
    workspace = Path(args.workspace).resolve()
    out_path = Path(args.output).resolve() if args.output else (workspace / 'benchmark' / 'qwen3_patch_correctness.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = _device()
    tokenizer = _load_tokenizer(args.model_path)
    inputs = _prepare_inputs(tokenizer, args.prefill_len, args.text, device)

    raw_results: dict[str, dict[str, Any]] = {}
    for name in METHOD_ORDER:
        patch, attn_impl = METHOD_SPECS[name]
        raw_results[name] = _run_method(
            name,
            workspace=workspace,
            model_path=args.model_path,
            dtype_name=args.dtype,
            device=device,
            inputs=inputs,
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            warmup=args.warmup,
            runs=args.runs,
            patch=patch,
            attn_impl=attn_impl,
        )

    baseline = raw_results['baseline_eager']
    if not baseline.get('ok'):
        result = {
            'workspace': str(workspace),
            'model_path': args.model_path,
            'dtype': args.dtype,
            'prefill_len': args.prefill_len,
            'max_new_tokens': args.max_new_tokens,
            'baseline_error': baseline.get('error'),
            'methods': {k: {kk: vv for kk, vv in v.items() if kk not in {'prefill_logits', 'generated_ids'}} for k, v in raw_results.items()},
        }
        out_path.write_text(json.dumps(result, indent=2))
        print(f'output={out_path}')
        print(f'baseline_error={baseline.get("error")}')
        return out_path

    baseline_logits = baseline['prefill_logits']
    baseline_ids = baseline['generated_ids']
    prompt_tokens = int(inputs['input_ids'].shape[1])
    baseline_new = baseline_ids[:, prompt_tokens:]

    methods_summary: dict[str, Any] = {}
    for name, method in raw_results.items():
        item = {k: v for k, v in method.items() if k not in {'prefill_logits', 'generated_ids'}}
        if method.get('ok'):
            logits = method['prefill_logits']
            ids = method['generated_ids']
            diff = (logits - baseline_logits).abs()
            new_tokens = ids[:, prompt_tokens:]
            item.update({
                'prompt_tokens': prompt_tokens,
                'prefill_logits_max_abs_diff_vs_baseline_eager': float(diff.max().item()),
                'prefill_logits_mean_abs_diff_vs_baseline_eager': float(diff.mean().item()),
                'generate_equal_full_ids_vs_baseline_eager': bool(torch.equal(ids, baseline_ids)),
                'generate_equal_new_tokens_vs_baseline_eager': bool(torch.equal(new_tokens, baseline_new)),
                'new_tokens': new_tokens.tolist(),
            })
        methods_summary[name] = item

    result = {
        'python': sys.executable,
        'workspace': str(workspace),
        'model_path': args.model_path,
        'dtype': args.dtype,
        'prefill_len': args.prefill_len,
        'max_new_tokens': args.max_new_tokens,
        'warmup': args.warmup,
        'runs': args.runs,
        'methods': methods_summary,
    }
    out_path.write_text(json.dumps(result, indent=2))

    print(f'output={out_path}')
    for name in PRINT_ORDER:
        item = methods_summary.get(name, {})
        print(f'{name}.ok={item.get("ok")}')
        if item.get('ok'):
            print(f'{name}.generate_equal_full_ids_vs_baseline_eager={item.get("generate_equal_full_ids_vs_baseline_eager")}')
            print(f'{name}.ms={item.get("ms"):.3f}')
        else:
            print(f'{name}.error={item.get("error")}')

    return out_path
