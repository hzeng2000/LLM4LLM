
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm4llm.lm_prompts import load_canonical_prompt_text, make_truncated_inputs
from llm4llm.lm_registry import CORRECTNESS_DECODE, CORRECTNESS_PREFILL, get_model_path
from llm4llm.patcher import ModelPatcher

MODEL_PATH = get_model_path("mamba2-2.7b-hf")
DEFAULT_PROMPT = load_canonical_prompt_text()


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


def _dtype_from_name(name: str) -> torch.dtype:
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


def _prepare_inputs(tokenizer: AutoTokenizer, prefill_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    return make_truncated_inputs(tokenizer, prefill_len, add_special_tokens=True, device=device)


def _load_model(model_path: str, dtype: torch.dtype, device: torch.device):
    return AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, local_files_only=True).eval().to(device)


@torch.inference_mode()
def _prefill_logits(model, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    return model(**inputs, use_cache=True).logits.detach().float().cpu()


@torch.inference_mode()
def _generate(model, inputs: dict[str, torch.Tensor], max_new_tokens: int) -> torch.Tensor:
    return model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True, do_sample=False).detach().cpu()


@torch.inference_mode()
def _bench_generate(model, inputs: dict[str, torch.Tensor], max_new_tokens: int, warmup: int, runs: int) -> float:
    for _ in range(warmup):
        model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True, do_sample=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True, do_sample=False)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / runs


def _tail_text(tokenizer: AutoTokenizer, ids: torch.Tensor, max_chars: int = 80) -> str:
    text = tokenizer.decode(ids[0], skip_special_tokens=True)
    return text[-max_chars:]


def main() -> None:
    parser = argparse.ArgumentParser(description='Canonical Mamba2-2.7B patch correctness check')
    parser.add_argument('--workspace', type=str, default='workspace/mamba2-2.7b-hf')
    parser.add_argument('--model-path', type=str, default=MODEL_PATH)
    parser.add_argument('--prompt', type=str, default=DEFAULT_PROMPT)
    parser.add_argument('--prefill-len', type=int, default=CORRECTNESS_PREFILL)
    parser.add_argument('--max-new-tokens', type=int, default=CORRECTNESS_DECODE)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--dtype', choices=['float32', 'bfloat16'], default='float32')
    parser.add_argument(
        '--patch-correctness-rel-err-threshold',
        type=float,
        default=0.05,
        help='Maximum per-layer relative error allowed when accepting a patched kernel.',
    )
    parser.add_argument('--output', type=str)
    args = parser.parse_args()

    workspace = Path(args.workspace).resolve()
    out_path = Path(args.output).resolve() if args.output else (workspace / 'benchmark' / 'mamba2_patch_correctness.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = _device()
    dtype = _dtype_from_name(args.dtype)
    tokenizer = _load_tokenizer(args.model_path)
    inputs = _prepare_inputs(tokenizer, args.prefill_len, device)
    prompt_tokens = int(inputs['input_ids'].shape[1])

    eager_model = _load_model(args.model_path, dtype, device)
    eager_logits = _prefill_logits(eager_model, inputs)
    eager_ids = _generate(eager_model, inputs, args.max_new_tokens)
    eager_ms = _bench_generate(eager_model, inputs, args.max_new_tokens, args.warmup, args.runs)
    _cleanup(eager_model)

    patched_model = _load_model(args.model_path, dtype, device)
    patcher = ModelPatcher(workspace)
    patch_counts = patcher.patch(
        patched_model,
        min_context_speedup=1.0,
        correctness_rel_err_threshold=args.patch_correctness_rel_err_threshold,
    )
    patched_logits = _prefill_logits(patched_model, inputs)
    patched_ids = _generate(patched_model, inputs, args.max_new_tokens)
    patched_ms = _bench_generate(patched_model, inputs, args.max_new_tokens, args.warmup, args.runs)
    _cleanup(patched_model)

    diff = (patched_logits - eager_logits).abs()
    eager_new = eager_ids[:, prompt_tokens:]
    patched_new = patched_ids[:, prompt_tokens:]

    result = {
        'python': sys.executable,
        'workspace': str(workspace),
        'model_path': args.model_path,
        'dtype': args.dtype,
        'prompt': args.prompt,
        'prompt_tokens': prompt_tokens,
        'max_new_tokens': args.max_new_tokens,
        'warmup': args.warmup,
        'runs': args.runs,
        'patch_counts': patch_counts,
        'prefill_logits_max_abs_diff': float(diff.max().item()),
        'prefill_logits_mean_abs_diff': float(diff.mean().item()),
        'generate_equal_full_ids': bool(torch.equal(eager_ids, patched_ids)),
        'generate_equal_new_tokens': bool(torch.equal(eager_new, patched_new)),
        'eager_new_tokens': eager_new.tolist(),
        'patched_new_tokens': patched_new.tolist(),
        'eager_text_tail': _tail_text(tokenizer, eager_ids),
        'patched_text_tail': _tail_text(tokenizer, patched_ids),
        'eager_ms': float(eager_ms),
        'patched_ms': float(patched_ms),
        'speedup': float(eager_ms / patched_ms) if patched_ms > 0 else None,
    }
    out_path.write_text(json.dumps(result, indent=2))

    print(f'output={out_path}')
    print(f'prompt_tokens={result["prompt_tokens"]}')
    print(f'prefill_logits_max_abs_diff={result["prefill_logits_max_abs_diff"]:.8f}')
    print(f'generate_equal_full_ids={result["generate_equal_full_ids"]}')
    print(f'generate_equal_new_tokens={result["generate_equal_new_tokens"]}')
    print(f'eager_ms={result["eager_ms"]:.3f}')
    print(f'patched_ms={result["patched_ms"]:.3f}')
    print(f'speedup={result["speedup"]:.3f}x')


if __name__ == '__main__':
    main()
