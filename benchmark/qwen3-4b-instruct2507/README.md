# Qwen3-4B-Instruct2507 E2E Benchmark

This directory contains two end-to-end benchmark entrypoints for the
`Qwen3-4B-Instruct-2507` case.

- `run_e2e.py`: canonical full-model benchmark for the current Qwen workspace
- `run_e2e_attention_only.py`: scope-matched attention-only benchmark for
  comparing our patched attention kernels against expert handwritten attention
  backends

Both scripts use local model weights and a prepared workspace.

## 1. Full-model benchmark

`run_e2e.py` measures whole-model generation latency with the current workspace
patches applied to the full model.

### Methods

- `Eager`: raw eager `model.generate(...)`
- `SDPA`: Hugging Face attention fast-path with `attn_implementation="sdpa"`
- `FlashAttn2`: Hugging Face attention fast-path with
  `attn_implementation="flash_attention_2"`
- `Ours`: eager model patched from the current workspace

Current variant matrix:

- `baseline/eager`
- `sdpa/eager`
- `flash_attn_2/eager`
- `patched/eager`

### Typical usage

```bash
.venv/bin/python benchmark/qwen3-4b-instruct2507/run_e2e.py \
  --workspace workspace/Qwen3-4B-Instruct-2507 \
  --prefill-lens 128 256 512 1024 2048 4096 \
  --decode-steps 1 4 8 16 32 \
  --warmup 4 \
  --runs 10
```

### Outputs

All outputs are written under `<workspace>/benchmark/full_patch/`:

- `qwen3_e2e_report.md`
- `qwen3_e2e_results.csv`
- `worker_runs_qwen3/*.json`

## 2. Attention-only benchmark

`run_e2e_attention_only.py` is a scope-controlled benchmark for fair
comparison against expert handwritten attention libraries. It keeps the rest of
the model eager and only patches `Qwen3Attention` modules.

### Methods

- `Eager`: raw eager `model.generate(...)`
- `SDPA`: Hugging Face attention fast-path with `attn_implementation="sdpa"`
- `FlashAttn2`: Hugging Face attention fast-path with
  `attn_implementation="flash_attention_2"`
- `Ours-AttnOnly`: only `Qwen3AttentionPrefill` and `Qwen3AttentionDecode` are
  selected from the workspace; only `Qwen3Attention` patch-plan entries are
  applied

Current variant matrix:

- `baseline/eager`
- `sdpa/eager`
- `flash_attn_2/eager`
- `patched_attention_only/eager`

### Typical usage

```bash
.venv/bin/python benchmark/qwen3-4b-instruct2507/run_e2e_attention_only.py \
  --workspace workspace/Qwen3-4B-Instruct-2507 \
  --prefill-lens 128 256 512 1024 2048 4096 \
  --decode-steps 1 4 8 16 32 \
  --warmup 4 \
  --runs 10
```

Single-worker smoke test:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
  benchmark/qwen3-4b-instruct2507/run_e2e_attention_only.py \
  --worker \
  --variant patched_attention_only \
  --mode eager \
  --workspace workspace/Qwen3-4B-Instruct-2507 \
  --prefill-lens 128 \
  --decode-steps 1 \
  --warmup 0 \
  --runs 1 \
  --output /tmp/qwen3_attention_only_worker.json
```

### Outputs

All outputs are written under `<workspace>/benchmark/attention_only/`:

- `qwen3_attention_only_report.md`
- `qwen3_attention_only_results.csv`
- `worker_runs_qwen3_attention_only/*.json`


## Correctness check

```bash
.venv/bin/python benchmark/qwen3-4b-instruct2507/run_correctness.py \
  --workspace workspace/Qwen3-4B-Instruct-2507 \
  --prefill-len 512 \
  --max-new-tokens 32
```

## Notes

- The benchmark uses exact requested `prefill_len` token counts cropped from a
  shared canonical NIST AI RMF text source.
- `SDPA` and `FlashAttn2` are expert handwritten attention baselines for the
  same model family; they do not use the patcher.
- The attention-only script is intended for scope-matched comparisons. The
  full-model script is the one to use for primary end-to-end results.
- Both scripts require a CUDA GPU and local weights configured in `.env` via
  `LLM4LLM_MODEL_QWEN3_4B_INSTRUCT_2507`.
- Both scripts expect a workspace produced from the current Qwen extraction /
  optimization flow.
