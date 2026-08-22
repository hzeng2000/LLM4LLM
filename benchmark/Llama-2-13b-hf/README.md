# Llama-2-13B E2E Benchmark

This directory contains two end-to-end benchmark entrypoints for the
`Llama-2-13B` case.

- `run_e2e.py`: canonical full-model benchmark for the current Llama workspace
- `run_e2e_attention_only.py`: scope-matched attention-only benchmark for
  comparing our patched attention kernels against `FlashAttention2`

Both scripts use local model weights and a prepared workspace.

## 1. Full-model benchmark

`run_e2e.py` measures whole-model generation latency with the current workspace
patches applied to the full model.

### Methods

- `Eager`: raw eager `model.generate(...)`
- `FlashAttn2`: Hugging Face attention fast-path with
  `attn_implementation="flash_attention_2"`
- `Ours`: eager model patched from the current workspace

Current variant matrix:

- `baseline/eager`
- `flash_attn_2/eager`
- `patched/eager`

### Typical usage

```bash
.venv/bin/python benchmark/Llama-2-13b-hf/run_e2e.py   --workspace workspace/Llama-2-13b-hf   --prefill-lens 128 256 512 1024 2048 4096  --decode-steps 1 4 8 16 32  --warmup 4   --runs 10
```

### Outputs

All outputs are written under `<workspace>/benchmark/full_patch/`:

- `llama_e2e_report.md`
- `llama_e2e_results.csv`
- `worker_runs/`

## 2. Attention-only benchmark

`run_e2e_attention_only.py` is a scope-controlled benchmark for fair
comparison against expert handwritten attention libraries. It keeps the rest of
the model eager and only patches `LlamaAttention` modules.

### Methods

- `Eager`: raw eager `model.generate(...)`
- `FlashAttn2`: Hugging Face attention fast-path with
  `attn_implementation="flash_attention_2"`
- `Ours-AttnOnly`: only `LlamaAttentionPrefill` and `LlamaAttentionDecode` are
  selected from the workspace; only `LlamaAttention` patch-plan entries are
  applied

Current variant matrix:

- `baseline/eager`
- `flash_attn_2/eager`
- `patched_attention_only/eager`

### Typical usage

```bash
.venv/bin/python benchmark/Llama-2-13b-hf/run_e2e_attention_only.py   --workspace workspace/Llama-2-13b-hf   --prefill-lens 128 256 512 1024 2048 4096   --decode-steps 1 4 8 16 32  --warmup 4   --runs 10
```

### Outputs

All outputs are written under `<workspace>/benchmark/attention_only/`:

- `llama_attention_only_report.md`
- `llama_attention_only_results.csv`
- `worker_runs_llama_attention_only/*.json`

## 3. Correctness check

`run_correctness.py` compares eager vs patched generation on one fixed canonical prompt
input, records prefill-logit drift, checks generated token equality, and writes
one canonical JSON artifact.

### Typical usage

```bash
.venv/bin/python benchmark/Llama-2-13b-hf/run_correctness.py \
  --workspace workspace/Llama-2-13b-hf \
  --prefill-len 512 \
  --max-new-tokens 32
```

### Output

- `llama_patch_correctness.json`

## Notes

- The benchmark uses exact requested `prefill_len` token counts cropped from a
  shared canonical NIST AI RMF text source.
- `FlashAttn2` is the expert handwritten attention baseline for the same model
  family; it does not use the patcher.
- The attention-only script is intended for scope-matched comparisons. The
  full-model script is the one to use for primary end-to-end results.
- Both scripts require a CUDA GPU and local weights configured in `.env` via
  `LLM4LLM_MODEL_LLAMA_2_13B_HF`.
- Both scripts expect a workspace produced from the current extraction /
  optimization flow.
